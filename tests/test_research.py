import json
import os
from pathlib import Path

import numpy as np
import pytest
import yaml

from sem_research.features import FeatureConfig, FeatureExtractor
from sem_research.feature_research import smoke
from sem_research.feature_research.dataset import SyntheticGrid, folds_from, sample, split
from sem_research.feature_research.evaluation import episode
from sem_research.feature_research.regression import command, metrics

UPSTREAM = Path("external/SEM-FASTGym")
FOLDS = UPSTREAM / "configs/folds_cv5.json"


def test_replay_and_sign():
    grid = SyntheticGrid(4)
    np.testing.assert_array_equal(grid.image((1, -2, 1)), grid.image((-1, 2, -1)))
    assert not np.array_equal(grid.image((2, -2, 1)), grid.image((0, 2, -1)))
    assert sample(grid.offsets(), 32, np.random.default_rng(42)) == sample(
        grid.offsets(), 32, np.random.default_rng(42))


def test_anchor_and_zero_target():
    pred = np.array([1.5, 0.5, -2.7])
    np.testing.assert_array_equal(command(pred, (1, 0, 0)), [1, 0, -3])
    np.testing.assert_array_equal(command(pred, (1, 0, 0), "current"), [2, 0, -3])
    report = metrics(np.array([[2, 0, -3]]), pred[None])
    assert report["exact"] == 1 and report["axes"]["X"]["direction_accuracy"] is None
    assert report["axes"]["X"]["zero_rounded_accuracy"] == 1


def test_small_pipeline(tmp_path):
    cfg = yaml.safe_load(Path("configs/experiments.yaml").read_text())
    cfg.update(n_train_volumes=2, n_validation_volumes=1, starts_per_volume=8)
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(cfg))
    features = tmp_path / "ext.yaml"
    features.write_text("groups: [T01, T06, F03]")
    args = smoke.parser().parse_args(["--output", str(tmp_path), "--experiment", str(path),
                                      "--features", str(features)])
    out = smoke.run(args)
    report = json.loads((out / "metrics.json").read_text())
    starts = json.loads((out / "starts.json").read_text())
    assert report["attempts"] == len(starts) == 24
    assert report["eligible"] == sum(s["eligible"] for s in starts)
    assert report["offline"]["single"]["n"] == report["offline"]["pair"]["n"]
    with np.load(out / "offline.npz") as data:
        train = np.array([starts[i]["role"] == "train" for i in data["start_rows"]])
        target = data["initial_correction"][train].mean(axis=0)
        np.testing.assert_allclose(data["train_mean_validation_prediction"][0], target)
        for arm in ("single", "pair"):
            x = data[arm]
            np.testing.assert_allclose(x[train].mean(axis=0), data[arm + "_mean"])
            normalized = (x[~train] - data[arm + "_mean"]) / data[arm + "_scale"]
            yhat = normalized @ data[arm + "_coef"].T + data[arm + "_intercept"]
            np.testing.assert_allclose(yhat, data[arm + "_validation_prediction"])
            assert x.shape[1] == 2 * report["scalars"]
    assert (out / "report.md").exists()


def test_upstream_folds():
    if not FOLDS.exists():
        pytest.skip("Upstream checkout unavailable")
    folds = folds_from(FOLDS)
    assert sum(len(f["val"]) for f in folds) == 40


def test_official_start_sampling_matches_pinned_benchmark():
    benchmark = pytest.importorskip("sem_fastgym.benchmark")
    offsets = SyntheticGrid(0).offsets()
    rng, reference = np.random.default_rng(1), np.random.default_rng(1)
    for n in (32, 32, len(offsets)):
        assert sample(offsets, n, rng) == benchmark._sample_starts(offsets, n, reference)


def test_equal_observations_ignore_evaluator_labels_and_reset():
    from sem_research.feature_research.evaluation import RidgeController
    from sem_research.feature_research.regression import estimator
    ext = FeatureExtractor(FeatureConfig(groups=("T01",)))
    model = estimator(10).fit(np.zeros((2, 2)), np.array([[0, 1, 0], [0, 1, 0]]))
    histories = []
    for private in ((0, 0, 0), (1, 1, 1)):
        sim = Sim(5)
        sim.hidden_start = private
        trace = episode(sim, RidgeController(ext, model, (1, 0, 0)))["trace"]
        histories.append([(r["position"], r["requested"], r["observation"]) for r in trace])
    assert histories[0] == histories[1]
    assert [row[1] for row in histories[0]] == [(1, 0, 0), (-1, 1, 0), None]


class Scripted:
    def __init__(self, moves):
        self.moves = iter(moves)
        self.observed = []

    def decide(self, image, position, delta):
        self.observed.append((position, delta))
        return next(self.moves), None


class Sim:
    def __init__(self, budget=3, fail=False):
        self.steps = 1
        self.rel_pos = (0, 0, 0)
        self.image = np.zeros((8, 8))
        self.steps_remaining = budget - 1
        self.stopped = False
        self.fail = fail

    def stop(self):
        self.stopped = True

    def step(self, *move):
        self.steps += 1
        self.steps_remaining -= 1
        self.rel_pos = tuple(map(int, np.clip(np.add(self.rel_pos, move), -1, 1)))
        return self.image, self.fail, {}


def test_clamping_revisit_exhaustion_and_no_repeated_reset():
    sim = Sim(4)
    policy = Scripted([(2, 0, 0), (-1, 0, 0), (0, 1, 1)])
    r = episode(sim, policy)
    assert len(policy.observed) == 3 and policy.observed[1][1] == (1, 0, 0)
    assert policy.observed[2][0] == (0, 0, 0)
    assert r["frames"] == sim.steps == 4 and sim.stopped
    assert r["trace"][-1]["stop_reason"] == "budget"


def test_bad_action_stop_and_stale_terminal():
    r = episode(Sim(fail=True), Scripted([(2, 1, 0)]))
    assert r["frames"] == len(r["trace"]) == 1 and not r["trace"][0]["fresh"]
    assert episode(Sim(), Scripted([None]))["frames"] == 1
    for move in [(0, 0, 0), (0.5, 0, 0), (1, 0, True), (3, 0, 0)]:
        with pytest.raises(ValueError):
            episode(Sim(), Scripted([move]))


@pytest.mark.real_data
def test_real_joint_budget_boundary_and_parity():
    root = Path(os.environ.get("SEM_DATA", UPSTREAM / "data/sem_fastgym_v1"))
    if not (root / "volumes.csv").is_file():
        pytest.skip("Set SEM_DATA to the extracted archive")
    from sem_fastgym import SEMSimulator
    from sem_fastgym.features import extract_observation

    cfg = yaml.safe_load(Path("configs/experiments.yaml").read_text())
    part = split(cfg, root, FOLDS)
    assert not set(part["train"] + part["validation"]) & set(folds_from(FOLDS)[0]["val"])
    sim = SEMSimulator(root, volume_id=part["train"][0], max_steps=2, open_world_margin=0)
    ext = FeatureExtractor(FeatureConfig.load("configs/features.yaml"))
    x = sim.reset(start=(-1, 1, -1))
    np.testing.assert_array_equal(ext.extract(x).values[:2], extract_observation(x).astype("f4"))
    r = episode(sim, Scripted([(1, -1, 1)]))
    assert r["frames"] == sim.steps == 2 and sim.result.success
    sim.reset(start=max(sim.start_offsets(part["train"][0])))
    r = episode(sim, Scripted([(1, 0, 0)]))
    assert r["frames"] == 1 and sim.steps == 2 and sim.outcome == "left_area"
