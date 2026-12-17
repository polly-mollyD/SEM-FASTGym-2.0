"""Feature, normalization and simulator contract tests, independent of PyTorch."""

from dataclasses import replace
import json
from pathlib import Path

import cv2
import gymnasium as gym
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from sem_agent.actions import STOP, Action, ActionTable
from sem_agent.config import Experiment, resolve_split
from sem_agent.env import HistoryEnv
from sem_agent.features import FeatureExtractor, FeatureRecord
from sem_agent.memory import EpisodeMemory
from sem_fastgym import SEMFastGym
from sem_fastgym.features import DEFAULT_POLAR_CONFIG, fft_polar_features, steer_lmin


@pytest.fixture
def cfg(synthetic_dataset):
    return replace(
        Experiment.load(), dataset_root=str(synthetic_dataset),
        split={"train": ["vol_01", "vol_02"], "val": ["vol_03"]},
        max_steps=9, open_world_margin=None,
        features=[{"name": "upstream"}],
        actions={"mode": "joint", "limit": 2},
    )


def test_actions():
    actions = ActionTable()
    assert len(set(actions.table)) == len(actions.table) == 125
    for i, action in enumerate(actions.table):
        assert actions.decode(np.int64(i)) == action
        assert actions.encode(action) == i
        assert action.stop == (i == 0)
        assert all(type(v) is int and abs(v) <= 2 for v in action.delta)
    assert actions.decode(0) == STOP
    assert actions.encode(Action(5, 6, 7, True)) == 0
    assert actions.decode(1) == Action(-2, -2, -2)
    assert actions.decode(124) == Action(2, 2, 2)
    assert len(ActionTable(limit=1).table) == 27
    assert len(ActionTable(mode="axis").table) == 13
    for index in (-1, 125, True, 2.0, [1]):
        with pytest.raises(ValueError):
            actions.decode(index)
    for delta in ((0, 0, 0), (False, 1, 1), (1.0, 0, 0)):
        with pytest.raises(ValueError):
            Action(*delta)


def test_factorized_moves_and_repeat(cfg):
    env = HistoryEnv(replace(cfg, actions={"mode": "factorized", "limit": 2}))
    np.testing.assert_array_equal(env.action_space.nvec, [5, 5, 5, 2])
    assert env.actions.decode([4, 1, 2, 0]) == Action(2, -1, 0)
    assert env.actions.decode([0, 4, 1, 1]) == STOP
    for bad in ([2, 2, 2], [5, 2, 2, 0], [1, 1, 1, 2], [1.5, 2, 2, 0]):
        with pytest.raises(ValueError):
            env.actions.decode(bad)
    env.reset(options={"volume_id": "vol_01", "start": (0, 0, 0)})
    obs, _, done, truncated, info = env.step([2, 2, 2, 0])
    assert not done and not truncated
    assert info["steps"] == info["acquisitions"] == 2
    np.testing.assert_array_equal(obs["history"][1, :3], [0, 0, 0])
    _, reward, done, truncated, info = env.step([0, 4, 1, 1])
    assert done and not truncated and info["outcome"] == "success"
    assert reward == cfg.reward.correct_stop_reward
    assert info["steps"] == info["acquisitions"] == 2


def test_configuration(cfg, tmp_path):
    assert cfg.memory["validity_flags"] is True
    small = replace(cfg, features=[{"name": "contrast"}, {"name": "upstream"}],
                    memory={"channels": ["first"]}, actions={"mode": "axis", "limit": 1})
    env = HistoryEnv(small)
    assert env.action_space.n == 7
    assert env.observation_space["history"].shape == (9, 3 + 2 * 4)
    without_validity = HistoryEnv(replace(
        small, memory={"channels": ["first"], "validity_flags": False}
    ))
    assert without_validity.observation_space["history"].shape == (9, 3 + 4)
    assert env.observer.extractor.names[-2:] == DEFAULT_POLAR_CONFIG.feature_names
    for groups in ([], [{"name": "bad"}], [{"name": "gradient"}] * 2):
        with pytest.raises(ValueError):
            FeatureExtractor(groups)
    with pytest.raises(ValueError, match="overlapping"):
        resolve_split({"train": ["vol_01"], "val": ["vol_01"]})
    with pytest.raises(FileNotFoundError, match="dataset_root"):
        HistoryEnv(replace(cfg, dataset_root=str(tmp_path)))
    with pytest.raises(ValueError, match="configured volumes"):
        env.reset(options={"volume_id": "vol_03"})


def test_final_fit_split_can_evaluate_on_training_volumes(synthetic_dataset):
    data = json.loads(Path("configs/full_history.json").read_text(encoding="utf-8"))
    data["dataset_root"] = str(synthetic_dataset)
    data["split"] = {"train": ["vol_01", "vol_02", "vol_03"]}
    data["evaluation"]["split"] = "train"

    cfg = Experiment.from_dict(data)
    assert cfg.split == {"train": ["vol_01", "vol_02", "vol_03"]}
    assert cfg.volumes("train") == ["vol_01", "vol_02", "vol_03"]
    assert cfg.evaluation.split == "train"

    data["evaluation"]["split"] = "val"
    with pytest.raises(ValueError, match="Evaluation split 'val' is not configured"):
        Experiment.from_dict(data)


@pytest.mark.parametrize(
    "baseline",
    [
        "stop_at_start",
        "random_sampling",
        "coordinate_sweep",
        "hill_climb",
        "quadratic_line_search",
        "nelder_mead",
        "ong1997",
        "beacon",
        "gpr_exploit",
    ],
)
def test_author_baselines_run_in_matched_evaluation(cfg, tmp_path, baseline):
    if baseline in {"beacon", "gpr_exploit"}:
        pytest.importorskip("sklearn")
    from sem_agent.evaluate import evaluate

    evaluation = replace(
        cfg.evaluation,
        split="val",
        starts_per_volume=1,
        baselines=[baseline],
        trace_episodes=1,
    )
    run_cfg = replace(cfg, max_steps=5, open_world_margin=2, evaluation=evaluation)
    output = tmp_path / baseline

    summary = evaluate(run_cfg, output)

    assert summary[baseline]["n_episodes"] == 1
    assert summary[baseline]["n_volumes"] == 1
    assert (output / f"{baseline}.json").is_file()
    assert (output / "scenarios.json").is_file()


def test_variant_selection():
    base = Experiment.load()
    assert base.features == [{"name": "registry", "groups": ["U01", "U02"]}]
    assert base.actions == {"mode": "axis", "limit": 2}
    axis = Experiment.load(variant="upstream_axis")
    assert axis.actions == {"mode": "axis", "limit": 2}
    assert axis.features == [{"name": "upstream"}]
    u01 = Experiment.load(variant="u01_axis")
    assert u01.actions == axis.actions
    assert u01.features == [{"name": "registry", "groups": ["U01"]}]
    registry = Experiment.load(variant="registry_features")
    assert registry.actions == base.actions
    assert registry.features[0]["name"] == "registry"
    joint = Experiment.load(variant="upstream_joint")
    assert joint.actions == {"mode": "joint", "limit": 2}
    assert joint.features == [{"name": "upstream"}]
    assert axis.split == base.split and axis.training == base.training
    relative = Experiment.load(variant="relative_only")
    assert relative.memory["channels"] == ["absolute", "first", "previous"]
    assert relative.features[0]["groups"] == [{
        "name": "U01", "channels": ["first", "previous"]
    }]
    assert relative.memory["epsilon"] == base.memory["epsilon"]
    assert Experiment.load(variant="spectral").spectral_fit is not None
    assert Experiment.load(variant="attention").encoder["name"] == "cross_attention"
    assert Experiment.load(variant="gru").encoder == {"name": "gru", "width": 64}
    with pytest.raises(ValueError, match="Unknown variant"):
        Experiment.load(variant="typo")


def test_features_shapes_and_validity():
    extractor = FeatureExtractor([
        {"name": "upstream"},
        {"name": "gradient"},
        {"name": "tensor"},
        {"name": "polar", "edges": [0.02, 0.06, 0.12, 0.24, 0.45],
         "sectors": 8, "window": True},
    ])
    rng = np.random.default_rng(42)
    for shape in ((16, 16), (87, 180), (160, 160), (388, 388)):
        for high in (2, 256):
            image = rng.integers(0, high, size=shape, dtype=np.uint8)
            record = extractor.extract(image)
            assert len(record.values) == len(record.valid) == len(extractor.names)
            assert np.isfinite(record.values).all()
            expected = fft_polar_features(image, polar=DEFAULT_POLAR_CONFIG)
            np.testing.assert_array_equal(record.values[:2], expected)
    flat = extractor.extract(np.full((32, 54), 255, np.uint8))
    assert np.isfinite(flat.values).all() and not any(flat.valid)
    tiny = FeatureExtractor([{"name": "polar", "edges": [0.001, 0.002]}])
    assert not any(tiny.extract(image[:16, :16]).valid)
    for bad in (np.zeros((15, 20)), np.zeros((32, 32, 1)), np.full((32, 32), np.nan)):
        with pytest.raises(ValueError):
            extractor.extract(bad)


def test_standalone_steer_lmin_feature():
    image = np.random.default_rng(42).integers(0, 256, (64, 64), dtype=np.uint8)
    extractor = FeatureExtractor([{"name": "steer_lmin"}])
    record = extractor.extract(image)
    assert extractor.names == ("steer_lmin_s2",)
    assert record.values == pytest.approx((steer_lmin(image, sigma=2.0),))
    assert record.valid == (True,)

    flat = extractor.extract(np.zeros((64, 64), dtype=np.uint8))
    assert flat.values == (0.0,)
    assert flat.valid == (False,)
    for sigma in (-1, float("nan"), True):
        with pytest.raises(ValueError, match="sigma"):
            FeatureExtractor([{"name": "steer_lmin", "sigma": sigma}])
    with pytest.raises(ValueError, match="unique feature names"):
        FeatureExtractor([{"name": "steer_lmin"}, {"name": "upstream"}])


def test_registry_feature_group():
    cfg = Experiment.load(variant="registry_features")
    extractor = FeatureExtractor(cfg.features)
    assert len(extractor.names) == 66
    assert {"steer_lmin_s2", "polar_total", "energy_a7", "power_b3_a7",
            "cos2", "sin2"} <= set(extractor.names)
    assert {"qx", "qy", "cos2", "sin2"} <= extractor.signed
    image = np.random.default_rng(42).integers(0, 256, (160, 160), dtype=np.uint8)
    record = extractor.extract(image)
    assert len(record.values) == len(record.valid) == 66
    assert np.isfinite(record.values).all()
    standalone = FeatureExtractor([{"name": "steer_lmin"}]).extract(image)
    assert standalone.values == pytest.approx(record.values[:1])


def test_blur_and_direction():
    extractor = FeatureExtractor([{"name": "gradient"}, {"name": "tensor"},
                                  {"name": "polar", "edges": [0.05, 0.35], "sectors": 4}])

    def features(img):
        return dict(zip(extractor.names, extractor.extract(img).values))

    noise = np.random.default_rng(8).integers(0, 256, (128, 128), dtype=np.uint8)
    sharp = features(noise)
    blurred = features(cv2.GaussianBlur(noise, (0, 0), 2))
    for key in ("gradient_energy", "laplacian_variance", "lambda_min", "power_b0_s0"):
        assert sharp[key] > blurred[key]
    directional = features(cv2.GaussianBlur(noise, (0, 0), sigmaX=3.0, sigmaY=0.5))
    assert directional["lambda_max"] > directional["lambda_min"]
    assert directional["axial_cos"] < -0.5
    pattern = (128 + 90 * np.sin(2 * np.pi * np.arange(128) / 8))[None, :].repeat(96, 0)
    x, y = features(pattern), features(pattern.T)
    assert x["axial_cos"] == pytest.approx(1) and y["axial_cos"] == pytest.approx(-1)
    assert x["power_b0_s0"] > x["power_b0_s2"]
    assert y["power_b0_s2"] > y["power_b0_s0"]


def test_causal_memory():
    m = EpisodeMemory(("energy", "xy"), {"xy"}, 9, channels=["first", "previous"],
                      floors={"energy": 1.0})
    m.append((0, 0, 0), FeatureRecord((0, -0.4), (True, True)))
    initial = m.policy_view()
    np.testing.assert_array_equal(initial["history"][0, [3, 4, 7, 8]], 0)
    m.append((0, 1, 0), FeatureRecord((3, 0.6), (True, True)))
    m.append((0, 1, 0), FeatureRecord((7, 0.3), (True, False)))
    for i in range(5):
        m.append((i, 1, 0), FeatureRecord((1, -0.1), (True, True)))
    view = m.policy_view()
    assert len(m.records) == 8 and m.records[0].features.values == (0, -0.4)
    assert initial["mask"].sum() == 1
    assert view["budget"][0] == pytest.approx(1 / 9)
    np.testing.assert_array_equal(initial["history"][0], view["history"][0])
    np.testing.assert_allclose(view["history"][1, 3:], [np.log(4), 1, 1, 1] * 2)
    np.testing.assert_allclose(view["history"][2, 3:], [np.log(8), 0, 1, 0, np.log(2), 0, 1, 0])
    assert view["history"][3, -1] == 0  # invalid previous signed channel
    assert view["mask"].sum() == 8 and np.flatnonzero(view["current"]).tolist() == [7]
    m.reset()
    assert m.records == ()


def test_memory_without_validity_flags():
    m = EpisodeMemory(
        ("measurement",), set(), 3, channels=("absolute", "first", "previous"),
        paired_names=("fit",), validity_flags=False,
    )
    m.append((0, 0, 0), FeatureRecord((0,), (True,)), FeatureRecord((12,), (False,)))
    m.append((0, 1, 0), FeatureRecord((0,), (True,)), FeatureRecord((3,), (True,)))
    m.append((0, 2, 0), FeatureRecord((5,), (False,)), FeatureRecord((9,), (False,)))
    view = m.policy_view()

    assert m.columns == (
        "z", "x", "y",
        "absolute.value.measurement", "first.value.measurement",
        "previous.value.measurement", "paired.value.fit",
    )
    assert view["history"].shape == (3, 7)
    np.testing.assert_allclose(
        view["history"][0, 3:], [np.log(1e-8), 0, 0, 0]
    )
    np.testing.assert_allclose(view["history"][1, 3:6], [np.log(1e-8), 0, 0])
    np.testing.assert_array_equal(view["history"][2, 3:], [0, 0, 0, 0])
    assert view["history"][1, 6] == 3

    for invalid in ("yes", 0, None):
        with pytest.raises(ValueError, match="validity_flags"):
            EpisodeMemory(("measurement",), set(), 1, validity_flags=invalid)


def test_memory_channels_by_feature_group():
    memory = EpisodeMemory(
        ("u01", "u02", "t06"), {"t06"}, 3,
        feature_groups=("U01", "U02", "T06"),
        channels_by_group={
            "U01": ["absolute"],
            "U02": ["first"],
            "T06": ["previous"],
        },
        floors={"u01": 1.0, "u02": 1.0},
    )
    memory.append((0, 0, 0), FeatureRecord((1, 2, -0.5), (True, True, True)))
    memory.append((0, 1, 0), FeatureRecord((4, 8, 0.5), (True, True, True)))

    assert memory.columns == (
        "z", "x", "y",
        "absolute.value.u01", "absolute.valid.u01",
        "first.value.u02", "first.valid.u02",
        "previous.value.t06", "previous.valid.t06",
    )
    assert memory.group_channels == {
        "U01": ("absolute",), "U02": ("first",), "T06": ("previous",)
    }
    history = memory.policy_view()["history"]
    np.testing.assert_allclose(history[0, 3:], [np.log(2), 1, 0, 1, 0, 0])
    np.testing.assert_allclose(history[1, 3:], [np.log(5), 1, np.log(3), 1, 1, 1])

    with pytest.raises(ValueError, match="Unknown feature groups"):
        EpisodeMemory(("value",), set(), 1, feature_groups=("U01",),
                      channels_by_group={"U02": ["absolute"]})
    with pytest.raises(ValueError, match="Invalid memory channels"):
        EpisodeMemory(("value",), set(), 1, feature_groups=("U01",),
                      channels_by_group={"U01": ["unknown"]})


def test_registry_feature_channel_selection(cfg):
    env = HistoryEnv(replace(
        cfg,
        features=[{
            "name": "registry",
            "groups": [
                {"name": "U01", "channels": ["absolute"]},
                {"name": "U02", "channels": ["first", "previous"]},
            ],
        }],
    ))
    assert env.observer.extractor.feature_groups == ["U01", "U02"]
    assert env.observer.memory.columns == (
        "z", "x", "y",
        "absolute.value.steer_lmin_s2", "absolute.valid.steer_lmin_s2",
        "first.value.polar_total", "first.valid.polar_total",
        "previous.value.polar_total", "previous.valid.polar_total",
    )


def test_safe_history_and_clamping(cfg):
    env = HistoryEnv(cfg)
    check_env(env, skip_render_check=True)
    obs, _ = env.reset(seed=5, options={"start": (2, -1, 1)})
    assert set(obs) == {"history", "mask", "current", "budget"}
    assert all(v.dtype == np.float32 and np.isfinite(v).all() for v in obs.values())
    assert obs["mask"].sum() == env.sim.steps == 1
    np.testing.assert_array_equal(obs["history"][0, :3], 0)
    move = env.actions.encode(Action(2, 1, -1))
    obs, reward, term, trunc, info = env.step(move)
    assert not term and not trunc and obs["mask"].sum() == info["steps"] == 2
    assert reward == pytest.approx(2 * 15 / 6 - 0.05 - 1)
    assert env.sim.rel_pos == (0, 1, -1)
    np.testing.assert_array_equal(obs["history"][1, :3], env.sim.rel_pos)
    reset, _ = env.reset(seed=5, options={"start": (0, 0, 0)})
    assert reset["mask"].sum() == 1 and not reset["history"][1:].any()
    assert env.step(0)[1] == 12
    with pytest.raises(gym.error.ResetNeeded):
        env.step(0)


def test_stock_reward_parity(cfg):
    env = HistoryEnv(replace(cfg, max_steps=3))
    stock = SEMFastGym(cfg.dataset_root, volume_ids=cfg.split["train"],
                       max_steps=3, open_world_margin=None)
    axis = ActionTable(mode="axis")
    for start in ((0, 0, 0), (-1, 0, 0), (2, -2, 2)):
        for index in range(13):
            for e in (env, stock):
                e.reset(seed=32, options={"start": start})
            for action_id in (index, 4, 4):
                _, expected, term, trunc, _ = stock.step(action_id)
                _, reward, t, u, info = env.step(env.actions.encode(axis.decode(action_id)))
                assert reward == pytest.approx(expected)
                assert reward == pytest.approx(sum(info["reward_components"].values()))
                assert (t, u, env.sim.rel_pos) == (term, trunc, stock.sim.rel_pos)
                if term or trunc:
                    break


def test_joint_budget_and_stale_frames(cfg):
    env = HistoryEnv(replace(cfg, max_steps=4, open_world_margin=0))
    move = env.actions.encode(Action(2, -1, 1))
    back = env.actions.encode(Action(-2, 1, -1))
    for last in (0, move):
        env.reset(options={"start": (-2, 1, -1)})
        assert env.step(move)[1] == pytest.approx(4 * 15 / 6 - 0.05 + 2)
        env.step(back)
        obs, reward, term, trunc, _ = env.step(move)
        assert not term and not trunc and reward == pytest.approx(4 * 15 / 6 - 0.05)
        assert obs["budget"][0] == 0
        after, reward, term, trunc, info = env.step(last)
        assert (term, trunc) == (last == 0, last != 0)
        assert reward == pytest.approx(10 if last == 0 else -8.05)
        assert info["acquisitions"] == info["steps"] == 4
        np.testing.assert_array_equal(obs["history"], after["history"])
    before, _ = env.reset(options={"start": (2, 0, 0)})
    after, reward, term, trunc, info = env.step(move)
    assert term and not trunc and info["outcome"] == "left_area"
    assert reward == pytest.approx(-4 * 15 / 6 - 0.05 - 8)
    assert info["steps"] == 2 and info["acquisitions"] == 1
    np.testing.assert_array_equal(before["history"], after["history"])


def test_fully_clamped_move_still_costs_a_frame(cfg):
    env = HistoryEnv(replace(cfg, open_world_margin=None))
    initial, _ = env.reset(options={"start": (2, 2, 2)})
    obs, reward, terminated, truncated, info = env.step(env.actions.encode(Action(1, 1, 1)))
    assert not terminated and not truncated and reward == pytest.approx(-1.05)
    assert env.sim.rel_pos == (0, 0, 0)
    assert info["acquisitions"] == info["steps"] == 2
    assert obs["mask"].sum() == 2
    assert env.observer.memory.records[0].features == env.observer.memory.records[1].features
    np.testing.assert_array_equal(initial["history"][0], obs["history"][0])


@pytest.mark.real_data
def test_history_real_open_boundary():
    cfg = Experiment.load(variant="upstream_joint")
    if not (Path(cfg.dataset_root) / "volumes.csv").is_file():
        pytest.skip("Extract SEM-FASTGym V1.0 to exercise the real simulator")
    env = HistoryEnv(cfg)
    env.reset(options={"volume_id": "vol_03", "start": (3, 0, 0)})
    obs, _, term, trunc, _ = env.step(env.actions.encode(Action(1, -1, 2)))
    assert not term and not trunc and env.observation_space.contains(obs)
    assert tuple(obs["history"][1, :3]) == (1, -1, 2)
    step = env.actions.encode(Action(1, 0, 0))
    before, _, term, trunc, _ = env.step(step)
    assert not term and not trunc
    after, _, term, trunc, info = env.step(step)
    assert term and not trunc and info["outcome"] == "left_area"
    assert info["steps"] == 4 and info["acquisitions"] == 3
    np.testing.assert_array_equal(after["history"], before["history"])
