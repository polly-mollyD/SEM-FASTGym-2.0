"""Offline end-to-end checks with the real simulator and small fixture volumes."""

import csv
import json
from dataclasses import replace

import numpy as np
import pytest

from sem_agent.actions import STOP
from sem_agent.config import Experiment
from sem_agent.controllers import Controller
from sem_agent.env import HistoryEnv
from sem_agent.evaluate import evaluate
from sem_fastgym import SEMSimulator

torch = pytest.importorskip("torch")
pytest.importorskip("stable_baselines3")

from sem_agent.encoders import ENCODERS
from sem_agent.ppo import build_model, load_controller
from sem_agent.train import train


@pytest.fixture
def experiment(synthetic_dataset):
    cfg = Experiment.load()
    return replace(
        cfg, dataset_root=str(synthetic_dataset), max_steps=6, open_world_margin=None,
        split={"train": ["vol_01"], "val": ["vol_02", "vol_03"]},
        training=replace(cfg.training, ppo={"n_steps": 8, "batch_size": 4, "n_epochs": 1},
                         checkpoint_interval=8, total_timesteps=16),
        evaluation=replace(cfg.evaluation, starts_per_volume=2),
    )


@pytest.mark.parametrize("name", ["masked_mlp", "cross_attention", "gru"])
def test_padding_invariance_and_gradients(experiment, name):
    env = HistoryEnv(experiment)
    obs, _ = env.reset(seed=0)
    encoder = ENCODERS[name](env.observation_space, width=16)
    batch = {key: torch.tensor(np.stack([v, v])) for key, v in obs.items()}
    batch["mask"][1] = 0  # Also exercise a fully masked sample.
    expected = encoder(batch)
    assert expected.shape == (2, 16) and torch.isfinite(expected).all()
    batch["history"][~batch["mask"].bool()] = float("nan")
    batch["current"][:, 2:] = 1
    actual = encoder(batch)
    torch.testing.assert_close(actual, expected)
    actual.sum().backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in encoder.parameters())
    assert all(torch.isfinite(p.grad).all() for p in encoder.parameters() if p.grad is not None)


def test_same_pixels_no_oracle_access(experiment):
    class Spy:
        def __init__(self):
            self.inputs = []

        def predict(self, obs):
            self.inputs.append(obs)
            return STOP

    spy = Spy()
    controller = Controller(spy, experiment)
    sim = SEMSimulator(experiment.dataset_root, max_steps=6, open_world_margin=None)
    # Opposite offsets in this fixture have the same blur but different corrections.
    for sign in (-1, 1):
        sim.reset(volume_id="vol_01", start=(sign, 0, 0))
        result = controller(sim)
        assert result.steps == 1
    assert len(spy.inputs) == 2
    for key in spy.inputs[0]:
        np.testing.assert_array_equal(spy.inputs[0][key], spy.inputs[1][key])


def test_attention_preserves_observations_under_permutation(experiment):
    env = HistoryEnv(experiment)
    env.reset(seed=0)
    env.step(12)
    obs = env.step(1)[0]
    encoder = ENCODERS["cross_attention"](env.observation_space, width=16)
    batch = {key: torch.tensor(v[None]) for key, v in obs.items()}
    expected = encoder(batch)
    order = [4, 2, 5, 1, 0, 3]
    for key in ("history", "mask", "current"):
        batch[key] = batch[key][:, order]
    torch.testing.assert_close(encoder(batch), expected)


def test_matched_reference_and_metrics(experiment, tmp_path):
    class StopPolicy:
        def predict(self, obs):
            return STOP

    output = tmp_path / "references"
    summary = evaluate(experiment, output, Controller(StopPolicy(), experiment))
    assert set(summary) == {"onnx_all40", "hill_climb", "ppo"}
    manifest = json.loads((output / "scenarios.json").read_text())
    assert len(manifest) == 4
    for name, result in summary.items():
        assert result["n_episodes"] == 4
        with (output / f"{name}.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        assert len(rows) == 4
        for row, scenario in zip(rows, manifest):
            assert row["volume_id"] == scenario["volume_id"]
            assert [int(row[f"start_i{axis}"]) for axis in "zxy"] == scenario["start"]
        assert sum(result[k] for k in ("exact_success", "truncated", "left_area", "wrong_stop")) == 1
    assert summary["ppo"]["mean_steps"] == summary["ppo"]["mean_acquisitions"] == 1
    assert summary["ppo"]["mean_acquisitions_success"] is None
    assert json.loads((output / "summary.json").read_text()) == summary


def test_past_attention_separates_current_and_padding(experiment):
    env = HistoryEnv(experiment)
    obs, _ = env.reset(seed=0)
    encoder = ENCODERS["past_attention"](env.observation_space, width=16)
    batch = {key: torch.tensor(value[None]) for key, value in obs.items()}
    first = encoder(batch)
    assert first.shape == (1, 16 + obs["history"].shape[1] + 1)
    assert torch.count_nonzero(first[:, :16]) == 0
    torch.testing.assert_close(first[:, 16:-1], batch["history"][:, 0])
    batch["mask"][0, 1] = 1
    batch["current"][0, :2] = torch.tensor([0, 1])
    batch["history"][0, 1] = 0.5
    batch["history"][0, 2:] = float("nan")
    second = encoder(batch)
    assert torch.isfinite(second).all()
    # With one earlier row the sole attention weight is one for every query.
    batch["history"][0, 1] = -1
    third = encoder(batch)
    torch.testing.assert_close(second[:, :16], third[:, :16])
    torch.testing.assert_close(third[:, 16:-1], batch["history"][:, 1])
    batch["history"][0, 0] = 0
    assert not torch.allclose(third[:, :16], encoder(batch)[:, :16])


def test_plain47_build_model_smoke(experiment):
    selected = Experiment.load(variant="baseline_config")
    cfg = replace(
        experiment,
        max_steps=50,
        features=selected.features,
        memory=selected.memory,
        actions=selected.actions,
        encoder=selected.encoder,
        training=selected.training,
    )
    env = HistoryEnv(cfg)
    try:
        model = build_model(cfg, env)
        observation, _ = env.reset(seed=0)
        action, _ = model.predict(observation, deterministic=True)
        assert model.policy.features_extractor.features_dim == 47
        assert env.action_space.contains(action)
    finally:
        env.close()


@pytest.mark.parametrize(
    "variant",
    [None, "attention", "spectral", "upstream_axis", "upstream_joint", "attention17",
     "registry_features", "u01_axis", "per_group_channels", "gru"],
)
def test_ppo_smoke_reload_and_evaluation(experiment, tmp_path, variant):
    selected = Experiment.load(variant=variant)
    cfg = replace(experiment, encoder={**selected.encoder, "width": 16},
                  actions=selected.actions, features=selected.features, memory=selected.memory,
                  variant=variant,
                  spectral_fit=selected.spectral_fit,
                  evaluation=replace(experiment.evaluation, baselines=[]))
    output = tmp_path / "training"
    model = train(cfg, output)
    row = json.loads((output / "tracker.json").read_text())
    assert row["status"] == "Completed" and row["run_id"] == model.sem_run_id
    assert (row["actual_timesteps"], row["actual_rollouts"], row["optimizer_updates"]) == (16, 2, 4)
    assert model.num_timesteps == 16
    if variant == "attention17":
        assert model.policy.action_net.out_features == 17
        assert model.policy.action_dist.action_dims == [5, 5, 5, 2]
        assert len(model.sem_schema["features"]) == 7
        assert model.sem_schema["actions"]["heads"] == ["dz", "dx", "dy", "stop"]
    elif variant == "per_group_channels":
        assert model.sem_schema["columns"] == [
            "z", "x", "y",
            "absolute.value.steer_lmin_s2", "absolute.valid.steer_lmin_s2",
            "first.value.polar_total", "first.value.qx", "first.value.qy",
            "first.valid.polar_total", "first.valid.qx", "first.valid.qy",
            "previous.value.gradient_energy", "previous.value.qx", "previous.value.qy",
            "previous.valid.gradient_energy", "previous.valid.qx", "previous.valid.qy",
        ]
    else:
        expected_actions = 13 if cfg.actions["mode"] == "axis" else 125
        assert len(model.sem_schema["actions"]) == expected_actions
    assert "reward/base" in (output / "progress.csv").read_text()
    loaded_cfg, controller = load_controller(output / "model.zip")
    assert loaded_cfg == cfg
    assert load_controller(output / "checkpoints" / "ppo_8_steps.zip")[0] == cfg
    obs, _ = HistoryEnv(cfg).reset(seed=10)
    expected, _ = model.predict(obs, deterministic=True)
    action = expected if variant == "attention17" else expected.item()
    assert controller.policy.predict(obs) == controller.policy.actions.decode(action)
    sim = SEMSimulator(cfg.dataset_root, max_steps=cfg.max_steps, open_world_margin=None)
    sim.reset(volume_id="vol_02", start=(1, 0, -1))
    first = controller(sim)
    sim.reset(volume_id="vol_02", start=(1, 0, -1))
    assert controller(sim) == first
    summary = evaluate(loaded_cfg, tmp_path / "eval", controller)
    assert summary["ppo"]["n_episodes"] == 4
    with pytest.raises(FileNotFoundError, match="checkpoint"):
        load_controller(tmp_path / "missing.zip")


def test_primary_once(experiment, tmp_path, monkeypatch):
    from sem_agent.evaluate import main
    run = tmp_path / "run"
    train(experiment, run, owner="test", hypothesis="fixture")
    output = run / "eval"
    monkeypatch.setattr("sys.argv", ["evaluate", "--model", str(run / "model.zip"),
                                    "--primary", "--output", str(output), "--baselines"])
    main()
    row = json.loads((run / "tracker.json").read_text())
    assert row["n_episodes"] == 4
    assert row["mean_acquisitions"] == json.loads((output / "ppo.benchmark.json").read_text())["mean_steps"]
    with pytest.raises(ValueError, match="already recorded"):
        main()
