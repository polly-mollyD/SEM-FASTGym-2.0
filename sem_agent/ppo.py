"""Build PPO and restore a self-describing policy without a training environment."""

from dataclasses import asdict
from pathlib import Path

import torch
from stable_baselines3 import PPO

from .actions import build_actions
from .config import Experiment
from .controllers import Controller, Policy
from .encoders import ENCODERS


def schema(observer, actions):
    return {
        "version": 1,
        "features": list(observer.extractor.names),
        "signed": sorted(observer.extractor.signed),
        "columns": list(observer.memory.columns),
        "actions": actions.schema(),
    }


def mlp_head(layers):
    """Configure the actor and critic tanh MLPs built by SB3."""
    return {"net_arch": layers, "activation_fn": torch.nn.Tanh}


def build_model(cfg, env):
    options = dict(cfg.encoder)
    name = options.pop("name")
    if name not in ENCODERS:
        raise ValueError(f"Unknown encoder {name!r}, choose from {list(ENCODERS)}")
    if name == "tcn" and "neighbour_measurements" in options.get("inputs", ()):
        columns = env.observer.memory.columns
        options["neighbour_columns"] = [
            index for index, column in enumerate(columns) if column.startswith("absolute.value.")
        ]
        options["neighbour_validity_columns"] = [
            index for index, column in enumerate(columns) if column.startswith("absolute.valid.")
        ]
    train = cfg.training
    torch.set_num_threads(train.threads)
    model = PPO(
        "MultiInputPolicy", env, seed=train.seed, device=train.device,
        policy_kwargs={
            "features_extractor_class": ENCODERS[name],
            "features_extractor_kwargs": options,
            "share_features_extractor": train.share_encoder,
            **mlp_head(train.head),
        },
        **train.ppo,
    )
    # SB3 includes these JSON-compatible attributes in periodic and final zip files.
    model.sem_config = asdict(cfg)
    model.sem_schema = schema(env.observer, env.actions)
    return model


def load_controller(path: Path, device="cpu") -> tuple[Experiment, Controller]:
    if not Path(path).is_file():
        raise FileNotFoundError(f"Missing PPO checkpoint {path}. Run python -m sem_agent.train first.")
    model = PPO.load(path, device=device)
    if not hasattr(model, "sem_config") or not hasattr(model, "sem_schema"):
        raise ValueError("Expected a sem_agent checkpoint with embedded config and feature schema")
    cfg = Experiment.from_dict(model.sem_config)
    torch.set_num_threads(cfg.training.threads)
    actions = build_actions(**cfg.actions)
    controller = Controller(Policy(model, actions), cfg)
    if (model.sem_schema != schema(controller.observer, actions)
            or model.observation_space != controller.observer.memory.space
            or model.action_space != actions.space):
        raise ValueError("Checkpoint schema or actions differ from the installed implementation")
    return cfg, controller
