"""Resolve volume splits once and persist the concrete lists with each run."""

import json
from dataclasses import dataclass
from pathlib import Path

from sem_fastgym.rewards import OracleRewardConfig

DEFAULT_CONFIG = Path("configs/full_history.json")
DEFAULT_MEMORY = {
    "channels": ["absolute", "first", "previous"],
    "validity_flags": True,
    "epsilon": 1e-8,
    "floors": {},
}


def write_json(path: Path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def resolve_split(split: dict, *, allow_train_only: bool = False) -> dict[str, list[str]]:
    if "file" in split:
        if set(split) != {"file", "fold"}:
            raise ValueError("A fold split requires exactly file and fold")
        plan = json.loads(Path(split["file"]).read_text(encoding="utf-8"))
        entry = next((f for f in plan["folds"] if f["fold"] == split["fold"]), None)
        if entry is None:
            raise ValueError(f"Unknown fold {split['fold']}")
        split = {k: v for k, v in entry.items() if k != "fold"}
    required = {"train"} if allow_train_only else {"train", "val"}
    if not required <= split.keys() <= {"train", "val", "test"}:
        if allow_train_only:
            raise ValueError("Explicit split requires train and optionally val/test")
        raise ValueError("Explicit split requires train, val and optionally test")
    seen = set()
    for name, ids in split.items():
        if (not isinstance(ids, list) or not ids or not all(isinstance(v, str) and v for v in ids)
                or len(set(ids)) != len(ids) or seen.intersection(ids)):
            raise ValueError(f"Empty, duplicate or overlapping volumes in {name}")
        seen.update(ids)
    return split


@dataclass(frozen=True)
class Training:
    seed: int
    device: str
    threads: int
    cache_size: int
    total_timesteps: int
    checkpoint_interval: int
    head: list[int]
    share_encoder: bool
    ppo: dict

    def __post_init__(self):
        if self.total_timesteps < 1 or self.threads < 1 or self.checkpoint_interval < 0:
            raise ValueError("Invalid training steps, thread count or checkpoint interval")
        if not 1 < self.ppo["batch_size"] <= self.ppo["n_steps"]:
            raise ValueError("Expected 1 < batch_size <= n_steps for a single simulator")


@dataclass(frozen=True)
class Evaluation:
    split: str
    seed: int
    starts_per_volume: int | None
    baselines: list[str]
    trace_episodes: int = 0
    reserve: bool = False

    def __post_init__(self):
        if type(self.reserve) is not bool:
            raise ValueError("evaluation.reserve must be a Boolean")


@dataclass(frozen=True)
class Experiment:
    dataset_root: str
    split: dict[str, list[str]]
    max_steps: int
    open_world_margin: int | None
    features: list[dict]
    memory: dict
    actions: dict
    reward: OracleRewardConfig
    encoder: dict
    training: Training
    evaluation: Evaluation
    spectral_fit: dict | None = None
    variant: str | None = None

    @classmethod
    def from_dict(cls, data: dict, variant: str | None = None):
        params = dict(data)
        variants = params.pop("variants", {})
        memory = params.get("memory", {})
        if not isinstance(memory, dict):
            raise ValueError("memory configuration must be an object")
        params["memory"] = {**DEFAULT_MEMORY, **memory}
        if variant == "plain47" and variant not in variants and "baseline_config" in variants:
            variant = "baseline_config"
        if variant is not None:
            if variant not in variants:
                raise ValueError(f"Unknown variant {variant!r}, choose from {list(variants)}")
            for key, value in variants[variant].items():
                # Lists replace whole module sets. Dictionaries override just the named options.
                merge = key not in {"encoder", "split"} and isinstance(params.get(key), dict)
                if merge and isinstance(value, dict):
                    params[key] = {**params[key], **value}
                else:
                    params[key] = value
            params["variant"] = variant
        evaluation = params.get("evaluation")
        if not isinstance(evaluation, dict):
            raise ValueError("evaluation configuration must be an object")
        evaluation_split = evaluation.get("split")
        params["split"] = resolve_split(params["split"], allow_train_only=True)
        if evaluation_split not in params["split"]:
            raise ValueError(
                f"Evaluation split {evaluation_split!r} is not configured; "
                f"available splits are {list(params['split'])}"
            )
        params["reward"] = OracleRewardConfig(**params["reward"])
        params["training"] = Training(**params["training"])
        params["evaluation"] = Evaluation(**params["evaluation"])
        return cls(**params)

    @classmethod
    def load(cls, path=DEFAULT_CONFIG, variant=None):
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")), variant)

    def volumes(self, name: str) -> list[str]:
        if name not in self.split:
            raise ValueError(f"Missing split {name!r}, configured splits are {list(self.split)}")
        root = Path(self.dataset_root)
        if not (root / "volumes.csv").is_file():
            raise FileNotFoundError(
                f"Missing {root / 'volumes.csv'}. Set dataset_root to the extracted dataset "
                "or run python scripts/download_dataset.py once."
            )
        missing = [vid for vid in self.split[name] if not (root / vid).is_dir()]
        if missing:
            raise FileNotFoundError(f"Missing volumes in {root}: {missing}")
        return self.split[name]
