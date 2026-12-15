"""Train full-history PPO on the training volumes of one explicit split."""

import argparse
import hashlib
import platform
import subprocess
from dataclasses import asdict, replace
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.logger import configure

from .config import DEFAULT_CONFIG, Experiment, write_json
from .env import HistoryEnv
from .ppo import build_model


class RolloutMetrics(BaseCallback):
    """Keep the original environment rewards visible before SB3 timeout bootstrapping."""

    def _on_step(self):
        for info in self.locals["infos"]:
            for key, value in info["reward_components"].items():
                self.logger.record_mean(f"reward/{key}", value)
            if info["outcome"] is not None:
                for label in ("success", "wrong_stop", "truncated", "left_area"):
                    self.logger.record_mean(f"outcome/{label}", float(info["outcome"] == label))
                self.logger.record_mean("rollout/acquisitions", info["acquisitions"])
        return True


def provenance(cfg):
    try:
        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        revision = None
    packages = ("numpy", "opencv-python", "gymnasium", "torch", "stable-baselines3")
    source = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        source.update(path.name.encode())
        source.update(path.read_bytes())
    return {
        "revision": revision, "python": platform.python_version(),
        "sem_agent_sha256": source.hexdigest(),
        "versions": {p: version(p) for p in packages},
        "volumes_csv_sha256": hashlib.sha256(
            (Path(cfg.dataset_root) / "volumes.csv").read_bytes()
        ).hexdigest(),
    }


def train(cfg: Experiment, output: Path):
    settings = cfg.training
    env = HistoryEnv(cfg)
    try:
        model = build_model(cfg, env)
        output.mkdir(parents=True, exist_ok=False)
        write_json(output / "config.json", asdict(cfg))
        write_json(output / "schema.json", model.sem_schema)
        metadata = provenance(cfg)
        metadata["device"] = str(model.device)
        write_json(output / "training.json", metadata)
        callbacks = [RolloutMetrics()]
        if settings.checkpoint_interval:
            callbacks.append(CheckpointCallback(
                save_freq=settings.checkpoint_interval, save_path=str(output / "checkpoints"),
                name_prefix="ppo",
            ))
        logger = configure(str(output), ["stdout", "csv"])
        model.set_logger(logger)
        start = perf_counter()
        try:
            model.learn(total_timesteps=settings.total_timesteps, callback=callbacks)
        finally:
            logger.close()
        metadata.update(elapsed_seconds=perf_counter() - start, transitions=model.num_timesteps)
        model.save(output / "model.zip")
        write_json(output / "training.json", metadata)
        return model
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--variant", help="Named overrides in the config's variants object")
    parser.add_argument("--output", type=Path, required=True, help="New run directory")
    parser.add_argument("--dataset-root", type=str)
    parser.add_argument("--timesteps", type=int, help="SB3 rounds up to a complete rollout")
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    cfg = Experiment.load(args.config, args.variant)
    if args.dataset_root:
        cfg = replace(cfg, dataset_root=args.dataset_root)
    settings = cfg.training
    if args.timesteps is not None:
        settings = replace(settings, total_timesteps=args.timesteps)
    if args.seed is not None:
        settings = replace(settings, seed=args.seed)
    train(replace(cfg, training=settings), args.output)


if __name__ == "__main__":
    main()
