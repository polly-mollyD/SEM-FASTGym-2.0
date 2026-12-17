"""Train full-history PPO on the training volumes of one explicit split."""

import argparse
import hashlib
import platform
import re
from dataclasses import asdict, replace
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.logger import configure

from .config import DEFAULT_CONFIG, Experiment, write_json
from .env import HistoryEnv
from .ppo import build_model
from .tracker import RunLog, utc, git_revision


class RolloutMetrics(BaseCallback):
    """Keep the original environment rewards visible before SB3 timeout bootstrapping."""

    def __init__(self, run):
        super().__init__()
        self.run = run
        self.collected = False

    def _on_rollout_end(self):
        self.collected = True

    def _on_rollout_start(self):
        # SB3 calls rollout_end before PPO.train(). Count only after it returns.
        if self.collected:
            self.collected = False
            self.run.persist(actual_rollouts=self.run.row["actual_rollouts"] + 1,
                             actual_timesteps=self.num_timesteps)

    def _on_training_end(self):
        self._on_rollout_start()

    def _on_step(self):
        if self.n_calls % 256 == 0:
            self.run.persist(actual_timesteps=self.num_timesteps)
        for info in self.locals["infos"]:
            for key, value in info["reward_components"].items():
                self.logger.record_mean(f"reward/{key}", value)
            if info["outcome"] is not None:
                for label in ("success", "wrong_stop", "truncated", "left_area"):
                    self.logger.record_mean(f"outcome/{label}", float(info["outcome"] == label))
                self.logger.record_mean("rollout/acquisitions", info["acquisitions"])
        return True


def provenance(cfg):
    packages = ("numpy", "opencv-python", "gymnasium", "torch", "stable-baselines3")
    source = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        source.update(path.name.encode())
        source.update(path.read_bytes())
    return {
        "revision": git_revision(), "python": platform.python_version(),
        "sem_agent_sha256": source.hexdigest(),
        "versions": {p: version(p) for p in packages},
        "volumes_csv_sha256": hashlib.sha256(
            (Path(cfg.dataset_root) / "volumes.csv").read_bytes()
        ).hexdigest(),
    }


def create_run_directory(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    highest = 0
    for path in root.iterdir():
        match = re.fullmatch(r"RUN_([0-9]+)_[0-9]{8}_[0-9]{6}", path.name)
        if match and path.is_dir():
            highest = max(highest, int(match[1]))
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    while True:
        highest += 1
        path = root / f"RUN_{highest:03d}_{stamp}"
        try:
            path.mkdir()
            return path
        except FileExistsError:
            continue


def train(cfg: Experiment, output: Path | None = None, *, owner=None, hypothesis=None):
    settings = cfg.training
    if output is None:
        output = create_run_directory(Path("outputs"))
    else:
        output.mkdir(parents=True, exist_ok=False)
    print(f"Run directory: {output}", flush=True)
    run = RunLog(output, owner, hypothesis, cfg)
    model = env = None
    try:
        run.persist(started=utc(), status="Training")
        write_json(output / "config.json", asdict(cfg))
        env = HistoryEnv(cfg)
        model = build_model(cfg, env)
        write_json(output / "schema.json", model.sem_schema)
        metadata = provenance(cfg)
        metadata["device"] = str(model.device)
        run.begin(cfg, env, model, metadata)
        write_json(output / "training.json", metadata)
        callbacks = [RolloutMetrics(run)]
        if settings.checkpoint_interval:
            callbacks.append(CheckpointCallback(
                save_freq=settings.checkpoint_interval, save_path=str(output / "checkpoints"),
                name_prefix="ppo",
            ))
        logger = configure(str(output), ["stdout", "csv"])
        model.set_logger(logger)
        start = perf_counter()
        hook = model.policy.optimizer.register_step_post_hook(run.optimizer_step)
        try:
            model.learn(total_timesteps=settings.total_timesteps, callback=callbacks)
        finally:
            hook.remove()
            logger.close()
        metadata.update(elapsed_seconds=perf_counter() - start, transitions=model.num_timesteps)
        model.save(output / "model.zip")
        write_json(output / "training.json", metadata)
        run.finish("Completed", model)
        return model
    except BaseException as error:
        run.finish("Cancelled" if isinstance(error, KeyboardInterrupt) else "Failed", model, error)
        raise
    finally:
        if env is not None:
            env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--variant", help="Named overrides in the config's variants object")
    parser.add_argument("--output", type=Path, help="New run directory (default: outputs/RUN_NNN_YYYYMMDD_HHMMSS)")
    parser.add_argument("--dataset-root", type=str)
    parser.add_argument("--timesteps", type=int, help="SB3 rounds up to a complete rollout")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--owner")
    parser.add_argument("--hypothesis")
    args = parser.parse_args()
    cfg = Experiment.load(args.config, args.variant)
    if args.dataset_root:
        cfg = replace(cfg, dataset_root=args.dataset_root)
    settings = cfg.training
    if args.timesteps is not None:
        settings = replace(settings, total_timesteps=args.timesteps)
    if args.seed is not None:
        settings = replace(settings, seed=args.seed)
    train(replace(cfg, training=settings), args.output, owner=args.owner, hypothesis=args.hypothesis)


if __name__ == "__main__":
    main()
