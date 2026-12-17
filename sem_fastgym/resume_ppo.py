"""Continue a crashed PPO run from a checkpoint into a new run directory.

    python -u outputs/resume_ppo.py <config.json> <checkpoint.zip> <old_run_dir> <new_output_dir>

Run from the repo root. The old run is only read. No per-episode CSV and no
validation callback (neither changes training), and no checkpoint pruning.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, ".")


def main():
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import CheckpointCallback

    from sem_fastgym.agent import artifacts
    from sem_fastgym.agent.config import RunConfig
    from scripts.train_agent import _build_factory

    config_path, checkpoint, old_run, output = sys.argv[1:]
    config = RunConfig.load(config_path).with_overrides(output_dir=output)
    factory = _build_factory(config)
    run_dir = Path(output) / "paper_fold0"
    artifacts.save_static_artifacts(
        run_dir, config=config, feature_config=factory.feature_config, normalizer=factory.normalizer,
        split=factory.split, observation_layout=factory.observation_layout(),
    )
    for name in ("normalizer.json", "split_info.json"):
        old, new = (json.loads((Path(d) / name).read_text()) for d in (old_run, run_dir))
        assert old == new, f"{name} differs from the original run"

    model = PPO.load(checkpoint, env=factory.make_train_env(), device=config.device)
    remaining = config.total_timesteps - model.num_timesteps
    print(f"resuming at {model.num_timesteps:,}, {remaining:,} steps to go", flush=True)
    callback = CheckpointCallback(config.checkpoint_interval, str(run_dir / "checkpoints"), name_prefix="ckpt")
    model.learn(total_timesteps=remaining, callback=callback, reset_num_timesteps=False)
    model.save(str(run_dir / artifacts.MODEL_FILENAME))
    print("done", flush=True)


if __name__ == "__main__":
    main()
