"""Evaluate saved sem_agent PPO checkpoints on fixed train and validation starts."""

import argparse
import csv
import hashlib
import json
import math
import os
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, is_zipfile

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

SPLITS = {"train": ("Train", "#166f86"), "val": ("Validation", "#c25b34")}
METRICS = (
    "n_volumes", "n_episodes", "n_success", "n_wrong_stop", "n_left_area",
    "n_truncated", "exact_success", "macro_success", "mean_steps",
)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def file_sha256(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_report(run_dir, rows, starts):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import EngFormatter, MaxNLocator

    fields = ("timesteps", "split", "status", *METRICS)
    with TemporaryDirectory(dir=run_dir) as temporary:
        temporary = Path(temporary)
        csv_path = temporary / "checkpoint_evaluation.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows.values())
        csv_path.replace(run_dir / csv_path.name)

        figure, axes = plt.subplots(2, 1, sharex=True, figsize=(10, 7), layout="constrained")
        evaluated = [row for row in rows.values() if row["status"] == "evaluated"]
        if evaluated:
            first = min(row["timesteps"] for row in evaluated)
            last = max(row["timesteps"] for row in evaluated)
            for split, (label, color) in SPLITS.items():
                points = [row for row in rows.values()
                          if row["split"] == split and first <= row["timesteps"] <= last]
                steps = [row["timesteps"] for row in points]
                for ax, metric, scale in zip(axes, ("exact_success", "mean_steps"), (100, 1)):
                    ax.plot(steps, [row.get(metric, math.nan) * scale for row in points],
                            ".-", color=color, label=label, clip_on=False)
            axes[0].set_ylim(0, max(30, 100 * max(row["exact_success"] for row in evaluated) + 5))
            validation = [row for row in evaluated if row["split"] == "val"]
            if validation:
                best = max(validation, key=lambda row: row["exact_success"])
                axes[0].scatter(best["timesteps"], 100 * best["exact_success"],
                                s=100, facecolors="none", edgecolors=SPLITS["val"][1],
                                linewidths=1.6, zorder=4, clip_on=False)
            axes[1].set_ylim(0, 1.05 * max(row["mean_steps"] for row in evaluated))
            right = last + (last - first) * 0.02 if last > first else axes[1].get_xlim()[1]
            axes[1].set_xlim(first, right)
            axes[0].legend()
        else:
            axes[0].text(0.5, 0.5, "No evaluated checkpoints", transform=axes[0].transAxes,
                         ha="center", va="center")
        for ax in axes:
            ax.grid(alpha=0.25)
        axes[0].set_title(f"{run_dir.name} · up to {starts} starts per volume")
        axes[0].set_ylabel("Exact success (%)")
        axes[1].set_ylabel("Mean steps per episode")
        axes[1].set_xlabel("Training timesteps")
        axes[1].xaxis.set_major_locator(MaxNLocator(nbins=10, integer=True))
        axes[1].xaxis.set_major_formatter(EngFormatter())
        for extension in ("png", "pdf"):
            plot = temporary / f"checkpoint_evaluation.{extension}"
            figure.savefig(plot, dpi=160)
            plot.replace(run_dir / plot.name)
        plt.close(figure)


def evaluate_split(agent, cfg, dest, identity):
    from sem_agent.evaluate import evaluate
    from sem_agent.tracker import evaluation_fields
    from sem_fastgym.dataset import load_volume_manifest

    manifest = load_volume_manifest(cfg.dataset_root)
    expected = {volume: min(cfg.evaluation.starts_per_volume, int(manifest[volume]["n_images"]))
                for volume in cfg.volumes(cfg.evaluation.split)}

    def metrics(path):
        summary = read_json(path / "summary.json")["ppo"]
        episodes = read_json(path / "ppo.json")["episodes"]
        counts = evaluation_fields(summary, episodes, sum(expected.values()))
        if Counter(episode["volume_id"] for episode in episodes) != expected:
            raise ValueError(f"Unexpected volume coverage in {path}")
        scenarios = [{"volume_id": e["volume_id"], "start": e["start_offset"], "seed": cfg.evaluation.seed,
                      "max_steps": cfg.max_steps, "open_world_margin": cfg.open_world_margin} for e in episodes]
        if scenarios != read_json(path / "scenarios.json"):
            raise ValueError(f"Scenario manifest mismatch in {path}")
        if not math.isclose(mean(e["steps"] for e in episodes), summary["mean_steps"], abs_tol=1e-6):
            raise ValueError(f"Inconsistent benchmark mean_steps in {path}")
        return {name: counts[name] if name in counts else summary[name] for name in METRICS}

    if dest.is_dir():
        if read_json(dest / "checkpoint.json") != identity:
            raise ValueError(f"Conflicting checkpoint metadata in {dest}")
        return metrics(dest)

    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as temporary:
        work = Path(temporary) / "evaluation"
        evaluate(cfg, work, agent)
        result = metrics(work)
        (work / "checkpoint.json").write_text(json.dumps(identity, indent=2), encoding="utf-8")
        work.rename(dest)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True, help="Run directory containing checkpoints/")
    parser.add_argument("--max-timestep", type=int, required=True, help="Inclusive upper bound")
    parser.add_argument("--interval", type=int, default=50_000, help="Checkpoint spacing (default 50000)")
    parser.add_argument("--starts-per-volume", type=int, default=64, help="Starts per train and val volume (default 64)")
    args = parser.parse_args()
    if args.max_timestep < 0 or args.interval < 1 or args.starts_per_volume < 1:
        parser.error("Use a nonnegative maximum and positive interval and starts per volume")
    run_dir = args.run_dir.resolve()
    if not (run_dir / "checkpoints").is_dir():
        parser.error(f"No checkpoints/ directory under {run_dir}")

    # Checkpoint dataset paths are relative to the repository in standard training runs.
    os.chdir(REPO)
    import cv2
    from sem_agent.ppo import load_controller
    from sem_agent.tracker import git_revision

    cv2.setNumThreads(1)
    tracker_path = run_dir / "tracker.json"
    run_id = read_json(tracker_path).get("run_id") if tracker_path.is_file() else None
    revision = git_revision()
    steps = range(0, args.max_timestep + 1, args.interval)
    models = {step: run_dir / "checkpoints" / f"ppo_{step}_steps.zip" for step in steps}
    rows = {(step, split): {"timesteps": step, "split": split,
                            "status": "pending" if models[step].is_file() else "missing"}
            for step in steps for split in SPLITS}
    cached_cfg = None
    extractor = None
    scenario_manifests = {}
    for step, model_path in models.items():
        if not model_path.is_file():
            continue
        try:
            if not is_zipfile(model_path):
                raise BadZipFile("ZIP is incomplete or invalid")
            cfg, agent = load_controller(model_path)
        except (BadZipFile, EOFError) as error:
            for split in SPLITS:
                rows[step, split]["status"] = "unreadable"
            print(f"Skipping {model_path.name}: {error}", file=sys.stderr, flush=True)
            continue
        model = agent.policy.model
        checkpoint_run_id = getattr(model, "sem_run_id", None)
        if model.num_timesteps != step or (run_id is not None and checkpoint_run_id != run_id):
            raise ValueError(f"Timesteps or run ID mismatch in {model_path}")
        if cfg != cached_cfg:
            if cached_cfg is not None:
                raise ValueError(f"Embedded configuration changed within the run: {model_path}")
            cached_cfg = cfg
            extractor = agent.observer.extractor
            extractor.cache_size = cfg.training.cache_size
        agent.observer.extractor = extractor
        identity = {"path": model_path.name, "sha256": file_sha256(model_path), "transitions": step,
                    "run_id": checkpoint_run_id, "revision": revision,
                    "volumes_sha256": file_sha256(Path(cfg.dataset_root) / "volumes.csv")}

        for split in SPLITS:
            settings = replace(cfg.evaluation, split=split, starts_per_volume=args.starts_per_volume, baselines=[])
            split_cfg = replace(cfg, evaluation=settings)
            protocol = {**identity, "settings": vars(settings)}
            key = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()[:16]
            dest = run_dir / "checkpoint_evaluation_details" / f"{step}_{split}_{key}"
            print(f"{step:,} timesteps · {split}", flush=True)
            result = evaluate_split(agent, split_cfg, dest, protocol)
            scenarios = read_json(dest / "scenarios.json")
            if scenario_manifests.setdefault(split, scenarios) != scenarios:
                raise ValueError(f"Scenarios changed at checkpoint {step} for {split}")
            rows[step, split].update(status="evaluated", **result)
        write_report(run_dir, rows, args.starts_per_volume)

    write_report(run_dir, rows, args.starts_per_volume)
    done = sum(row["status"] == "evaluated" for row in rows.values())
    print(f"Evaluated {done}/{len(rows)} checkpoint/split pairs. Results: {run_dir}")


if __name__ == "__main__":
    main()
