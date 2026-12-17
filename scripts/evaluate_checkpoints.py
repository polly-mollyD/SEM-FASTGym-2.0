"""Evaluate saved PPO checkpoints or ONNX bundles on fixed scenarios."""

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

    fields = ("timesteps", "split", "controller", "status", *METRICS)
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
            for name in dict.fromkeys(row.get("controller", "ppo") for row in evaluated):
                reserve = name.endswith("_reserve")
                for split, (label, color) in SPLITS.items():
                    points = [row for row in rows.values() if row.get("controller", "ppo") == name
                              and row["split"] == split and first <= row["timesteps"] <= last]
                    measured = [row for row in points if row["status"] == "evaluated"]
                    if not measured:
                        continue
                    steps = [row["timesteps"] for row in points]
                    for ax, metric, scale in zip(axes, ("exact_success", "mean_steps"), (100, 1)):
                        ax.plot(steps, [row.get(metric, math.nan) * scale for row in points],
                                marker="x" if reserve else ".", linestyle="--" if reserve else "-",
                                color=color, label=f"{label} + Reserve" if reserve else label, clip_on=False)
                    if split == "val":
                        best = max(measured, key=lambda row: row["exact_success"])
                        axes[0].scatter(best["timesteps"], 100 * best["exact_success"],
                                        s=100, facecolors="none", edgecolors=color,
                                        linewidths=1.6, zorder=4, clip_on=False)
            axes[0].set_ylim(0, max(30, 100 * max(row["exact_success"] for row in evaluated) + 5))
            axes[1].set_ylim(0, 1.05 * max(row["mean_steps"] for row in evaluated))
            if first == last:
                # Leave room on both sides of the marker without suggesting other sampled steps.
                padding = max(1, first * 0.02)
                axes[1].set_xlim(first - padding, first + padding)
                axes[1].set_xticks([first])
            else:
                axes[1].set_xlim(first, last + (last - first) * 0.02)
                axes[1].xaxis.set_major_locator(MaxNLocator(nbins=10, integer=True))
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
        axes[1].xaxis.set_major_formatter(EngFormatter())
        for extension in ("png", "pdf"):
            plot = temporary / f"checkpoint_evaluation.{extension}"
            figure.savefig(plot, dpi=160)
            plot.replace(run_dir / plot.name)
        plt.close(figure)


def evaluate_split(agent, cfg, dest, identity, names, paper_onnx=None):
    from sem_agent.evaluate import evaluate
    from sem_agent.tracker import evaluation_fields
    from sem_fastgym.dataset import load_volume_manifest

    manifest = load_volume_manifest(cfg.dataset_root)
    expected = {volume: min(cfg.evaluation.starts_per_volume, int(manifest[volume]["n_images"]))
                for volume in cfg.volumes(cfg.evaluation.split)}

    def metrics(path, name):
        summary = read_json(path / "summary.json")[name]
        episodes = read_json(path / f"{name}.json")["episodes"]
        counts = evaluation_fields(summary, episodes, sum(expected.values()))
        if Counter(episode["volume_id"] for episode in episodes) != expected:
            raise ValueError(f"Unexpected volume coverage in {path}")
        scenarios = [{"volume_id": e["volume_id"], "start": e["start_offset"], "seed": cfg.evaluation.seed,
                      "max_steps": cfg.max_steps, "open_world_margin": cfg.open_world_margin} for e in episodes]
        if scenarios != read_json(path / "scenarios.json"):
            raise ValueError(f"Scenario manifest mismatch in {path}")
        if not math.isclose(mean(e["steps"] for e in episodes), summary["mean_steps"], abs_tol=1e-6):
            raise ValueError(f"Inconsistent benchmark mean_steps in {path}")
        successes = Counter(e["volume_id"] for e in episodes if e["outcome"] == "success")
        rates = {volume: successes[volume] / total for volume, total in expected.items()}
        for volume, rate in rates.items():
            if not math.isclose(rate, summary["per_volume"][volume]["exact_success"], abs_tol=1e-6):
                raise ValueError(f"Inconsistent success rate for {volume} in {path}")
        return {name: counts[name] if name in counts else summary[name] for name in METRICS}, rates

    if dest.is_dir():
        if read_json(dest / "checkpoint.json") != identity:
            raise ValueError(f"Conflicting checkpoint metadata in {dest}")
        return {name: metrics(dest, name) for name in names}

    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as temporary:
        work = Path(temporary) / "evaluation"
        evaluate(cfg, work, agent, paper_onnx=paper_onnx, volume_report=False)
        result = {name: metrics(work, name) for name in names}
        (work / "checkpoint.json").write_text(json.dumps(identity, indent=2), encoding="utf-8")
        work.rename(dest)
    return result


def parse_onnx_checkpoint(value):
    step, separator, path = value.partition("=")
    if not separator or not step.isdecimal() or not path:
        raise argparse.ArgumentTypeError("Expected TIMESTEP=BUNDLE_DIRECTORY")
    bundle = Path(path).resolve()
    if not all((bundle / name).is_file() for name in ("policy.onnx", "deploy_meta.json")):
        raise argparse.ArgumentTypeError(f"Missing policy.onnx or deploy_meta.json in {bundle}")
    return int(step), bundle


def main():
    from sem_agent.controllers import BASELINES

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True, help="Output directory; PPO mode reads its checkpoints/")
    parser.add_argument("--max-timestep", type=int, required=True, help="Inclusive upper bound")
    parser.add_argument("--interval", type=int, default=50_000, help="Checkpoint spacing (default 50000)")
    parser.add_argument("--starts-per-volume", type=int, default=64, help="Starts per train and val volume (default 64)")
    parser.add_argument("--paper-onnx", type=parse_onnx_checkpoint, action="append", default=[],
                        metavar="TIMESTEP=BUNDLE_DIRECTORY", help="Repeat for each available ONNX checkpoint")
    parser.add_argument("--config", type=Path, help="Override evaluation settings of PPO, or configure the ONNX benchmark")
    parser.add_argument("--reserve", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--split", choices=SPLITS, action="append", help="Repeat for both splits (default: both)")
    parser.add_argument("--reference-baseline", choices=BASELINES,
                        help="Measure one baseline on the matched validation starts and plot its success rate")
    args = parser.parse_args()
    if args.max_timestep < 0 or args.interval < 1 or args.starts_per_volume < 1:
        parser.error("Use a nonnegative maximum and positive interval and starts per volume")
    run_dir = args.run_dir.resolve()
    bundles = dict(args.paper_onnx)
    if len(bundles) != len(args.paper_onnx) or any(step > args.max_timestep for step in bundles):
        parser.error("Provide one bundle per timestep within --max-timestep")
    if not bundles and not (run_dir / "checkpoints").is_dir():
        parser.error(f"No checkpoints/ directory under {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=True)
    config_path = args.config.resolve() if args.config else None

    # Checkpoint dataset paths are relative to the repository in standard training runs.
    os.chdir(REPO)
    import cv2
    from sem_agent.config import Experiment
    from sem_agent.evaluate import onnx_identity, paper_config
    from sem_agent.reporting import write_checkpoint_report
    from sem_agent.tracker import git_revision

    cv2.setNumThreads(1)
    tracker_path = run_dir / "tracker.json"
    run_id = read_json(tracker_path).get("run_id") if tracker_path.is_file() else None
    revision = git_revision()
    steps = sorted(set(range(0, args.max_timestep + 1, args.interval)) | bundles.keys())
    models = bundles or {step: path for step in steps
                         if (path := run_dir / "checkpoints" / f"ppo_{step}_steps.zip").is_file()}
    splits = tuple(dict.fromkeys(args.split or SPLITS))
    if args.reference_baseline and "val" not in splits:
        parser.error("--reference-baseline requires the validation split")
    supplied = (paper_config(config_path) if bundles else Experiment.load(config_path) if config_path else None)
    base_name = "paper_onnx" if bundles else "ppo"
    unreadable = set()
    rows = {}
    cached_cfg = None
    extractor = None
    scenario_manifests = {}
    volume_rates = {}
    reference = None
    for step, model_path in models.items():
        if bundles:
            cfg, agent, identity = supplied, None, onnx_identity(model_path)
        else:
            from sem_agent.ppo import load_controller
            try:
                if not is_zipfile(model_path):
                    raise BadZipFile("ZIP is incomplete or invalid")
                cfg, agent = load_controller(model_path)
            except (BadZipFile, EOFError) as error:
                unreadable.add(step)
                print(f"Skipping {model_path.name}: {error}", file=sys.stderr, flush=True)
                continue
            model = agent.policy.model
            checkpoint_run_id = getattr(model, "sem_run_id", None)
            if model.num_timesteps != step or (run_id is not None and checkpoint_run_id != run_id):
                raise ValueError(f"Timesteps or run ID mismatch in {model_path}")
            if cached_cfg is not None and cfg != cached_cfg:
                raise ValueError(f"Embedded configuration changed within the run: {model_path}")
            if cached_cfg is None:
                cached_cfg = cfg
                extractor = agent.observer.extractor
                extractor.cache_size = cfg.training.cache_size
            agent.observer.extractor = extractor
            identity = {"path": model_path.name, "sha256": file_sha256(model_path),
                        "run_id": checkpoint_run_id, "revision": revision}

        evaluation = supplied.evaluation if supplied else cfg.evaluation
        reserve = evaluation.reserve if args.reserve is None else args.reserve
        names = (base_name, f"{base_name}_reserve") if reserve else (base_name,)
        identity.update(transitions=step, volumes_sha256=file_sha256(Path(cfg.dataset_root) / "volumes.csv"))
        for split in splits:
            settings = replace(evaluation, split=split, starts_per_volume=args.starts_per_volume,
                               baselines=[], reserve=reserve)
            split_cfg = replace(cfg, evaluation=settings)
            protocol = {**identity, "settings": vars(settings), "max_steps": cfg.max_steps,
                        "open_world_margin": cfg.open_world_margin, "volumes": cfg.volumes(split)}
            key = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()[:16]
            dest = run_dir / "checkpoint_evaluation_details" / f"{step}_{split}_{key}"
            print(f"{step:,} timesteps · {split}", flush=True)
            result = evaluate_split(agent, split_cfg, dest, protocol, names, model_path if bundles else None)
            scenarios = read_json(dest / "scenarios.json")
            if scenario_manifests.setdefault(split, scenarios) != scenarios:
                raise ValueError(f"Scenarios changed at checkpoint {step} for {split}")
            for name, (metrics, rates) in result.items():
                rows[step, split, name] = metrics
                if split == "val":
                    volume_rates[step, name] = rates
            if split == "val" and args.reference_baseline and reference is None:
                baseline = args.reference_baseline
                baseline_cfg = replace(split_cfg, evaluation=replace(settings, baselines=[baseline], reserve=False))
                baseline_protocol = {
                    **{key: protocol[key] for key in ("revision", "volumes_sha256", "max_steps",
                                                     "open_world_margin", "volumes")},
                    "settings": vars(baseline_cfg.evaluation),
                }
                key = hashlib.sha256(json.dumps(baseline_protocol, sort_keys=True).encode()).hexdigest()[:16]
                baseline_dest = run_dir / "checkpoint_evaluation_details" / f"reference_{key}"
                baseline_result = evaluate_split(None, baseline_cfg, baseline_dest, baseline_protocol, (baseline,))
                if read_json(baseline_dest / "scenarios.json") != scenarios:
                    raise ValueError(f"Reference baseline {baseline} used different validation starts")
                reference = baseline, baseline_result[baseline][0]["exact_success"]
        write_report(run_dir, report_rows(rows, steps, splits, names, models, unreadable), args.starts_per_volume)

    evaluation_cfg = supplied or cached_cfg
    reserve = args.reserve if args.reserve is not None else bool(evaluation_cfg and evaluation_cfg.evaluation.reserve)
    names = (base_name, f"{base_name}_reserve") if reserve else (base_name,)
    report = report_rows(rows, steps, splits, names, models, unreadable)
    write_report(run_dir, report, args.starts_per_volume)
    write_checkpoint_report(run_dir / "checkpoint_success_by_volume.png", report, volume_rates,
                            evaluation_cfg.max_steps if evaluation_cfg else None, reference)
    evaluated_steps = {step for step, _, _ in rows}
    print(f"Checkpoints evaluated: {len(evaluated_steps)} of {len(steps)}; "
          f"missing: {len(steps) - len(models)}; unreadable: {len(unreadable)}.")
    print(f"Completed {len(rows)} split/controller evaluations. Results: {run_dir}")


def report_rows(results, steps, splits, names, models, unreadable):
    rows = {}
    for step in steps:
        for split in splits:
            for name in names:
                key = (step, split, name)
                status = "missing" if step not in models else "unreadable" if step in unreadable else "pending"
                rows[key] = {"timesteps": step, "split": split, "controller": name, "status": status}
                if key in results:
                    rows[key].update(status="evaluated", **results[key])
    return rows


if __name__ == "__main__":
    main()
