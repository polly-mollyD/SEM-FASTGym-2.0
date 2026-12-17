"""Matched-start evaluation via the authors' simulator-mode benchmark."""

import argparse
import csv
import hashlib
from contextlib import nullcontext
from time import perf_counter
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from sem_fastgym import evaluate_controller

from .config import DEFAULT_CONFIG, Experiment, write_json
from .controllers import AUTHOR_BASELINES, BASELINES, Episode, OnnxReference
from .reserve import Reserve
from .tracker import git_revision, primary_evaluation


def benchmark(controller, cfg: Experiment, output: Path, name: str):
    settings = cfg.evaluation
    stats, traces = [], []

    def drive(sim):
        episode = Episode(sim, trace=len(stats) < settings.trace_episodes)
        controller.run(episode)
        if not sim.done:
            raise RuntimeError(f"{name} returned without STOP or a terminal simulator outcome")
        if episode.trace is not None:
            traces.append(episode.trace)
        stats.append({
            "acquisitions": episode.acquisitions, "decisions": episode.decisions,
            "decision_ms": 1000 * episode.decision_seconds,
            "simulator_ms": 1000 * episode.simulator_seconds,
        })

    start = perf_counter()
    result = evaluate_controller(
        drive, cfg.dataset_root, volumes=cfg.volumes(settings.split),
        max_steps=cfg.max_steps, open_world_margin=cfg.open_world_margin,
        max_starts_per_volume=settings.starts_per_volume, seed=settings.seed,
        save_csv=output / f"{name}.csv",
    )
    elapsed = perf_counter() - start
    write_json(output / f"{name}.benchmark.json", result)
    episodes = result.pop("episodes")
    result["evaluation_seconds"] = elapsed
    if len(stats) != len(episodes):
        raise RuntimeError(f"Incomplete episode log for {name}")
    for row, extra in zip(episodes, stats):
        row.update(extra)
    frames = [e["acquisitions"] for e in episodes]
    success = [e["acquisitions"] for e in episodes if e["success"]]
    result.update({
        "n_success": len(success),
        "mean_acquisitions": float(np.mean(frames)),
        "median_acquisitions": float(np.median(frames)),
        "p90_acquisitions": float(np.quantile(frames, 0.9)),
        "mean_acquisitions_success": float(np.mean(success)) if success else None,
        "mean_abs_error_zxy": np.mean(np.abs([e["final_offset"] for e in episodes]), axis=0).tolist(),
        "mean_decision_ms": sum(e["decision_ms"] for e in episodes) / sum(e["decisions"] for e in episodes),
        "mean_controller_ms_per_episode": float(np.mean([e["decision_ms"] for e in episodes])),
        "mean_simulator_ms_per_episode": float(np.mean([e["simulator_ms"] for e in episodes])),
    })
    write_json(output / f"{name}.json", {"episodes": episodes, "traces": traces})
    return result, episodes


def evaluate(cfg: Experiment, output: Path, agent=None, *, paper_onnx=None, volume_report=True):
    """Use fresh simulators and the identical ordered upstream sampler for each controller."""
    settings = cfg.evaluation
    cfg.volumes(settings.split)
    if settings.starts_per_volume is not None and settings.starts_per_volume < 1:
        raise ValueError("starts_per_volume must be positive or null")
    names = settings.baselines
    if len(set(names)) != len(names) or not set(names) <= BASELINES.keys():
        raise ValueError(f"Choose distinct baselines from {list(BASELINES)}")
    controllers = {
        name: (
            BASELINES[name](seed=settings.seed)
            if name in AUTHOR_BASELINES
            else BASELINES[name]()
        )
        for name in names
    }
    if agent is not None:
        controllers["ppo"] = agent
        if settings.reserve:
            controllers["ppo_reserve"] = Reserve(agent)
    if paper_onnx is not None:
        paper = OnnxReference(paper_onnx)
        controllers["paper_onnx"] = paper
        if settings.reserve:
            controllers["paper_onnx_reserve"] = Reserve(paper)
    if not controllers:
        raise ValueError("Supply a model or select at least one baseline")
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "config.json", asdict(cfg))
    manifest = None
    summary = {}
    for name, controller in controllers.items():
        metrics, episodes = benchmark(controller, cfg, output, name)
        scenarios = [
            {"volume_id": e["volume_id"], "start": e["start_offset"], "seed": settings.seed,
             "max_steps": e["max_steps"], "open_world_margin": cfg.open_world_margin}
            for e in episodes
        ]
        if manifest is None:
            manifest = scenarios
            write_json(output / "scenarios.json", manifest)
        elif scenarios != manifest:
            raise RuntimeError(f"Scenario mismatch for {name}")
        summary[name] = metrics
        print(f"{name}   {metrics['n_success']}/{metrics['n_episodes']} exact   "
              f"mean steps {metrics['mean_steps']:.2f}", flush=True)
    write_json(output / "summary.json", summary)
    with (output / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        fields = ["controller", *(k for k, v in metrics.items() if not isinstance(v, (dict, list)))]
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for name, metrics in summary.items():
            writer.writerow({"controller": name, **metrics})
    if volume_report:
        from .reporting import write_volume_report

        write_volume_report(output / "success_by_volume.png", summary, settings.split, cfg.max_steps)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--model", type=Path, help="Saved PPO zip with embedded configuration")
    source.add_argument("--paper-onnx", type=Path, help="Directory with policy.onnx and deploy_meta.json")
    parser.add_argument("--config", type=Path, help="Experiment config; with --model, override evaluation settings only")
    parser.add_argument("--primary", action="store_true", help="Attach this evaluation to the training run")
    parser.add_argument("--output", type=Path, required=True, help="New results directory")
    parser.add_argument("--dataset-root", type=str)
    parser.add_argument("--split", choices=["train", "val", "test"])
    parser.add_argument("--seed", type=int, help="Evaluation scenario seed")
    parser.add_argument("--max-steps", type=int, help="Simulator budget; for ONNX or baselines")
    parser.add_argument("--reserve", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--baselines", nargs="*", choices=BASELINES)
    starts = parser.add_mutually_exclusive_group()
    starts.add_argument("--starts-per-volume", type=int)
    starts.add_argument("--exhaustive", action="store_true")
    args = parser.parse_args()
    if args.primary and (not args.model or args.model.name != "model.zip"):
        parser.error("--primary requires --model <training directory>/model.zip")
    controller = None
    if args.model:
        from .ppo import load_controller
        cfg, controller = load_controller(args.model)
        if args.config:
            cfg = replace(cfg, evaluation=Experiment.load(args.config).evaluation)
    else:
        cfg = paper_config(args.config) if args.paper_onnx else Experiment.load(args.config or DEFAULT_CONFIG)
    if args.max_steps is not None:
        if args.model or args.max_steps < 1:
            parser.error("--max-steps needs a positive budget and cannot override a PPO checkpoint")
        cfg = replace(cfg, max_steps=args.max_steps)
    if args.dataset_root:
        cfg = replace(cfg, dataset_root=args.dataset_root)
    overrides = {k: v for k, v in vars(args).items()
                 if k in ("split", "seed", "starts_per_volume", "baselines", "reserve") and v is not None}
    if args.exhaustive:
        overrides["starts_per_volume"] = None
    cfg = replace(cfg, evaluation=replace(cfg.evaluation, **overrides))
    if not args.model:
        artifact = None
        if args.paper_onnx:
            artifact = onnx_identity(args.paper_onnx)
        evaluate(cfg, args.output, paper_onnx=args.paper_onnx)
        if artifact:
            write_json(args.output / "checkpoint.json", artifact)
        return
    model = controller.policy.model
    run_id = getattr(model, "sem_run_id", None)
    with (primary_evaluation(args.model.parent, args.output, cfg, run_id)
          if args.primary else nullcontext()):
        with args.model.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        summary = evaluate(cfg, args.output, controller)
        write_json(args.output / "checkpoint.json", {
            "path": str(args.model), "sha256": digest,
            "transitions": model.num_timesteps, "run_id": run_id, "revision": git_revision(),
            "evaluation_seconds": summary["ppo"]["evaluation_seconds"],
        })


def paper_config(path=None):
    cfg = Experiment.load(path or DEFAULT_CONFIG)
    if path is None:
        cfg = replace(cfg, max_steps=50, evaluation=replace(cfg.evaluation, seed=17, starts_per_volume=64))
    return cfg


def onnx_identity(bundle: Path):
    files = ("policy.onnx", "deploy_meta.json")
    identity = {"path": str(bundle), "revision": git_revision(), "format": "onnx"}
    for name in files:
        with (bundle / name).open("rb") as stream:
            identity[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    return identity


if __name__ == "__main__":
    main()
