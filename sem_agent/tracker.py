"""Local experiment record. No network calls, credentials or inferred training counters."""

from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
import platform
import subprocess
from statistics import mean
from time import perf_counter, sleep
from uuid import uuid4

from .config import write_json
from .tracker_schema import HEADERS, FORMULAS, OUTCOMES, validate_counts


def git_revision():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def utc():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def save(path, row):
    if set(row) - (HEADERS.keys() - FORMULAS):
        raise ValueError("Unknown or formula field in tracker")
    tmp = path.with_suffix(f".{uuid4().hex}.tmp")
    try:
        write_json(tmp, row)
        for attempt in range(8):
            try:
                tmp.replace(path)
                return
            except PermissionError as error:
                if getattr(error, "winerror", None) not in (5, 32, 33) or attempt == 7:
                    raise
                sleep(min(0.05 * 2**attempt, 1))
    finally:
        tmp.unlink(missing_ok=True)


def describe(cfg, env, model, meta):
    p = model.policy
    optimizer = p.optimizer
    obs = env.observer
    features = obs.extractor
    memory = obs.memory
    encoder = p.features_extractor
    limit = env.actions.limit
    margin = cfg.open_world_margin
    r = cfg.reward
    groups = {type(g).__name__: g for g in features.groups}
    quality = []
    content = []
    if "Upstream" in groups:
        quality.append("steer_lmin_s2 (Gaussian sigma 2 px, Sobel), polar_total "
                       "(median 7, Hann, FFT magnitude radius 6..63 bins)")
    for name in ("Gradient", "Tensor", "Contrast"):
        if name in groups:
            quality.append(", ".join(groups[name].names))
    if "Polar" in groups:
        polar = groups["Polar"]
        content.append(f"FFT power, bands {polar.edges.tolist()} cycles/px, "
                       f"{polar.sectors} axial sectors, Hann={polar.window}")
    paired = obs.paired
    differences = list(dict.fromkeys(
        channel for channels in memory.feature_channels for channel in channels
        if channel != "absolute"
    ))
    if paired:
        differences.append("log amplitude covariance with gain, no registration, Huber, "
                           f"{paired.references}, [{paired.low},{paired.high}) cycles/px, "
                           f"noise x{paired.noise_factor}, min bins {paired.min_bins}, "
                           f"max condition {paired.max_condition}")
    settings = {k: getattr(model, k) for k in ("gae_lambda", "ent_coef", "vf_coef",
                "max_grad_norm", "normalize_advantage", "target_kl")}
    settings.update(clip_range=float(model.clip_range(1)),
                    clip_range_vf=None if model.clip_range_vf is None else float(model.clip_range_vf(1)),
                    lr_schedule="constant", cache_size=cfg.training.cache_size)
    opts = {k: v for k, v in optimizer.defaults.items() if k != "params"}
    history_shape = env.observation_space["history"].shape
    return dict(
        preprocessing="Grayscale uint8, native HxW, no resize. Upstream on uint8, "
                      "custom spatial and polar on [0,1], Sobel scale 1/8, pixel units.",
        quality_features=" | ".join(quality) or "None",
        structural_features=" | ".join(content) or "None",
        differential_features=" | ".join(differences) or "None",
        normalization=f"{memory.group_channels}, log(max(q,0)+floor) for nonnegative, linear "
                      f"signed, within-episode differences, no global fit. {cfg.memory}",
        feature_dims=f"{len(features.names)} per image, {history_shape[1]} per row, "
                     f"history {history_shape}, mask/current {cfg.max_steps} each, "
                     f"budget 1, embedding {encoder.features_dim}",
        memory=f"Zero padding to {cfg.max_steps}, masked. {cfg.encoder}. {encoder}",
        history=f"Full episode through {cfg.max_steps} genuine acquisitions. Relative ZXY, "
                "features and flags, current marker and remaining budget. No hidden labels or action IDs.",
        rl_model=f"Shared encoder={p.share_features_extractor}. {encoder}\n"
                 f"Actor {p.mlp_extractor.policy_net} -> {p.action_net}\n"
                 f"Critic {p.mlp_extractor.value_net} -> {p.value_net}\n"
                 f"{type(optimizer).__name__} {opts}",
        rl_training_algorithm=type(model).__name__,
        action_space=f"{cfg.actions.get('mode', 'joint')} categorical, {p.action_net.out_features} logits, "
                     "ID mapping in schema.json",
        delta_stop=f"ZXY integer +/-{limit}, {env.actions.stop_rule}, "
                   "no action masking, sampled training / argmax evaluation",
        learning_rate=float(optimizer.param_groups[0]["lr"]), gamma=model.gamma,
        training_settings=json.dumps(settings), n_envs=model.n_envs, rollout_steps=model.n_steps,
        batch_size=model.batch_size, epochs=model.n_epochs, target_timesteps=cfg.training.total_timesteps,
        seed=model.seed, split=f"Volume split {json.dumps(cfg.split)}",
        train_env=f"SEMSimulator {meta['revision']}, budget {cfg.max_steps}, margin {margin}, "
                  "uniform train volume then recorded start, reset costs one, last-frame STOP allowed, "
                  "None clamps, integer margin terminates beyond extension",
        shaping=f"Manhattan lattice, scale={r.shaping_normalize_to}/sum(recorded half widths) "
                "or 1 if target or denominator is zero",
        step_cost=r.step_penalty, center_bonus=r.center_entry_bonus, correct_stop=r.correct_stop_reward,
        wrong_stop_cost=r.wrong_stop_penalty, wrong_stop_distance=r.wrong_stop_distance_penalty,
        left_area_cost=r.left_area_penalty, truncation_cost=r.truncation_penalty,
        invalid_action_cost=r.invalid_action_penalty, other_rewards="None",
        reward_formula="Move = scale*(d_before-d_after) - step cost - invalid cost if clamped/flagged. "
                       "STOP replaces move with correct reward or -(wrong cost + distance cost*d). "
                       "Add center bonus once on first transition ending at center including initial STOP. "
                       "Subtract left_area cost on terminal exit or truncation cost on over-budget move. "
                       "No synthetic entry cost. See sem_agent/rewards.py.",
        hardware=f"{platform.machine()} {platform.processor()}, {model.device}, "
                 f"threads={cfg.training.threads}, Python {meta['python']}, {meta['versions']}",
    )


class RunLog:
    def __init__(self, path, owner, hypothesis, cfg):
        self.path = path / "tracker.json"
        self.row = dict(run_id=str(uuid4()), status="Planned", owner=owner, experiment=hypothesis,
                        seed=cfg.training.seed, target_timesteps=cfg.training.total_timesteps,
                        artifacts=str(path))
        self.start = perf_counter()
        self.persist()

    def persist(self, **fields):
        self.row.update(fields)
        save(self.path, self.row)

    def begin(self, cfg, env, model, metadata):
        model.sem_run_id = self.row["run_id"]
        metadata["run_id"] = model.sem_run_id
        self.persist(**describe(cfg, env, model, metadata),
                     git_config=f"{metadata['revision']} source={metadata['sem_agent_sha256']} "
                                f"{self.path.parent / 'config.json'} volumes.csv SHA256="
                                f"{metadata['volumes_csv_sha256']}",
                     actual_timesteps=model.num_timesteps, actual_rollouts=0, optimizer_updates=0)

    def optimizer_step(self, optimizer, args, kwargs):
        self.row["optimizer_updates"] += 1

    def finish(self, status, model, error=None):
        if model is not None:
            self.row["actual_timesteps"] = model.num_timesteps
        if status == "Completed":
            self.row["artifacts"] = f"{self.path.parent}/ (model.zip, progress.csv, training.json, schema.json)"
        if error is not None:
            self.row["notes"] = f"Training {status.lower()} ({type(error).__name__})"
        self.persist(status=status, finished=utc(), training_seconds=perf_counter() - self.start)


def evaluation_fields(summary, records, expected):
    if (type(summary["n_episodes"]) is not int or len(records) != expected
            or len(records) != summary["n_episodes"] or not records):
        raise ValueError("Incomplete evaluation")
    counts = Counter(e["outcome"] for e in records)
    if set(counts) - OUTCOMES.keys():
        raise ValueError("Unknown terminal outcome")
    fields = {"n_episodes": len(records)}
    for outcome, metric in OUTCOMES.items():
        fields["n_" + outcome] = counts[outcome]
        if metric in summary and not math.isclose(counts[outcome] / expected, summary[metric], abs_tol=1e-6):
            raise ValueError(f"Inconsistent benchmark {metric}")
    validate_counts(fields)
    successes = [e["steps"] for e in records if e["outcome"] == "success"]
    if successes:
        fields["mean_success_acq"] = mean(successes)
    for metric, key in (("mean_steps", "mean_acquisitions"), ("macro_success", "macro_success"),
                        ("failure_distance", "failure_distance")):
        if metric == "failure_distance" and len(successes) == expected:
            continue
        if summary.get(metric) is not None:
            fields[key] = summary[metric]
    return fields


@contextmanager
def primary_evaluation(run, output, cfg, run_id):
    from filelock import FileLock
    from sem_fastgym.dataset import load_volume_manifest

    tracker = run / "tracker.json"
    with FileLock(str(tracker) + ".lock", timeout=10):
        row = json.loads(tracker.read_text(encoding="utf-8"))
        if row["status"] != "Completed" or row["run_id"] != run_id:
            raise ValueError("Primary evaluation needs a completed matching training run")
        if "n_episodes" in row:
            raise ValueError("Primary evaluation already recorded. Other evaluations stay separate.")
        try:
            volumes = load_volume_manifest(cfg.dataset_root)
            limit = cfg.evaluation.starts_per_volume
            expected = {}
            for vid in cfg.volumes(cfg.evaluation.split):
                n = int(volumes[vid]["n_images"])
                expected[vid] = min(limit, n) if limit is not None else n
            yield
            checkpoint = json.loads((output / "checkpoint.json").read_text(encoding="utf-8"))
            summary = json.loads((output / "ppo.benchmark.json").read_text(encoding="utf-8"))
            records = summary["episodes"]
            fields = evaluation_fields(summary, records, sum(expected.values()))
            if Counter(e["volume_id"] for e in records) != expected:
                raise ValueError("Incomplete volume coverage")
            manifest = output / "scenarios.json"
            scenarios = json.loads(manifest.read_text(encoding="utf-8"))
            if len(scenarios) != len(records) or any(
                (s["volume_id"], s["start"], s["max_steps"], s["open_world_margin"]) !=
                (e["volume_id"], e["start_offset"], cfg.max_steps, cfg.open_world_margin)
                for s, e in zip(scenarios, records)
            ):
                raise ValueError("Scenario manifest mismatch")
        except (Exception, KeyboardInterrupt) as error:
            save(tracker, dict(row, notes=f"Incomplete evaluation ({type(error).__name__})"))
            raise
        protocol = (f"sem_fastgym/benchmark.py {checkpoint['revision']}, {cfg.evaluation.split}, "
                    f"deterministic, seed {cfg.evaluation.seed}, {manifest}, "
                    f"SHA256 {sha256(manifest.read_bytes()).hexdigest()}")
        save(tracker, dict(row, **fields, eval_seconds=checkpoint["evaluation_seconds"], eval_protocol=protocol,
                           eval_env=f"Original SEMSimulator {checkpoint['revision']}, "
                                    f"budget {cfg.max_steps}, margin {cfg.open_world_margin}",
                           artifacts=row["artifacts"] + f" | {output}/ (summary.json, ppo.benchmark.json, ppo.json, ppo.csv)",
                           notes="Outcomes mapped directly from sem_fastgym/benchmark.py episode.outcome"))
