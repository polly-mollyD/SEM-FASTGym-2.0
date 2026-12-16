"""Closed-loop reference controllers and paired statistics for the image-metrics plan.

Controllers run on ``sem_fastgym.SEMSimulator`` through ``evaluate_controller`` (open-world margin, every
acquisition costs one step). ``u01_coarse_to_fine`` is the current bar to beat (docs/plan_image_metrics.md).
"""
from __future__ import annotations

from functools import partial

import cv2
import numpy as np
import pandas as pd

from sem_fastgym.benchmark import evaluate_controller

MERGED_GROUPS = {"1-13": range(1, 14), "14-17": range(14, 18), "18-24": range(18, 25),
                 "25-31": range(25, 32), "32-40": range(32, 41)}
_TRACES: dict = {}


def u01(img) -> float:
    """steer_lmin_s2: smallest eigenvalue of the structure tensor of the sigma-2 smoothed image."""
    s = cv2.GaussianBlur(np.asarray(img, np.float32), (0, 0), 2.0)
    sx = cv2.Sobel(s, cv2.CV_32F, 1, 0, ksize=3).astype(np.float64)
    sy = cv2.Sobel(s, cv2.CV_32F, 0, 1, ksize=3).astype(np.float64)
    a, b, c = (sx * sx).mean(), (sx * sy).mean(), (sy * sy).mean()
    return float(np.linalg.eigvalsh(np.array([[a, b], [b, c]]))[0])


def variance(img) -> float:
    return float(np.asarray(img, np.float64).var())


def _commit(sim, trace, pos):
    trace.append((sim.steps, tuple(o + p for o, p in zip(sim._start_offset, pos))))


def ascent(sim, metric=u01, steps=(1,)) -> None:
    """Greedy steepest ascent over the 6 axis neighbours, one pass per step size (coarse to fine)."""
    trace = [(sim.steps, tuple(sim._start_offset))]
    try:
        pos, cur = (0, 0, 0), metric(sim.image)
        for step in steps:
            while True:
                best, best_v = pos, cur
                for axis in range(3):
                    for sign in (-1, 1):
                        nb = list(pos)
                        nb[axis] += sign * step
                        v = metric(sim.acquire(*nb))
                        if v > best_v:
                            best, best_v = tuple(nb), v
                _commit(sim, trace, best)
                if best == pos:
                    break
                pos, cur = best, best_v
        if pos != tuple(sim.rel_pos):
            sim.acquire(*pos)
        sim.stop()
    finally:   # also runs when the budget ends the episode (EpisodeDone propagates to evaluate_controller)
        _TRACES[(sim.volume_id, tuple(sim._start_offset))] = trace


CONTROLLERS = {
    "variance_ascent": dict(metric=variance, steps=(1,)),     # same search as baselines.methods.hill_climb
    "u01_ascent": dict(metric=u01, steps=(1,)),
    "u01_coarse_to_fine": dict(metric=u01, steps=(2, 1)),     # the bar to beat
}


def distance_at(trace, budget: int) -> int:
    """L1 distance to the optimum of the last committed position within ``budget`` acquisitions."""
    ok = [p for s, p in trace if s <= budget]
    return int(sum(abs(v) for v in (ok[-1] if ok else trace[0][1])))


def run(name: str, data_root, volumes, *, seed=0, starts=32, budget=50, margin=2, budgets=(20, 50)) -> pd.DataFrame:
    """Run one named controller on explicit volume ids; one row per episode, plus distance at each budget."""
    ctl = partial(ascent, **CONTROLLERS[name])
    rows = []
    for vid in volumes:
        res = evaluate_controller(ctl, data_root, volumes=[vid], seed=seed, max_starts_per_volume=starts,
                                  max_steps=budget, open_world_margin=margin)
        for e in res["episodes"]:
            tr = _TRACES.pop((e["volume_id"], tuple(e["start_offset"])))
            rows.append({**e, "controller": name, "seed": seed, **{f"d{b}": distance_at(tr, b) for b in budgets}})
    return pd.DataFrame(rows)


def group_of(volume_id: str) -> str:
    n = int(volume_id.split("_")[1])
    return next(g for g, r in MERGED_GROUPS.items() if n in r)


def paired_bootstrap(a: pd.DataFrame, b: pd.DataFrame, col: str, *, groups=None, B=2000, seed=0):
    """Mean of (a - b) over volumes with a volume-bootstrap 95% interval.

    ``a`` and ``b`` must hold the same (volume_id, start_offset, seed) episodes. Per-volume means are
    paired first, then volumes are resampled. ``groups`` restricts to merged-group names.
    """
    key = ["volume_id", "start_offset", "seed"]
    m = a.merge(b, on=key, suffixes=("_a", "_b"))
    if len(m) != len(a) or len(m) != len(b):
        raise ValueError("episodes of a and b do not match")
    m["diff"] = m[f"{col}_a"].astype(float) - m[f"{col}_b"].astype(float)
    if groups is not None:
        m = m[m.volume_id.map(group_of).isin(groups)]
    per = m.groupby("volume_id")["diff"].mean().to_numpy()
    rng = np.random.default_rng(seed)
    boots = per[rng.integers(0, len(per), (B, len(per)))].mean(1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(per.mean()), float(lo), float(hi)
