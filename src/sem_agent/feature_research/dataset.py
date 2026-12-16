"""Offline data sources. Only images leave the data layer for extraction."""
import csv
from itertools import product
import json
from pathlib import Path

import numpy as np


class SyntheticGrid:
    """Periodic Gaussian toy optics. A sign reversal leaves the initial image unchanged."""

    def __init__(self, seed, shape=(128, 144)):
        texture = np.random.default_rng(seed).standard_normal(shape)
        self.spectrum = np.fft.fft2(texture)
        self.u, self.v = np.meshgrid(np.fft.fftfreq(shape[1]), np.fft.fftfreq(shape[0]))

    def offsets(self):
        return list(product(range(-3, 4), repeat=3))

    def inside(self, point):
        return max(map(abs, point)) <= 3

    def image(self, point):
        if not self.inside(point):
            raise ValueError("Outside synthetic lattice")
        z, x, y = np.asarray(point) * 0.46
        u, v = self.u, self.v
        q = ((z + x) * u + y * v)**2 + (y * u + (z - x) * v)**2
        q += 0.35**2 * (u**2 + v**2)
        frame = np.fft.ifft2(self.spectrum * np.exp(-2 * np.pi**2 * q)).real
        return np.clip(np.rint(128 + 37 * frame), 0, 255).astype(np.uint8)


def folds_from(path):
    folds = json.loads(Path(path).read_text(encoding="utf-8"))["folds"]
    expected = {f"vol_{n:02}" for n in range(1, 41)}
    if len(folds) != 5 or {f["fold"] for f in folds} != set(range(5)):
        raise ValueError("Need five official folds")
    held = []
    for fold in folds:
        train, val = fold["train"], fold["val"]
        if len(train) != 32 or len(val) != 8 or set(train) | set(val) != expected:
            raise ValueError("Invalid train/validation partition")
        held.extend(val)
    if sorted(held) != sorted(expected):
        raise ValueError("Each volume must be held out once")
    return folds


def manifest(root):
    with (Path(root) / "volumes.csv").open(encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    return {r["volume_id"]: r for r in rows}


def split(config, root, folds_path):
    """Fixed small development partition, excluding the entire outer fold."""
    nt, nv = config["n_train_volumes"], config["n_validation_volumes"]
    if root is None:
        ids = [f"synthetic_{i}" for i in range(nt + nv)]
        return {"train": ids[:nt], "validation": ids[nt:], "unit": "synthetic_texture"}
    folds = folds_from(folds_path)
    pool = next(f["train"] for f in folds if f["fold"] == config["fold"])
    rows = manifest(root)
    field = next((k for k in ("specimen_id", "sample_id", "specimen")
                  if all(rows[v].get(k) for v in pool)), None)
    if field:
        # Use the first view of each different labelled specimen.
        views = {}
        for vid in pool:
            views.setdefault(rows[vid][field], vid)
        pool = list(views.values())
    if len(pool) < nt + nv:
        raise ValueError("Insufficient independent groups")
    return {"train": pool[:nt], "validation": pool[nt:nt + nv], "unit": field or "volume"}


def grid_for(root, vid, seed):
    if root is None:
        return SyntheticGrid(seed + int(vid.split("_")[-1]))
    from sem_fastgym.oob_synth import GridImages
    return GridImages(root, vid)


def sample(offsets, n, rng):
    if n < 1:
        raise ValueError("Need at least one start")
    if n >= len(offsets):
        return offsets
    return [offsets[i] for i in sorted(rng.choice(len(offsets), n, replace=False))]
