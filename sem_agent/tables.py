"""Precomputed features for every reachable setpoint, so training never touches pixels.

Frames are deterministic per (volume, offset), so a lookup equals extracting from the simulator.
"""

import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np

from sem_fastgym import SEMSimulator

from .features import FeatureExtractor, FeatureRecord

ROOT = Path("outputs/sem_tables")


def table_dir(cfg) -> Path:
    # ponytail: keyed on feature settings only; delete outputs/sem_tables after editing feature code
    key = json.dumps([str(cfg.dataset_root), cfg.features, cfg.open_world_margin], sort_keys=True)
    return ROOT / hashlib.sha256(key.encode()).hexdigest()[:12]


def _build(job):
    dataset_root, features, margin, vid, path = job
    sim = SEMSimulator(dataset_root, volume_ids=[vid], open_world_margin=margin)
    sim.reset(volume_id=vid, start=(0, 0, 0))
    extractor = FeatureExtractor(features)
    limit = [h + (margin or 0) for h in sim._grid_images.half]
    shape = [2 * n + 1 for n in limit]
    values = np.zeros((*shape, len(extractor.names)))
    valid = np.zeros(values.shape, bool)
    for offset in product(*(range(-n, n + 1) for n in limit)):
        record = extractor.extract(sim._render_at(offset))
        index = tuple(o + n for o, n in zip(offset, limit))
        values[index], valid[index] = record.values, record.valid
    temporary = path.with_suffix(".tmp.npz")
    np.savez(temporary, values=values, valid=valid, limit=limit)
    temporary.replace(path)
    return vid


def build_tables(cfg, workers=4) -> Path:
    directory = table_dir(cfg)
    directory.mkdir(parents=True, exist_ok=True)
    volumes = [v for name in cfg.split for v in cfg.volumes(name)]
    jobs = [(cfg.dataset_root, cfg.features, cfg.open_world_margin, v, directory / f"{v}.npz")
            for v in volumes if not (directory / f"{v}.npz").is_file()]
    if jobs:
        print(f"Building feature tables for {len(jobs)} volumes in {directory}", flush=True)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for vid in pool.map(_build, jobs):
                print(f"  {vid} done", flush=True)
    return directory


def load_tables(directory: Path, volumes) -> dict:
    tables = {}
    for vid in volumes:
        with np.load(directory / f"{vid}.npz") as data:
            tables[vid] = (data["values"], data["valid"], tuple(data["limit"]))
    return tables


class TableSimulator(SEMSimulator):
    """Same rules as SEMSimulator, but a 'frame' is just its lattice offset."""

    def _get_grid_images(self, vid):
        images = super()._get_grid_images(vid)
        images.image = lambda offset: np.array(offset, dtype=np.int64)
        return images

    def _render_at(self, offset):
        return np.array(offset, dtype=np.int64)


class TableExtractor:
    def __init__(self, extractor, sim, tables):
        self.names, self.signed = extractor.names, extractor.signed
        self.sim, self.tables = sim, tables

    def extract(self, offset) -> FeatureRecord:
        values, valid, limit = self.tables[self.sim.volume_id]
        index = tuple(int(o) + int(n) for o, n in zip(offset, limit))
        return FeatureRecord(tuple(values[index].tolist()), tuple(valid[index].tolist()))
