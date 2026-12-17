from dataclasses import replace

import numpy as np
import pytest

from sem_agent.config import Experiment
from sem_agent.env import HistoryEnv
from sem_agent.tables import build_tables


@pytest.mark.parametrize("margin", [None, 2])
def test_table_env_matches_image_env(synthetic_dataset, tmp_path, monkeypatch, margin):
    cfg = Experiment.load()
    cfg = replace(cfg, dataset_root=str(synthetic_dataset), max_steps=12, open_world_margin=margin,
                  split={"train": ["vol_01"], "val": ["vol_02"]})
    monkeypatch.setattr("sem_agent.tables.ROOT", tmp_path)
    tables = build_tables(cfg, workers=1)
    images, lookup = HistoryEnv(cfg), HistoryEnv(cfg, tables)
    rng = np.random.default_rng(0)
    for seed in range(8):
        a, _ = images.reset(seed=seed)
        b, _ = lookup.reset(seed=seed)
        done = False
        while not done:
            for key in a:
                np.testing.assert_array_equal(a[key], b[key])
            action = int(rng.integers(images.action_space.n))
            a, reward, terminated, truncated, info = images.step(action)
            b, reward_b, _, _, info_b = lookup.step(action)
            assert reward == reward_b and info["outcome"] == info_b["outcome"]
            done = terminated or truncated
