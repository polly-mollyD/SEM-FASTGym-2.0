import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

spec = importlib.util.spec_from_file_location("feature_audit", Path(__file__).parents[1] / "scripts" / "feature_audit.py")
fa = importlib.util.module_from_spec(spec); spec.loader.exec_module(fa)


def _gain(mean, sd=0.01, n=40, seed=0, per_group=None):
    rng = np.random.default_rng(seed)
    return pd.Series(mean + sd * rng.standard_normal(n), index=[f"vol_{i:02d}" for i in range(1, n + 1)])


def test_decide_rules():
    assert fa.decide(_gain(0.10), 66)["decision"] == "KEEP"
    assert fa.decide(_gain(0.015), 66)["decision"] == "OPTIONAL"
    assert fa.decide(_gain(0.0, sd=0.005), 66)["decision"] == "DROP"
    assert fa.decide(_gain(0.0, sd=0.5), 66)["decision"] == "INCONCLUSIVE"
    g = _gain(0.0, sd=0.001); g[[f"vol_{i:02d}" for i in list(range(1, 14)) + list(range(25, 32))]] += 0.03; g[[f"vol_{i:02d}" for i in list(range(14, 25)) + list(range(32, 41))]] -= 0.03
    assert fa.decide(g, 66)["decision"] == "UNRELIABLE"


def test_probe_pairs_and_representations():
    feats = pd.DataFrame({"volume_id": "vol_01", "iz": [-1, 0, 1], "ix": 0, "iy": 0, "a": [1.0, 2.0, 4.0]})
    meta, F0, F1 = fa.probe_pairs(feats, ["a"])
    assert meta.iz.tolist() == [-1, 0] and F1.ravel().tolist() == [2.0, 4.0]
    r = fa.representations(F0, F1, np.array([True]))
    assert np.allclose(r["diff"].ravel(), np.log(2))


def test_smoke_run_on_synthetic_dataset(synthetic_dataset, tmp_path):
    folds = tmp_path / "folds.json"
    import json
    json.dump({"folds": [{"fold": 0, "val": ["vol_01"], "train": ["vol_02", "vol_03"]}]}, folds.open("w"))
    t = fa.main(["--data", str(synthetic_dataset), "--out", str(tmp_path / "o"), "--folds", str(folds),
                 "--workers", "1", "--max-rows", "300"])
    assert len(t) == 66 and set(t.decision) <= {"KEEP", "OPTIONAL", "REDUNDANT", "DROP", "UNRELIABLE", "INCONCLUSIVE"}
    assert (tmp_path / "o" / "audit_table.csv").is_file()
