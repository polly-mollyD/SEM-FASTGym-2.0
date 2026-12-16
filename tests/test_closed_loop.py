import numpy as np
import pandas as pd
import pytest

from sem_research import closed_loop as cl
from sem_research.features import FeatureConfig, FeatureExtractor


def _frame(seed=0, shape=(160, 176)):
    rng = np.random.default_rng(seed)
    return np.clip(rng.normal(128, 30, shape), 0, 255).astype(np.uint8)


def test_u01_matches_research_feature():
    img = _frame()
    ext = FeatureExtractor(FeatureConfig(groups=("U01",)))
    assert cl.u01(img) == pytest.approx(float(ext.extract(img).values[ext.feature_names().index("steer_lmin_s2")]), rel=1e-5)


def test_distance_at_budget():
    tr = [(0, (2, 0, 0)), (4, (1, 0, 0)), (9, (1, -1, 0)), (30, (0, 0, 0))]
    assert [cl.distance_at(tr, b) for b in (0, 5, 20, 50)] == [2, 1, 2, 0]


def test_paired_bootstrap_detects_shift():
    rows = [dict(volume_id=f"vol_{v:02d}", start_offset=str(i), seed=0, x=v % 3 + 1.0)
            for v in range(1, 41) for i in range(4)]
    b = pd.DataFrame(rows)
    a = b.assign(x=b.x - 1.0)
    mean, lo, hi = cl.paired_bootstrap(a, b, "x", B=200)
    assert mean == pytest.approx(-1.0) and hi < 0
    with pytest.raises(ValueError):
        cl.paired_bootstrap(a.iloc[:-1], b, "x")


def test_run_on_synthetic_volume(synthetic_dataset):
    df = cl.run("u01_coarse_to_fine", synthetic_dataset, ["vol_01"], starts=6, budget=40, margin=None)
    assert len(df) == 6 and {"d20", "d50", "success"} <= set(df.columns)
    assert (df.d50 <= df.d20 + 40).all() and (df.d50 >= 0).all()
    base = cl.run("u01_ascent", synthetic_dataset, ["vol_01"], starts=6, budget=40, margin=None)
    assert len(cl.paired_bootstrap(df, base, "d50", B=50)) == 3
