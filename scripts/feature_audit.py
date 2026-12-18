"""Feature audit (issue #3): which research features tell the sign of the start offset after one +Z probe?

For every volume position whose +1 Z neighbour exists, the start frame f0 and the probe frame f1 give
three representations of each feature: abs (f0), diff (f1 vs f0: difference, or log ratio for positive
features) and both. A small gradient-boosting classifier per axis predicts sign(iz), sign(ix), sign(iy)
(nonzero targets only). Training uses the official folds' training volumes; accuracy is measured on the held-out
volumes and compared per volume with the training majority class. The decision uses the frozen rules in
docs/plan_image_metrics.md section 4 on the diff representation; abs and both are reported as context.

    python scripts/feature_audit.py --data data/sem_fastgym_v1 --out outputs/feature_audit
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "src"):
    sys.path.insert(0, str(p))

import cv2
import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier

from sem_research.closed_loop import MERGED_GROUPS, group_of
from sem_research.features import FeatureConfig, FeatureExtractor
from sem_research.features.registry import REGISTRY

AXES = ("iz", "ix", "iy")
EDGES = (0.02, 0.06, 0.12, 0.24, 0.45)      # main's band edges


# ------------------------------------------------------------------ features
def _volume_features(args):
    root, vid = args
    ext = FeatureExtractor(FeatureConfig(groups=tuple(REGISTRY), bands=EDGES))
    labels = pd.read_csv(Path(root) / vid / "dataset_labels.csv")
    rows = [ext.extract(cv2.imread(str(Path(root) / vid / f), cv2.IMREAD_GRAYSCALE)).values for f in labels.filename]
    df = pd.DataFrame(np.asarray(rows, float), columns=ext.feature_names())
    df.insert(0, "iy", labels.iy.values); df.insert(0, "ix", labels.ix.values)
    df.insert(0, "iz", labels.iz.values); df.insert(0, "volume_id", vid)
    return df


def compute_features(root, volumes, workers=1, cache=None):
    if cache and Path(cache).exists():
        df = pd.read_pickle(cache)
        if set(volumes) <= set(df.volume_id):
            return df[df.volume_id.isin(volumes)].reset_index(drop=True)
    jobs = [(str(root), v) for v in volumes]
    if workers > 1:
        with ProcessPoolExecutor(workers) as ex:
            parts = list(ex.map(_volume_features, jobs))
    else:
        parts = [_volume_features(j) for j in jobs]
    df = pd.concat(parts, ignore_index=True)
    if cache:
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        df.to_pickle(cache)
    return df


def probe_pairs(feats: pd.DataFrame, names: list[str]):
    """Rows (start frame, +1 Z probe frame) with targets; returns meta, F0, F1 arrays."""
    key = ["volume_id", "iz", "ix", "iy"]
    nxt = feats.copy(); nxt["iz"] = nxt.iz - 1               # probe at iz+1 is matched to start at iz
    m = feats.merge(nxt, on=key, suffixes=("", "_p"))
    return (m[key].reset_index(drop=True), m[names].to_numpy(float), m[[n + "_p" for n in names]].to_numpy(float))


def representations(f0, f1, positive: np.ndarray):
    eps = 1e-12
    diff = np.where(positive, np.log(np.maximum(f1, eps)) - np.log(np.maximum(f0, eps)), f1 - f0)
    return {"abs": f0, "diff": diff, "both": np.column_stack([f0, diff])}


# ------------------------------------------------------------------ evaluation
def _fit_acc(X, y, Xv, rng_seed, max_rows):
    rng = np.random.default_rng(rng_seed)
    if len(X) > max_rows:
        i = rng.choice(len(X), max_rows, replace=False); X, y = X[i], y[i]
    if len(set(y)) < 2:
        return np.full(len(Xv), y[0])
    clf = HistGradientBoostingClassifier(max_iter=40, max_depth=3, learning_rate=0.1, random_state=rng_seed)
    return clf.fit(X, y).predict(Xv)


def audit(meta, F0, F1, names, folds, *, max_rows=6000, seed=0, shuffle=False, reps=("abs", "diff", "both")):
    """Per-volume gain (accuracy - training majority class) for each (feature, representation, axis)."""
    positive = np.nanmin(np.vstack([F0, F1]), 0) > 0
    out = []
    vols = meta.volume_id.to_numpy()
    for fold in folds:
        tr, va = np.isin(vols, fold["train"]), np.isin(vols, fold["val"])
        for j, name in enumerate(names):
            R = representations(F0[:, [j]], F1[:, [j]], positive[[j]])
            for ax in AXES:
                y = np.sign(meta[ax].to_numpy())
                ytr = y[tr & (y != 0)]
                base_cls = 1 if (ytr > 0).mean() >= 0.5 else -1
                ytr_s = np.random.default_rng(seed + j).permutation(ytr) if shuffle else ytr
                vm = va & (y != 0)
                for rep in reps:
                    X = R[rep]; pred = _fit_acc(X[tr & (y != 0)], ytr_s, X[vm], seed + j, max_rows)
                    hit = pred == y[vm]; base = base_cls == y[vm]
                    d = pd.DataFrame({"volume_id": vols[vm], "hit": hit, "base": base}).groupby("volume_id").mean()
                    out.append(d.assign(feature=name, rep=rep, axis=ax, fold=fold["fold"]).reset_index())
    res = pd.concat(out, ignore_index=True)
    res["gain"] = res.hit - res.base
    return res


# ------------------------------------------------------------------ decisions (frozen rules, plan section 4)
def decide(gain_by_volume: pd.Series, n_comparisons: int, *, B=4000, seed=0):
    """Decision for one feature from per-volume mean gains (fraction; +0.03 = +3 pp)."""
    g = gain_by_volume.dropna()
    rng = np.random.default_rng(seed)
    boots = g.to_numpy()[rng.integers(0, len(g), (B, len(g)))].mean(1)
    mean, se = float(g.mean()), float(boots.std())
    z = norm.ppf(1 - 0.025 / max(n_comparisons, 1))          # Bonferroni-adjusted two-sided 95%
    lo, hi = mean - z * se, mean + z * se
    groups = {k: float(g[g.index.map(group_of) == k].mean()) for k in MERGED_GROUPS if (g.index.map(group_of) == k).any()}
    pos = sum(v > 0 for v in groups.values())
    if hi - lo > 0.10 and lo <= 0:
        label = "INCONCLUSIVE"
    elif lo >= 0.03 and pos >= 4:
        label = "KEEP"
    elif lo > 0:
        label = "OPTIONAL"
    elif sum(v >= 0.01 for v in groups.values()) >= 2 and sum(v <= -0.01 for v in groups.values()) >= 2:   # sign flips across groups
        label = "UNRELIABLE"
    else:
        label = "DROP"
    return dict(decision=label, gain_pp=100 * mean, lo_pp=100 * lo, hi_pp=100 * hi, groups_positive=pos,
                **{f"g_{k}": 100 * v for k, v in groups.items()})


def mark_redundant(table: pd.DataFrame, corr: pd.DataFrame):
    """OPTIONAL/KEEP features with |Spearman| >= 0.9 to a higher-ranked kept feature become REDUNDANT."""
    kept = []
    for i, r in table.sort_values("gain_pp", ascending=False).iterrows():
        if r.decision in ("KEEP", "OPTIONAL"):
            if any(abs(corr.loc[r.feature, k]) >= 0.9 for k in kept):
                table.loc[i, "decision"] = "REDUNDANT"
            else:
                kept.append(r.feature)
    return table


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/sem_fastgym_v1")
    ap.add_argument("--out", default="outputs/feature_audit")
    ap.add_argument("--folds", default=str(ROOT / "configs/folds_cv5.json"))
    ap.add_argument("--volumes", type=int, default=0, help="use only the first N volumes (smoke run)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-rows", type=int, default=6000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-control", action="store_true", help="skip the shuffled-label control")
    a = ap.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    folds = json.loads(Path(a.folds).read_text(encoding="utf-8"))["folds"]
    vols = sorted({v for f in folds for v in f["val"] + f["train"]})
    if a.volumes:
        vols = vols[:a.volumes]
        folds = [{"fold": f["fold"], "val": [v for v in f["val"] if v in vols], "train": [v for v in f["train"] if v in vols]} for f in folds]
        folds = [f for f in folds if f["val"] and f["train"]]
    feats = compute_features(a.data, vols, a.workers, out / "features.pkl" if not a.volumes else None)
    names = [c for c in feats.columns if c not in ("volume_id", "iz", "ix", "iy")]
    meta, F0, F1 = probe_pairs(feats, names)
    res = audit(meta, F0, F1, names, folds, max_rows=a.max_rows, seed=a.seed)
    res.to_csv(out / "per_volume_gain.csv", index=False)
    ctrl = None if a.no_control else audit(meta, F0, F1, names, folds, max_rows=a.max_rows, seed=a.seed, shuffle=True, reps=("diff",))
    rows = []
    for n in names:
        row = {"feature": n}
        for rep in ("abs", "both"):
            row[f"gain_{rep}_pp"] = 100 * res[(res.feature == n) & (res.rep == rep)].groupby("volume_id").gain.mean().mean()
        g = res[(res.feature == n) & (res.rep == "diff")].groupby("volume_id").gain.mean()
        row.update(decide(g, len(names), seed=a.seed))
        if ctrl is not None:
            row["control_pp"] = 100 * ctrl[ctrl.feature == n].groupby("volume_id").gain.mean().mean()
        rows.append(row)
    table = pd.DataFrame(rows)
    D = pd.DataFrame(F1 - F0, columns=names)
    table = mark_redundant(table, D.corr(method="spearman"))
    table = table.sort_values("gain_pp", ascending=False)
    table.to_csv(out / "audit_table.csv", index=False)
    (out / "audit_table.md").write_text("```text\n" + table.round(2).to_string(index=False) + "\n```\n", encoding="utf-8")
    print(table.round(2).to_string(index=False))
    print(f"\nwritten to {out}")
    return table


if __name__ == "__main__":
    main()
