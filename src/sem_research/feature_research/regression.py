"""Offline predictors anchored at the first acquisition, in lattice units."""
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def design(first, differential=None):
    measurement = first if differential is None else differential
    if differential is not None and not differential.reference_present:
        raise ValueError("A paired model requires a real comparison")
    return np.concatenate([measurement.values.astype(float), measurement.valid.astype(float)])


def estimator(alpha):
    return make_pipeline(StandardScaler(), Ridge(alpha=alpha, solver="cholesky"))


def command(prediction, relative, anchor="initial"):
    """Translate a continuous correction into a remaining move. Round ties to even."""
    if anchor not in ("initial", "current"):
        raise ValueError("Unknown anchor")
    rounded = np.rint(prediction).astype(int)
    return rounded - np.asarray(relative) if anchor == "initial" else rounded


def metrics(y, prediction):
    error = np.abs(prediction - y)
    hit = np.rint(prediction) == y
    axes = {}
    for i, name in enumerate("ZXY"):
        nz = y[:, i] != 0
        correct = np.sign(y[:, i]) == np.sign(prediction[:, i])
        axes[name] = {
            "mae": float(error[:, i].mean()),
            "n_nonzero": int(nz.sum()),
            "direction_accuracy": float(correct[nz].mean()) if nz.any() else None,
            "n_zero": int((~nz).sum()),
            "zero_rounded_accuracy": float(hit[~nz, i].mean()) if (~nz).any() else None,
        }
    return {"n": len(y), "axes": axes, "mean_l1": float(error.sum(axis=1).mean()),
            "exact_n": int(hit.all(axis=1).sum()), "exact": float(hit.all(axis=1).mean())}
