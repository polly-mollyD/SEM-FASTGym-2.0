"""Declare each block once. Configuration order determines exported order."""
from dataclasses import dataclass
from typing import Callable

from .baseline import upstream
from .base import Scalar
from .fourier import fourier
from .gradients import gradients
from .tensor import tensor


@dataclass(frozen=True)
class Group:
    compute: Callable
    scalars: tuple[Scalar, ...]
    min_side: int


REGISTRY: dict[str, Group] = {}


def register(group, compute, names, unit, *, signed=False, min_side=8):
    names = tuple(names)
    existing = {s.name for g in REGISTRY.values() for s in g.scalars}
    if (group in REGISTRY or not names or len(set(names)) != len(names)
            or existing.intersection(names)):
        raise ValueError(f"Duplicate ID or invalid scalar names in {group}")
    transform = "difference" if signed else "log_ratio"
    specs = tuple(Scalar(group, name, unit, compute.__name__, transform) for name in names)
    REGISTRY[group] = Group(compute, specs, min_side)


register("U01", upstream, ["steer_lmin_s2"], "upstream Sobel^2", min_side=126)
register("U02", upstream, ["polar_total"], "upstream magnitude", min_side=126)
register("T01", gradients, ["gradient_energy"], "intensity^2/px^2")
register("T02", gradients, ["laplacian_variance"], "intensity^2/px^4")
register("T03", gradients, ["total_variation"], "intensity/px")
register("T04", tensor, ["lambda_min", "lambda_max"], "intensity^2/px^2")
register("T05", tensor, ["coherence"], "1")
register("T06", tensor, ["qx", "qy"], "1", signed=True)
register("T07", tensor, [f"energy_a{i}" for i in range(8)], "intensity^2/px^2")
register("F01", fourier, [f"power_b{i}" for i in range(4)], "intensity^2")
register("F02", fourier, [f"share_a{i}" for i in range(8)], "1")
register("F03", fourier, [f"power_b{i}_a{j}" for i in range(4) for j in range(8)], "intensity^2")
register("F04", fourier, ["centroid"], "cycles/px")
register("F05", fourier, ["high_mid_ratio"], "1")
register("F06", fourier, ["cos2", "sin2"], "1", signed=True)
