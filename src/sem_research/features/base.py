"""Versioned contracts for observed measurements only."""
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import NDArray
import yaml

REVISION = "95d5048c8623050ba747a8a16940952c23c87350"
Delta = tuple[int, int, int]


@dataclass(frozen=True)
class FeatureConfig:
    groups: tuple[str, ...] = ("T01", "T02", "T03", "T04", "T05", "T06", "T07",
                              "F01", "F02", "F03", "F04", "F05", "F06")
    scaling: Literal["fixed", "robust"] = "fixed"
    bands: tuple[float, ...] = (0.02, 0.06, 0.12, 0.24, 0.45)
    noise_multiplier: float = 0.0
    epsilon: float = 1e-12
    polar_convention: Literal["centered", "legacy"] = "centered"

    def __post_init__(self):
        object.__setattr__(self, "groups", tuple(self.groups))
        object.__setattr__(self, "bands", tuple(self.bands))
        if self.polar_convention not in ("centered", "legacy"):
            raise ValueError("Unknown Fourier sector convention")
        if not self.groups or len(set(self.groups)) != len(self.groups):
            raise ValueError("Provide unique, nonempty groups")
        if self.scaling not in ("fixed", "robust"):
            raise ValueError("Invalid scaling")
        if (len(self.bands) != 5 or not np.isfinite(self.bands).all()
                or not 0 < self.bands[0] < self.bands[-1] <= 0.5
                or min(np.diff(self.bands)) <= 0):
            raise ValueError("Need five increasing band edges in (0, 0.5]")
        if (not np.isfinite([self.noise_multiplier, self.epsilon]).all()
                or self.noise_multiplier < 0 or self.epsilon <= 0):
            raise ValueError("Invalid noise or log floor")

    @classmethod
    def load(cls, path):
        return cls(**yaml.safe_load(Path(path).read_text(encoding="utf-8")))


@dataclass(frozen=True)
class Scalar:
    group: str
    name: str
    unit: str
    dependency: str
    transform: Literal["log_ratio", "difference"] = "log_ratio"
    scope: str = "single"
    version: int = 1


@dataclass(frozen=True)
class Schema:
    config: FeatureConfig
    scalars: tuple[Scalar, ...]
    min_side: int
    version: int = 1

    def serialize(self):
        data=asdict(self)
        if self.version==1 and self.config.polar_convention=="legacy":
            del data["config"]["polar_convention"]
        return json.dumps(data, sort_keys=True, indent=2, allow_nan=False)

    @property
    def digest(self):
        return sha256(self.serialize().encode()).hexdigest()


@dataclass(frozen=True)
class FeatureRecord:
    schema_hash: str
    values: NDArray[np.float32]
    valid: NDArray[np.bool_]
    frequency_counts: tuple[int, ...] = ()

    def __post_init__(self):
        values = np.asarray(self.values, dtype=np.float32)
        valid = np.asarray(self.valid, dtype=np.bool_)
        if values.ndim != 1 or valid.shape != values.shape or not np.isfinite(values).all():
            raise ValueError("Expected finite 1-D measurements with matching mask")
        # A bytes backing prevents mutations even through setflags(write=True).
        object.__setattr__(self, "values", np.frombuffer(values.tobytes(), np.float32))
        object.__setattr__(self, "valid", np.frombuffer(valid.tobytes(), np.bool_))
        object.__setattr__(self, "frequency_counts", tuple(map(int, self.frequency_counts)))


@dataclass(frozen=True)
class DifferentialRecord:
    schema_hash: str
    values: NDArray[np.float32]
    valid: NDArray[np.bool_]
    applied_delta: Delta
    reference_present: bool
