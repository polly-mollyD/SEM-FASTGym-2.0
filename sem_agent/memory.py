"""Append-only measurements and causal, fixed-shape policy snapshots."""

from dataclasses import dataclass

import numpy as np
from gymnasium import spaces

from .features import FeatureRecord


@dataclass(frozen=True)
class Measurement:
    index: int
    position: tuple[int, int, int]
    features: FeatureRecord
    paired: FeatureRecord | None = None


class EpisodeMemory:
    """Raw records never change. The policy only sees observed rows and remaining budget."""

    def __init__(self, names, signed, max_steps: int, *, paired_names=(),
                 channels=("absolute", "first", "previous"), epsilon=1e-8, floors=None,
                 validity_flags=True):
        self.names = tuple(names)
        self.max_steps = max_steps
        self.channels = tuple(channels)
        self.paired_names = tuple(paired_names)
        if type(validity_flags) is not bool:
            raise ValueError("validity_flags must be a Boolean")
        self.validity_flags = validity_flags
        if (not channels or not set(channels) <= {"absolute", "first", "previous"}
                or len(set(channels)) != len(channels)):
            raise ValueError(f"Unknown, empty or duplicate memory channels {channels!r}")
        floors = floors or {}
        if set(floors) - set(names):
            raise ValueError(f"Unknown feature floors {set(floors) - set(names)}")
        self._floor = np.array([floors.get(n, epsilon) for n in names], dtype=float)
        if not np.all(np.isfinite(self._floor) & (self._floor > 0)):
            raise ValueError("Log floors must be finite and positive")
        self._positive = np.array([n not in signed for n in names])
        kinds = ("value", "valid") if self.validity_flags else ("value",)
        self.columns = ("z", "x", "y") + tuple(
            f"{channel}.{kind}.{name}" for channel in self.channels
            for kind in kinds for name in self.names
        )
        self._single_width = len(self.columns)
        self.columns += tuple(f"paired.{kind}.{name}" for kind in kinds
                              for name in self.paired_names)
        self.space = spaces.Dict({
            "history": spaces.Box(-np.inf, np.inf, (max_steps, len(self.columns)), np.float32),
            "mask": spaces.Box(0, 1, (max_steps,), np.float32),
            "current": spaces.Box(0, 1, (max_steps,), np.float32),
            "budget": spaces.Box(0, 1, (1,), np.float32),
        })
        self._records: list[Measurement] = []

    @property
    def records(self) -> tuple[Measurement, ...]:
        return tuple(self._records)

    def reset(self):
        self._records.clear()

    def append(self, position: tuple[int, int, int], record: FeatureRecord,
               paired: FeatureRecord | None = None):
        if len(self._records) >= self.max_steps:
            raise RuntimeError("Acquisition budget exhausted")
        if len(record.values) != len(self.names) or len(record.valid) != len(self.names):
            raise ValueError("Measurement does not match the feature schema")
        if not np.isfinite(record.values).all():
            raise ValueError("Non-finite measurement")
        if self.paired_names and (paired is None or len(paired.values) != len(self.paired_names)
                                  or len(paired.valid) != len(self.paired_names)
                                  or not np.isfinite(paired.values).all()):
            raise ValueError("Missing or invalid paired features")
        self._records.append(Measurement(len(self._records), tuple(position), record, paired))

    def policy_view(self) -> dict[str, np.ndarray]:
        n = len(self._records)
        if n == 0:
            raise RuntimeError("Acquire the initial frame before requesting an observation")
        history = np.zeros(self.space["history"].shape, np.float32)
        history[:n, :3] = [r.position for r in self._records]
        valid = np.array([r.features.valid for r in self._records], dtype=bool)
        values = np.array([r.features.values for r in self._records], dtype=np.float64)
        # Numerical noise can make the weakest tensor eigenvalue slightly negative.
        pos = self._positive
        values[:, pos] = np.log(np.maximum(values[:, pos], 0) + self._floor[pos])
        columns = []
        for channel in self.channels:
            if channel == "absolute":
                data, flags = values, valid
            elif channel == "first":
                data, flags = values - values[0], valid & valid[0]
            else:
                data = np.diff(values, axis=0, prepend=values[:1])
                flags = np.zeros_like(valid)
                flags[1:] = valid[1:] & valid[:-1]
            columns.append(np.where(flags, data, 0))
            if self.validity_flags:
                columns.append(flags)
        history[:n, 3:self._single_width] = np.concatenate(columns, axis=1)
        if self.paired_names:
            # Already relative to a reference. Never take a second log or difference.
            paired_values = np.array([r.paired.values for r in self._records], np.float32)
            paired_valid = np.array([r.paired.valid for r in self._records], np.float32)
            if self.validity_flags:
                paired_values = np.concatenate((paired_values, paired_valid), axis=1)
            else:
                paired_values = np.where(paired_valid, paired_values, 0)
            history[:n, self._single_width:] = paired_values
        if not np.isfinite(history[:n]).all():
            raise ValueError("Non-finite float32 observation")
        mask = np.zeros(self.max_steps, np.float32)
        mask[:n] = 1
        current = np.zeros_like(mask)
        current[n - 1] = 1
        budget = np.array([(self.max_steps - n) / self.max_steps], np.float32)
        return {"history": history, "mask": mask, "current": current, "budget": budget}
