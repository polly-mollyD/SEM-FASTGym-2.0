"""Action encodings shared by the simulator adapter and deployed policy."""

from dataclasses import InitVar, asdict, dataclass
from itertools import product
from numbers import Integral

from gymnasium import spaces
import numpy as np


@dataclass(frozen=True)
class Action:
    dz: int
    dx: int
    dy: int
    stop: bool = False
    allow_repeat: InitVar[bool] = False

    def __post_init__(self, allow_repeat):
        if type(self.stop) is not bool or any(
            isinstance(v, bool) or not isinstance(v, Integral) for v in self.delta
        ):
            raise ValueError("Expected three integer lattice steps and a Boolean stop")
        if not self.stop and not allow_repeat and not any(self.delta):
            raise ValueError("A zero move is not STOP")

    @property
    def delta(self) -> tuple[int, int, int]:
        return self.dz, self.dx, self.dy


STOP = Action(0, 0, 0, True)


class ActionTable:
    """ID 0 is STOP. Joint moves are lexicographic, axis moves follow full13 order."""

    def __init__(self, mode: str = "joint", limit: int = 2):
        if type(limit) is not int or limit < 1:
            raise ValueError("actions.limit must be a positive integer")
        steps = range(-limit, limit + 1)
        if mode == "joint":
            moves = (d for d in product(steps, repeat=3) if any(d))
        elif mode == "axis":
            moves = (tuple(d if i == axis else 0 for i in range(3))
                     for axis in range(3) for d in steps if d)
        else:
            raise ValueError(f"Unknown action mode {mode!r}")
        self.table = (STOP, *(Action(*move) for move in moves))
        self.space = spaces.Discrete(len(self.table))
        self.limit = limit
        self.stop_rule = "0=STOP (no image), zero move excluded"

    def schema(self):
        return [asdict(a) for a in self.table]

    def decode(self, index: int) -> Action:
        if (isinstance(index, bool) or not isinstance(index, Integral)
                or not 0 <= index < len(self.table)):
            raise ValueError(f"Invalid categorical action {index!r}")
        return self.table[index]

    def encode(self, action: Action) -> int:
        return 0 if action.stop else self.table.index(action)


class FactorizedActions:
    """Three simultaneous lattice deltas and a separate binary STOP decision."""

    stop_rule = "head 4: 1=STOP (ignore deltas, no image), 0=acquire even for zero move"

    def __init__(self, limit=2):
        if type(limit) is not int or limit < 1:
            raise ValueError("actions.limit must be a positive integer")
        self.limit = limit
        self.space = spaces.MultiDiscrete([2 * limit + 1] * 3 + [2])

    def schema(self):
        return {"heads": ["dz", "dx", "dy", "stop"],
                "delta_values": list(range(-self.limit, self.limit + 1)),
                "stop_values": ["acquire", "stop"]}

    def decode(self, indices) -> Action:
        indices = np.asarray(indices)
        if indices.dtype.kind not in "iu" or not self.space.contains(indices):
            raise ValueError(f"Invalid factorized action {indices!r}")
        if indices[3]:
            return STOP
        dz, dx, dy = (int(i) - self.limit for i in indices[:3])
        return Action(dz, dx, dy, allow_repeat=True)


def build_actions(mode="joint", limit=2):
    if mode == "factorized":
        return FactorizedActions(limit)
    return ActionTable(mode, limit)
