"""One categorical action is either STOP or one simultaneous (Z, X, Y) move."""

from dataclasses import dataclass
from itertools import product
from numbers import Integral


@dataclass(frozen=True)
class Action:
    dz: int
    dx: int
    dy: int
    stop: bool = False

    def __post_init__(self):
        if type(self.stop) is not bool or any(
            isinstance(v, bool) or not isinstance(v, Integral) for v in self.delta
        ):
            raise ValueError("Expected three integer lattice steps and a Boolean stop")
        if not self.stop and not any(self.delta):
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

    def decode(self, index: int) -> Action:
        if (isinstance(index, bool) or not isinstance(index, Integral)
                or not 0 <= index < len(self.table)):
            raise ValueError(f"Invalid categorical action {index!r}")
        return self.table[index]

    def encode(self, action: Action) -> int:
        return 0 if action.stop else self.table.index(action)
