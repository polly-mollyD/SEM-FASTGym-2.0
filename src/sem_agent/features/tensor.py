import numpy as np


def tensor(frame):
    a, b, c = frame.tensor
    energy = a + c
    denom = energy + frame.config.epsilon
    gap = np.hypot(a - c, 2 * b)
    ok = energy > frame.config.epsilon
    angles = np.arange(8) * (np.pi / 8)
    x, y = np.cos(angles), np.sin(angles)
    directional = a * x**2 + 2 * b * x * y + c * y**2
    return {
        "T04": ([max(0, (energy - gap) / 2), (energy + gap) / 2], [True, True]),
        "T05": ([gap / denom], [ok]),
        "T06": ([(a - c) / denom, 2 * b / denom], [ok, ok]),
        "T07": (np.maximum(directional, 0), [True] * 8),
    }
