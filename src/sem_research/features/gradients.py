import numpy as np
from scipy.ndimage import laplace


def gradients(frame):
    a, _, c = frame.tensor
    return {
        "T01": ([a + c], [True]),
        "T02": ([laplace(frame.intensity, mode="reflect").var()], [True]),
        "T03": ([np.hypot(*frame.gradients).mean()], [True]),
    }
