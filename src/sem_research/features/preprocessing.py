from functools import cached_property

import numpy as np
from scipy import ndimage

from .base import FeatureConfig


def validate(image, min_side):
    if not isinstance(image, np.ndarray) or image.ndim != 2 or min(image.shape) < min_side:
        raise ValueError(f"Expected grayscale array with each side >= {min_side}")
    if image.dtype.kind not in "iuf" or not np.isfinite(image).all():
        raise ValueError("Expected finite real pixels")
    limit = 65535 if image.dtype == np.uint16 else 255
    if image.min() < 0 or image.max() > limit:
        raise ValueError(f"Expected pixels in [0,{limit}]")


class Frame:
    """Lazy buffers scoped to a single extraction."""

    def __init__(self, image: np.ndarray, config: FeatureConfig):
        self.raw = image
        self.config = config
        self.frequency_counts = ()

    @cached_property
    def intensity(self):
        x = self.raw.astype(np.float64) / (65535 if self.raw.dtype == np.uint16 else 255)
        if self.config.scaling == "robust":
            lo, hi = np.percentile(x, [1, 99])
            if hi > lo:
                x = np.clip((x - lo) / (hi - lo), 0, 1)
        return x

    @cached_property
    def gradients(self):
        return tuple(ndimage.sobel(self.intensity, axis=i, mode="reflect") / 8
                     for i in (1, 0))

    @cached_property
    def tensor(self):
        gx, gy = self.gradients
        return (np.mean(gx * gx), np.mean(gx * gy), np.mean(gy * gy))
