"""Named, stateless image descriptors. Image x points right, y points down."""

from collections import OrderedDict
from dataclasses import dataclass
from functools import cached_property, lru_cache
from hashlib import sha256

import cv2
import numpy as np
from sem_research.features import (
    FeatureConfig as RegistryFeatureConfig,
    FeatureExtractor as RegistryFeatureExtractor,
)

from sem_fastgym.features import (
    DEFAULT_POLAR_CONFIG,
    MIN_IMAGE_SIDE,
    fft_polar_features,
    steer_lmin,
)


@dataclass(frozen=True)
class FeatureRecord:
    values: tuple[float, ...]
    valid: tuple[bool, ...]


class Frame:
    """Lazy intermediates shared by the enabled groups for this acquisition."""

    def __init__(self, image: np.ndarray):
        if image.ndim != 2 or min(image.shape) < MIN_IMAGE_SIDE:
            raise ValueError(f"Expected grayscale H x W, both sides >= {MIN_IMAGE_SIDE}")
        if image.dtype == np.uint16:
            image = (image // 256).astype(np.uint8)
        elif image.dtype != np.uint8:
            if (image.dtype.kind not in "iuf" or not np.isfinite(image).all()
                    or image.min() < 0 or image.max() > 255):
                raise ValueError("Expected finite grayscale values in [0, 255] or uint16")
            image = np.rint(image).astype(np.uint8)
        self.gray = np.ascontiguousarray(image)

    @cached_property
    def pixels(self):
        return self.gray.astype(np.float64) / 255.0

    @cached_property
    def textured(self):
        return bool(np.ptp(self.gray))

    @cached_property
    def gradients(self):
        return tuple(cv2.Sobel(self.pixels, cv2.CV_64F, dx, dy, scale=1 / 8)
                     for dx, dy in ((1, 0), (0, 1)))


class Upstream:
    names = DEFAULT_POLAR_CONFIG.feature_names
    signed = ()

    def compute(self, frame):
        return fft_polar_features(frame.gray, polar=DEFAULT_POLAR_CONFIG), frame.textured


class SteerLMin:
    signed = ()

    def __init__(self, sigma=2.0):
        if (isinstance(sigma, bool) or not isinstance(sigma, (int, float))
                or not np.isfinite(sigma) or sigma < 0):
            raise ValueError("steer_lmin sigma must be a finite nonnegative number")
        self.sigma = float(sigma)
        self.names = (f"steer_lmin_s{self.sigma:g}",)

    def compute(self, frame):
        return (steer_lmin(frame.gray, self.sigma),), frame.textured


class Registry:
    def __init__(self, groups, scaling="fixed", bands=(0.02, 0.06, 0.12, 0.24, 0.45),
                 noise_multiplier=3.0, epsilon=1e-12):
        config = RegistryFeatureConfig(
            groups=tuple(groups), scaling=scaling, bands=tuple(bands),
            noise_multiplier=noise_multiplier, epsilon=epsilon,
        )
        self.extractor = RegistryFeatureExtractor(config)
        self.names = self.extractor.feature_names()
        self.signed = frozenset(
            scalar.name for scalar in self.extractor.schema.scalars
            if scalar.transform == "difference"
        )

    def compute(self, frame):
        record = self.extractor.extract(frame.gray)
        return record.values, record.valid


class Gradient:
    names = ("gradient_energy", "laplacian_variance", "total_variation")
    signed = ()

    def compute(self, frame):
        gx, gy = frame.gradients
        energy = gx**2 + gy**2
        lap = cv2.Laplacian(frame.pixels, cv2.CV_64F)
        return (energy.mean(), lap.var(), np.sqrt(energy).mean()), frame.textured


class Tensor:
    names = ("lambda_min", "lambda_max", "anisotropy", "axial_cos", "axial_sin")
    signed = ("axial_cos", "axial_sin")

    def compute(self, frame):
        gx, gy = frame.gradients
        a, b, c = (gx * gx).mean(), (gx * gy).mean(), (gy * gy).mean()
        gap = np.hypot(a - c, 2 * b)
        trace = a + c
        # The axial vector has length equal to confidence (anisotropy).
        denom = max(trace, 1e-12)
        values = (max(0, (trace - gap) / 2), (trace + gap) / 2,
                  gap / denom, (a - c) / denom, 2 * b / denom)
        return values, (trace > 0, trace > 0, trace > 1e-12, gap > 1e-12, gap > 1e-12)


class Contrast:
    names = ("intensity_std", "clipped_fraction")
    signed = ()

    def compute(self, frame):
        clipped = (frame.gray == 0) | (frame.gray == 255)
        return (frame.pixels.std(), clipped.mean()), True


class Polar:
    """Integrated power by radial band and axial sector in cycles per pixel."""

    signed = ()

    def __init__(self, edges=(0.02, 0.06, 0.12, 0.24, 0.45), sectors=8, window=True):
        self.edges = np.asarray(edges, dtype=float)
        if (self.edges.ndim != 1 or self.edges.size < 2 or not np.isfinite(self.edges).all()
                or not (0 <= self.edges[0] < self.edges[-1] <= 0.5)
                or np.any(np.diff(self.edges) <= 0)):
            raise ValueError("Polar edges must increase in [0, 0.5] cycles/pixel")
        if type(sectors) is not int or sectors < 1 or type(window) is not bool:
            raise ValueError("Polar requires a positive sector count and Boolean window")
        self.sectors = sectors
        self.window = window
        self.names = tuple(f"power_b{b}_s{s}" for b in range(len(edges) - 1)
                           for s in range(sectors))

    @lru_cache(maxsize=8)
    def _grid(self, shape):
        h, w = shape
        y, x = np.fft.fftfreq(h)[:, None], np.fft.fftfreq(w)[None, :]
        radius = np.hypot(x, y)
        sector = np.floor(np.arctan2(y, x) * self.sectors / np.pi + 0.5).astype(int)
        band = np.searchsorted(self.edges, radius, side="right") - 1
        keep = (radius > 0) & (band >= 0) & (radius < self.edges[-1])
        bins = band[keep] * self.sectors + sector[keep] % self.sectors
        populated = np.bincount(bins, minlength=len(self.names)) > 0
        win = np.outer(np.hanning(h), np.hanning(w)) if self.window else np.ones(shape)
        return keep, bins, populated, win, win.size * np.sum(win**2)

    def compute(self, frame):
        img = frame.pixels
        keep, bins, valid, win, scale = self._grid(img.shape)
        fft = np.fft.fft2(win * (img - img.mean()))
        power = np.abs(fft[keep]) ** 2 / scale
        return np.bincount(bins, weights=power, minlength=len(self.names)), valid & frame.textured


GROUPS = {"upstream": Upstream, "steer_lmin": SteerLMin, "registry": Registry,
          "gradient": Gradient, "tensor": Tensor, "polar": Polar, "contrast": Contrast}


class FeatureExtractor:
    """The config order defines the schema. Cache only measurements of acquired pixels."""

    def __init__(self, groups: list[dict], cache_size: int = 0):
        self.groups = []
        self.feature_groups = []
        self.channels_by_group = {}
        for spec in groups:
            options = dict(spec)
            name = options.pop("name")
            channels = options.pop("channels", None)
            if name not in GROUPS:
                raise ValueError(f"Unknown feature group {name!r}, choose from {list(GROUPS)}")
            if name == "registry":
                registry_groups = options.get("groups", [])
                parsed_groups = []
                group_channels = {}
                for registry_group in registry_groups:
                    if isinstance(registry_group, str):
                        group_name = registry_group
                        group_selection = channels
                    elif isinstance(registry_group, dict):
                        if set(registry_group) - {"name", "channels"} or "name" not in registry_group:
                            raise ValueError(
                                "Registry groups require a name and optional channels"
                            )
                        group_name = registry_group["name"]
                        group_selection = registry_group.get("channels", channels)
                    else:
                        raise ValueError(
                            "Registry groups must be names or objects with name and channels"
                        )
                    parsed_groups.append(group_name)
                    if group_selection is not None:
                        group_channels[group_name] = group_selection
                options["groups"] = parsed_groups
            group = GROUPS[name](**options)
            self.groups.append(group)
            if isinstance(group, Registry):
                feature_groups = [
                    scalar.group for scalar in group.extractor.schema.scalars
                ]
            else:
                feature_groups = [name] * len(group.names)
            self.feature_groups.extend(feature_groups)
            for feature_group in set(feature_groups):
                group_selection = (
                    group_channels.get(feature_group, channels)
                    if isinstance(group, Registry) else channels
                )
                if group_selection is not None:
                    self.channels_by_group[feature_group] = group_selection
        self.names = tuple(n for group in self.groups for n in group.names)
        if not self.names or len(set(self.names)) != len(self.names):
            raise ValueError("Enable at least one group with unique feature names")
        self.signed = frozenset(n for group in self.groups for n in group.signed)
        if type(cache_size) is not int or cache_size < 0:
            raise ValueError("cache_size must be a nonnegative integer")
        self.cache_size = cache_size
        self._cache = OrderedDict()

    def extract(self, image: np.ndarray) -> FeatureRecord:
        frame = Frame(image)
        if self.cache_size:
            key = (frame.gray.shape, sha256(frame.gray).digest())
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
        values, valid = [], []
        for group in self.groups:
            data, flags = group.compute(frame)
            if len(data) != len(group.names) or not np.isfinite(data).all():
                raise ValueError(f"Invalid feature vector from {type(group).__name__}")
            values.extend(map(float, data))
            valid.extend(map(bool, np.broadcast_to(flags, (len(data),))))
        record = FeatureRecord(tuple(values), tuple(valid))
        if self.cache_size:
            self._cache[key] = record
            if len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)
        return record
