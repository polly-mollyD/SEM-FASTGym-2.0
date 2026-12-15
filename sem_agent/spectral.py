"""Optional pointwise log-amplitude fit for two observations of the same field."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .features import FeatureRecord


@dataclass(frozen=True)
class Spectrum:
    shape: tuple[int, int]
    log_amplitude: np.ndarray
    valid: np.ndarray


@dataclass(frozen=True)
class Fit:
    valid: bool
    count: int
    xx: float = 0.0
    xy: float = 0.0
    yy: float = 0.0
    log_gain: float = 0.0
    residual: float = 0.0
    condition: float = 0.0


class SpectralFit:
    """Estimate signed covariance changes in pixel², without an optical calibration."""

    def __init__(self, references=("first", "previous"), low=0.025, high=0.3,
                 noise_factor=2.0, min_bins=24, max_condition=1e4):
        if (not references or not set(references) <= {"first", "previous"}
                or len(set(references)) != len(references)):
            raise ValueError("Spectral references must be first and/or previous")
        if not (0 < low < high <= 0.5 and noise_factor >= 0 and min_bins >= 4
                and max_condition > 1):
            raise ValueError("Invalid spectral frequency range or fit thresholds")
        self.references = references
        self.low, self.high = low, high
        self.noise_factor, self.min_bins = noise_factor, min_bins
        self.max_condition = max_condition
        self.names = tuple(f"fit_{ref}_{key}" for ref in references
                           for key in ("xx", "xy", "yy", "log_gain", "rms", "rcond", "fraction"))
        self.spectra: list[Spectrum] = []

    @staticmethod
    @lru_cache(maxsize=4)
    def _grid(shape, low, high):
        h, w = shape
        y, x = np.broadcast_arrays(np.fft.fftfreq(h)[:, None], np.fft.rfftfreq(w)[None, :])
        radius = np.hypot(x, y)
        keep = (radius >= low) & (radius < high)
        x, y = x[keep], y[keep]
        # Log amplitude uses -2 pi². Log power would double this multiplier.
        quadratic = -2 * np.pi**2 * np.column_stack((x**2, 2 * x * y, y**2))
        return keep, radius >= 0.45, np.column_stack((quadratic, np.ones(len(x))))

    def spectrum(self, image):
        keep, tail, _ = self._grid(image.shape, self.low, self.high)
        amplitude = np.abs(np.fft.rfft2(image - image.mean()))
        floor = max(1e-12, amplitude.max() * 1e-10, self.noise_factor * np.median(amplitude[tail]))
        samples = amplitude[keep]
        return Spectrum(image.shape, np.log(np.maximum(samples, floor)), samples > floor)

    def compare(self, current: Spectrum, reference: Spectrum) -> Fit:
        if current.shape != reference.shape:
            raise ValueError("Paired spectra require identical image shapes within one episode")
        valid = current.valid & reference.valid
        count = int(valid.sum())
        if count < self.min_bins:
            return Fit(False, count)
        design = self._grid(current.shape, self.low, self.high)[2][valid]
        target = current.log_amplitude[valid] - reference.log_amplitude[valid]
        # One Huber reweighting pass limits the influence of noisy frequency bins.
        weights = np.ones(count)
        for _ in range(2):
            coeff, _, rank, singular = np.linalg.lstsq(
                design * weights[:, None], target * weights, rcond=None
            )
            if rank < 4 or singular[0] > self.max_condition * singular[-1]:
                return Fit(False, count)
            errors = target - design @ coeff
            threshold = max(1e-10, 2 * np.median(np.abs(errors)))
            weights = np.sqrt(threshold / np.maximum(np.abs(errors), threshold))
        return Fit(True, count, *map(float, coeff), float(np.sqrt(np.mean(errors**2))),
                   float(singular[0] / singular[-1]))

    def reset(self):
        self.spectra.clear()

    def append(self, image) -> FeatureRecord:
        now = self.spectrum(image)
        values, flags = [], []
        for ref in self.references:
            if self.spectra:
                baseline = self.spectra[0 if ref == "first" else -1]
                fit = self.compare(now, baseline)
            else:
                fit = Fit(False, 0)
            values.extend((fit.xx, fit.xy, fit.yy, fit.log_gain, fit.residual,
                           1 / fit.condition if fit.valid else 0.0,
                           fit.count / max(1, len(now.valid))))
            flags.extend([fit.valid] * 6 + [bool(self.spectra)])
        self.spectra.append(now)
        return FeatureRecord(tuple(values), tuple(flags))
