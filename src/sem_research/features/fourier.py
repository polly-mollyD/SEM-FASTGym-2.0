"""Hann-windowed, normalized power with axial sectors in image coordinates."""
from functools import lru_cache

import numpy as np


@lru_cache(maxsize=8)
def grid(shape, bands):
    h, w = shape
    u, v = np.meshgrid(np.fft.fftfreq(w), np.fft.fftfreq(h))
    r = np.hypot(u, v)
    theta = np.arctan2(v, u) % np.pi
    band = np.searchsorted(bands, r, side="right") - 1
    sector = (np.floor(theta * (8 / np.pi)).astype(int) % 8)
    window = np.outer(np.hanning(h), np.hanning(w))
    # Parseval normalization for integrated power per window-weighted pixel.
    window /= np.sqrt(window.size * np.sum(window**2))
    return window, r, theta, band, sector


def fourier(frame):
    cfg = frame.config
    x = frame.intensity
    window, radius, theta, band, sector = grid(x.shape, cfg.bands)
    power = np.abs(np.fft.fft2(window * (x - x.mean())))**2
    # High-radius median as a conservative white-noise proxy, fixed before any split.
    tail = power[radius >= 0.5]
    floor = cfg.noise_multiplier * np.median(tail) if tail.size else 0
    keep = (band >= 0) & (band < 4) & (power > max(floor, cfg.epsilon / x.size))
    ids = 8 * band[keep] + sector[keep]
    counts = np.bincount(ids, minlength=32)
    frame.frequency_counts = tuple(counts)
    weights = power[keep]
    bins = np.bincount(ids, weights=weights, minlength=32).reshape(4, 8)
    radial = bins.sum(axis=1)
    total = radial.sum()
    ok = total > cfg.epsilon
    denom = total if ok else 1.0
    angles = 2 * theta[keep]
    moments = [np.sum(weights * fn(angles)) / denom for fn in (np.cos, np.sin)]
    ratio_ok = radial[2] > cfg.epsilon and radial[3] > 0
    return {
        "F01": (radial, radial > 0),
        "F02": (bins.sum(axis=0) / denom, (bins.sum(axis=0) > 0) & ok),
        "F03": (bins.ravel(), counts > 0),
        "F04": ([np.sum(weights * radius[keep]) / denom], [ok]),
        "F05": ([radial[3] / radial[2] if ratio_ok else 0], [ratio_ok]),
        "F06": (moments, [ok, ok]),
    }
