"""Analytic periodic Gaussian blur tests for the optional paired module."""

from dataclasses import replace

import numpy as np
import pytest

from sem_agent.config import Experiment
from sem_agent.observations import Observer
from sem_agent.spectral import SpectralFit


def blur(image, xx, xy, yy):
    h, w = image.shape
    x, y = np.fft.fftfreq(w)[None, :], np.fft.fftfreq(h)[:, None]
    mtf = np.exp(-2 * np.pi**2 * (xx * x**2 + 2 * xy * x * y + yy * y**2))
    return np.fft.ifft2(np.fft.fft2(image) * mtf).real


@pytest.mark.parametrize("seed", [1, 7])
def test_covariance_gain_and_material_cancellation(seed):
    texture = np.random.default_rng(seed).normal(size=(95, 121))
    before = blur(texture, 1.5, 0, 0.4)
    after = 1.3 * blur(texture, 0.6, -0.3, 1.2)
    fit = SpectralFit()
    a, b = fit.spectrum(before), fit.spectrum(after)
    result = fit.compare(b, a)
    assert result.valid and result.count >= 24 and result.residual < 1e-10
    np.testing.assert_allclose([result.xx, result.xy, result.yy], [-0.9, -0.3, 0.8])
    assert result.log_gain == pytest.approx(np.log(1.3))
    assert fit.compare(a, b).xy == pytest.approx(0.3)
    noisy = after + np.random.default_rng(seed + 11).normal(0, 0.15, after.shape)
    degraded = fit.compare(fit.spectrum(noisy), a)
    assert not degraded.valid or degraded.residual > 0.01


def test_reject_insufficient_signal_and_reset():
    fit = SpectralFit()
    rng = np.random.default_rng(42)
    texture = rng.integers(0, 256, (128, 160), dtype=np.uint8)
    for image in (np.ones_like(texture), np.tile(texture[0], (texture.shape[0], 1))):
        spectrum = fit.spectrum(image)
        assert not fit.compare(spectrum, spectrum).valid
    with pytest.raises(ValueError, match="identical image shapes"):
        fit.compare(fit.spectrum(texture), fit.spectrum(texture.T))
    observer = Observer(replace(Experiment.load(), spectral_fit={"noise_factor": 0.0}))
    first = observer.acquire(texture, (0, 0, 0))
    second = observer.acquire(texture, (0, 1, 0))
    assert not first["history"][0, -28:].any()
    assert second["history"][1, -14:].all()
    assert len(observer.paired.spectra) == 2
    observer.reset()
    assert not observer.paired.spectra
    fresh = observer.acquire(texture.T, (0, 0, 0))
    assert not fresh["history"][0, -28:].any()
