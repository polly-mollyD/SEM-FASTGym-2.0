from dataclasses import replace
import json

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from sem_research.features import FeatureConfig, FeatureExtractor
from sem_research.features.registry import register
from sem_research.features.tensor import tensor


def noise(shape=(128, 160)):
    return np.random.default_rng(42).integers(256, size=shape, dtype=np.uint8)


def columns(ext, image):
    return dict(zip(ext.feature_names(), ext.extract(image).values, strict=True))


@pytest.mark.parametrize("shape", [(8, 8), (9, 45), (88, 117), (388, 388)])
@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.float32])
def test_shapes(shape, dtype):
    ext = FeatureExtractor()
    a = ext.extract(noise(shape).astype(dtype))
    assert a.values.shape == a.valid.shape == (64,)
    assert a.values.dtype == np.float32 and a.valid.dtype == bool
    assert np.isfinite(a.values).all() and len(a.frequency_counts) == 32
    assert not np.any(a.values[~a.valid])
    if shape == (8, 8):
        assert min(a.frequency_counts) == 0


@pytest.mark.parametrize("bad", [np.zeros((7, 9)), np.zeros((12, 12, 3)),
                                  np.full((16, 16), np.nan), np.full((8, 8), np.inf),
                                  np.full((8, 8), -1), np.full((10, 10), 256.0),
                                  np.ones((8, 8), complex), np.ones((8, 8), bool)])
def test_bad_input(bad):
    with pytest.raises(ValueError):
        FeatureExtractor().extract(bad)


def test_blank_clipping_and_robust():
    ext = FeatureExtractor(FeatureConfig(scaling="robust"))
    a = ext.extract(np.full((19, 40), 127, np.uint8))
    valid = dict(zip(ext.feature_names(), a.valid, strict=True))
    assert valid["gradient_energy"] and not valid["coherence"]
    assert not valid["centroid"] and not any(a.frequency_counts)
    assert np.isfinite(ext.extract((noise() > 125).astype(float) * 255).values).all()


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.float64])
def test_upstream_parity(dtype):
    upstream = pytest.importorskip("sem_fastgym.features")
    ext = FeatureExtractor(FeatureConfig.load("configs/features.yaml"))
    x = noise((126, 201)).astype(dtype)
    assert len(ext.feature_names()) == 66
    assert ext.feature_names()[:2] == upstream.DEFAULT_FEATURE_CONFIG.active_feature_names
    np.testing.assert_array_equal(ext.extract(x).values[:2],
                                  upstream.extract_observation(x).astype(np.float32))
    with pytest.raises(ValueError):
        ext.extract(noise((125, 160)))


def test_schema_order_toggles_and_content_cache(tmp_path):
    cfg = FeatureConfig(groups=("F06", "T01"))
    ext = FeatureExtractor(cfg, cache_dir=tmp_path)
    assert ext.feature_names() == ("cos2", "sin2", "gradient_energy")
    assert FeatureExtractor.from_schema(ext.schema.serialize()).schema == ext.schema
    malformed = json.loads(ext.schema.serialize())
    malformed["version"] += 1
    with pytest.raises(ValueError):
        FeatureExtractor.from_schema(json.dumps(malformed))
    a = ext.extract(noise())
    b = FeatureExtractor(cfg, cache_dir=tmp_path).extract(noise())
    np.testing.assert_array_equal(a.values, b.values)
    np.testing.assert_array_equal(a.valid, b.valid)
    assert a.frequency_counts == b.frequency_counts
    assert len(list(tmp_path.glob("*.npz"))) == 1
    ext.extract(noise().T)
    c = FeatureExtractor(replace(cfg, scaling="robust"), cache_dir=tmp_path).extract(noise())
    assert len(list(tmp_path.glob("*.npz"))) == 3
    with pytest.raises(ValueError):
        ext.compare(a, c, applied_delta=(0, 0, 0))
    with pytest.raises(ValueError):
        a.values.setflags(write=True)
    with pytest.raises(ValueError):
        ext.extract(noise(), metadata={"volume_id": "private"})


def test_invalid_config():
    for ids in [(), ("T00",), ("T01", "T01")]:
        with pytest.raises(ValueError):
            FeatureExtractor(FeatureConfig(groups=ids))
    with pytest.raises(ValueError):
        register("test", tensor, ["qx"], "1")
    with pytest.raises(ValueError):
        FeatureConfig(bands=(0.1, 0.1, 0.2, 0.3, 0.4))


def test_tensor_spectrum_rotation_and_blur():
    ext = FeatureExtractor()
    y, x = np.indices((128, 160))
    wave = 120 + 90 * np.sin(2 * np.pi * x / 8)
    a, b = [columns(ext, img) for img in (wave, wave.T)]
    assert a["qx"] > 0.99 and b["qx"] < -0.99
    assert a["cos2"] > 0.98 and b["cos2"] < -0.98
    assert abs(a["centroid"] - 0.125) < 0.001
    diag = columns(ext, 120 + 90 * np.sin(2 * np.pi * (x + y) / 10))
    assert diag["qy"] > 0.95 and diag["sin2"] > 0.98
    img = noise().astype(float)
    raw = columns(ext, img)
    blur = columns(ext, gaussian_filter(img, 1.5))
    for key in ["gradient_energy", "laplacian_variance", "total_variation", "centroid"]:
        assert raw[key] > blur[key]
    assert np.isclose(raw["lambda_min"] + raw["lambda_max"], raw["gradient_energy"])
    assert np.isclose(np.hypot(raw["qx"], raw["qy"]), raw["coherence"])
    for i in range(4):
        assert np.isclose(raw[f"energy_a{i}"] + raw[f"energy_a{i+4}"], raw["gradient_energy"])
        assert np.isclose(sum(raw[f"power_b{i}_a{j}"] for j in range(8)), raw[f"power_b{i}"])
    assert np.isclose(sum(raw[f"share_a{i}"] for i in range(8)), 1)


def test_pair_masks_transforms_and_revisit():
    ext = FeatureExtractor(FeatureConfig(groups=("T01", "T06")))
    a = ext.extract(noise())
    first = ext.compare(a, None, applied_delta=(0, 0, 0))
    assert not first.reference_present and not first.valid.any()
    b = ext.extract(noise().T.astype(float) / 2)
    d = ext.compare(b, a, applied_delta=(1, 0, -1))
    assert d.reference_present and d.applied_delta == (1, 0, -1)
    np.testing.assert_allclose(d.values, [np.log(0.25), -2 * a.values[1], 0], atol=1e-6)
    same = ext.compare(a, a, applied_delta=(0, 0, 0))
    assert same.valid.all() and not same.values.any()
    zero = ext.extract(np.zeros((40, 40)))
    assert ext.compare(zero, a, applied_delta=(0, 1, 0)).valid.tolist() == [True, False, False]
    with pytest.raises(ValueError):
        ext.compare(a, d, applied_delta=(0, 0, 0))
    for move in [(0.5, 0, 0), (True, 0, 0), (0, 0)]:
        with pytest.raises(ValueError):
            ext.compare(a, b, applied_delta=move)
