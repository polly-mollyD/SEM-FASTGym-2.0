import os
from pathlib import Path

import numpy as np
import pytest

from sem_research.features import FeatureConfig, FeatureExtractor
from sem_research.feature_research.axis_sweeps import read_frames, sections, series


@pytest.mark.parametrize("half", [3, 4, 5])
def test_one_axis_at_a_time(half):
    scans = sections(half)
    assert list(scans) == list("ZXY")
    unique = set()
    for i, path in enumerate(scans.values()):
        assert path[half] == (0, 0, 0)
        points = np.asarray(path)
        assert not np.delete(points, i, axis=1).any()
        np.testing.assert_array_equal(points[:, i], np.arange(-half, half + 1))
        unique.update(path)
    assert len(unique) == 1 + 6 * half


@pytest.mark.real_data
def test_sweep_matches_upstream_lattice():
    root = Path(os.environ.get("SEM_DATA", "external/SEM-FASTGym/data/sem_fastgym_v1"))
    if not (root / "volumes.csv").is_file():
        pytest.skip("Set SEM_DATA to the extracted archive")
    from sem_fastgym.oob_synth import GridImages
    grid = GridImages(root, "vol_03")
    ext = FeatureExtractor(FeatureConfig(groups=("T01", "T06")))
    row, steps, scans, frames, _ = read_frames(root, "vol_03", ext)
    assert row["volume_id"] == "vol_03"
    assert steps == (20, 60, 60)
    assert len(frames) == 19
    for p, frame in frames.items():
        np.testing.assert_array_equal(frame["pixels"], grid.image(p))
    for name in ext.feature_names():
        a = series(scans, frames, name)
        assert a.shape == (3, 7)
        assert np.all(a[:, 3] == a[0, 3])
