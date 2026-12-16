import numpy as np
import pytest

from sem_research.feature_research.bank import ordered_labels
from sem_research.feature_research.sensitivity import interactions, measures, plane, maps_row
from sem_research.features import FeatureExtractor


def lattice():
    return np.mgrid[-2:3, -2:3, -2:3].astype(float)


def test_linear_main_effect_and_units():
    z, x, _ = lattice()
    a = 2*z + x
    focus = measures(a, 0)
    assert focus["pairs"] == 4*5**2
    assert focus["median_abs_step"] == 2
    assert focus["main_pct"] == pytest.approx(80)
    assert focus["odd_pct"] == pytest.approx(80)
    assert focus["even_pct"] == pytest.approx(0)
    assert measures(a, 1)["main_pct"] == pytest.approx(20)
    assert measures(a, 2)["median_abs_step"] == 0
    assert measures(12*a+45, 0)["step_pct_span"] == pytest.approx(focus["step_pct_span"])


def test_peak_and_even_symmetry():
    z, x, y = lattice()
    a = -(z**2 + x**2 + y**2)
    result = measures(a, 0)
    assert result["odd_pct"] == 0 and result["main_pct"] == pytest.approx(100/3)
    assert result["center_monotone_outward"] == result["center_unique_max"] == 1
    assert result["lines_peak_at_zero_incl_ties"] == 25
    assert result["lines_with_offcenter_interior_peak"] == 0
    assert interactions(a)["unique_global_peak_at_expert"] == 1


@pytest.mark.parametrize("i,j,key", [(0,1,"ZX"), (0,2,"ZY"), (1,2,"XY")])
def test_pure_interactions_and_orthogonality(i, j, key):
    grid = lattice()
    a = grid[i]*grid[j]
    r = interactions(a)
    assert r[key+"_pct"] == pytest.approx(100)
    for k in range(3):
        m = measures(a, k)
        assert m["main_pct"] == 0
        assert m["total_pct"] == pytest.approx(0 if k not in (i,j) else 100)
    if i == 0:
        assert r["XY"[j-1] + "_reversal"] == 1
    assert interactions(grid.prod(axis=0))["ZXY_pct"] == pytest.approx(100)


def test_interaction_sum_random_cube():
    a = np.random.default_rng(42).standard_normal((7,7,7))
    main = [measures(a,i) for i in range(3)]
    joint = interactions(a)
    assert sum(m["main_pct"] for m in main) + sum(
        joint[k+"_pct"] for k in ["ZX","ZY","XY","ZXY"]) == pytest.approx(100)
    assert main[0]["total_pct"] == pytest.approx(
        main[0]["main_pct"] + sum(joint[k+"_pct"] for k in ["ZX","ZY","ZXY"]))


def test_missing_values_and_constants():
    a = np.ones((5,5,5))
    assert measures(a, 0)["status"] == "constant"
    assert measures(a, 0)["center_max_tie"] == 1
    assert interactions(a)["ZX_pct"] is None
    a[2,2,2] = np.nan
    r = measures(a, 0)
    assert r["status"] == "missing_cell" and r["main_pct"] is None
    assert r["pairs"] == 98 and r["center_unique_max"] is None
    assert r["step_pct_span"] is None
    r = measures(np.full_like(a,np.nan), 0)
    assert r["pairs"] == 0 and r["median_abs_step"] is None


def test_plane_orientation_and_ties():
    z,x,y = lattice()
    a = 100*z + 10*x + y
    assert plane(a,"Z","X",-1)[0,0] == -181
    assert plane(a,"Z","Y",1)[0,-1] == 212
    assert plane(a,"X","Y",2)[-1,0] == 178
    with pytest.raises(ValueError):
        plane(a,"X","Y",-3)
    spec = FeatureExtractor().schema.scalars[0]
    row = maps_row("toy", spec, x, "Z","X",0)
    assert row["peak_count"] == 5 and not row["expert_is_max"]
    assert maps_row("toy", spec, x, "Z","X",1)["expert_is_max"] is None


def test_labels_cannot_duplicate_or_misalign(tmp_path):
    z,x,y = lattice()
    meta = dict(grid_size=5, n_images=125, step_dz_dac=20, step_dsx_dac=5, step_dsy_dac=10)
    path = tmp_path / "dataset_labels.csv"
    header = "filename,iz,ix,iy,dZ,dSx,dSy"
    rows = [f"{i}.png,{a},{b},{c},{a*20},{b*5},{c*10}"
            for i,(a,b,c) in enumerate(zip(*[q.ravel().astype(int) for q in (z,x,y)]))]
    path.write_text("\n".join([header,*reversed(rows)]))
    assert ordered_labels(tmp_path, meta)[0]["filename"] == "0.png"
    path.write_text("\n".join([header,rows[1],*rows[1:]]))
    with pytest.raises(ValueError):
        ordered_labels(tmp_path, meta)
    path.write_text("\n".join([header,rows[0].replace("-40","-20"),*rows[1:]]))
    with pytest.raises(ValueError):
        ordered_labels(tmp_path, meta)
