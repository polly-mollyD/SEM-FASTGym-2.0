# Parity between sem_agent (policy features, main) and sem_research (research features) on shared columns (#13).
# Tolerances: U01/U02 agree to float noise; T group differs only by border handling; F group is bin-exact (test_polar_alignment).
import numpy as np, pytest
from sem_agent.features import FeatureExtractor as Main
from sem_research.features import FeatureConfig, FeatureExtractor as Res

EDGES = (0.02, 0.06, 0.12, 0.24, 0.45)
rng = np.random.default_rng(0)
FRAMES = [np.clip(np.rint(128 + 40 * np.fft.ifft2(np.fft.fft2(rng.standard_normal((160, 176)))
          * np.exp(-s * np.hypot(*np.meshgrid(np.fft.fftfreq(176), np.fft.fftfreq(160))) ** 2 * 50)).real
          * 6), 0, 255).astype(np.uint8) for s in (0.5, 2, 8)]

def both():
    m = Main([{"name": "upstream"}, {"name": "tensor"}, {"name": "gradient"},
              {"name": "polar", "edges": list(EDGES), "sectors": 8}])
    r = Res(FeatureConfig(groups=("U01", "U02", "T01", "T02", "T03", "T04", "T05", "T06", "F01"), bands=EDGES))
    return m, r

def col(ext, rec, name): return rec.values[ext.names.index(name) if hasattr(ext, "names") else ext.feature_names().index(name)]

PAIRS = [("steer_lmin_s2", "steer_lmin_s2", 1e-6), ("polar_total", "polar_total", 1e-6),
         ("gradient_energy", "gradient_energy", 2e-2), ("lambda_min", "lambda_min", 2e-2),
         ("lambda_max", "lambda_max", 2e-2), ("coherence", "anisotropy", 5e-2),
         ("qx", "axial_cos", 5e-2), ("qy", "axial_sin", 5e-2)]   # tol = relative, border handling differs

@pytest.mark.parametrize("img", FRAMES)
@pytest.mark.parametrize("r_name,m_name,tol", PAIRS)
def test_column_parity(img, r_name, m_name, tol):
    m, r = both(); a, b = col(r, r.extract(img), r_name), col(m, m.extract(img), m_name)
    assert abs(a - b) <= tol * max(abs(b), 1e-3) + (0.01 if r_name in ("qx", "qy") else 0), (r_name, a, b)  # signed ratios near 0: absolute slack

@pytest.mark.parametrize("img", FRAMES)
def test_band_edges_identical_and_band_totals(img):
    assert FeatureConfig(bands=EDGES).bands == tuple(Main([{"name": "polar"}]).groups[0].edges)  # default edges must match
    m, r = both()
    mp, rp = m.extract(img).values, r.extract(img).values
    for b in range(4):   # band totals: noise floor in research only -> loose tol
        tot = sum(mp[m.names.index(f"power_b{b}_s{s}")] for s in range(8))
        assert abs(rp[r.feature_names().index(f"power_b{b}")] - tot) <= 0.6 * tot

def test_default_edges_equal():
    assert tuple(FeatureConfig().bands) == tuple(Main([{"name": "polar"}]).groups[0].edges)
