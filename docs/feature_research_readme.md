> **Layout note.** The paths `external/SEM-FASTGym` below are from the original zip delivery. In this repository the upstream package is `sem_fastgym/` at the root and the research code is `src/sem_research/`; install with `pip install -e .`, set `SEM_DATA=data/sem_fastgym_v1`, and run `pytest` from the root.

# SEM feature research

This workspace contains the Stage 0 audit and Stage 1 development pipeline for challenge 3.25. See the [run log](docs/feature_research_status.md) and [upstream audit](docs/upstream_audit.md). The reference notebook and team proposal remain independent.

## Reproduce on Windows

Run PowerShell from this folder. For a fresh checkout, use Python 3.12 and a Git version supporting `clone --revision`. The current workspace already contains the checkout, virtual environment and data. Skip setup and download when reusing them.

```powershell
git clone --revision=95d5048c8623050ba747a8a16940952c23c87350 https://github.com/zzy-kevin/SEM-FASTGym.git external/SEM-FASTGym
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.lock "./external/SEM-FASTGym[test]"
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -u external/SEM-FASTGym/scripts/download_dataset.py --keep-zip
```

For each session, set the source and dataset paths. The synthetic run and unit tests can run before download. Only U01 and U02, the simulator and upstream checks require SEM-FASTGym. To use the library elsewhere install the local project with `python -m pip install -e .` in the intended environment.

```powershell
$env:PYTHONUTF8='1'
$env:PYTHONPATH='src'
$env:SEM_DATA='external/SEM-FASTGym/data/sem_fastgym_v1'
$py='.\.venv\Scripts\python.exe'
& $py -m pytest -q -rs --tb=short
& $py -m sem_research.feature_research.smoke
& $py -m sem_research.feature_research.audit --data $env:SEM_DATA
& $py -m sem_research.feature_research.smoke --data $env:SEM_DATA
```

Each run creates a new subdirectory under `outputs/`. Verify the printed run directories with `& $py scripts/verify_smoke.py <synthetic-directory> <real-directory>` after replacing the placeholders. The upstream test path workaround and ONNX check are documented in the audit.

## Acquisition-loop example

```python
from sem_research.features import FeatureConfig, FeatureExtractor

extractor = FeatureExtractor(FeatureConfig.load("configs/features.yaml"))

def observe(image, rel_pos, history):
    # The caller owns a fresh list per episode and passes only new acquisitions.
    record = extractor.extract(image)
    def relative(entry):
        if entry is None:
            return extractor.compare(record, None, applied_delta=(0, 0, 0))
        old_pos, old_record = entry
        motion = tuple(a - b for a, b in zip(rel_pos, old_pos, strict=True))
        return extractor.compare(record, old_record, applied_delta=motion)
    initial = relative(history[0] if history else None)
    previous = relative(history[-1] if history else None)
    history.append((tuple(rel_pos), record))
    return record, initial, previous
```

A fresh extraction returns a finite read-only float32 vector, a Boolean validity vector, a schema digest and optional frequency counts. On the first acquisition both references are missing. Repeated observations retain their own masks and can have valid zero changes. Pass the displacement from the selected reference in observed lattice steps, in Z, X, Y order. Never pass a hidden position or label. The team owns history management, STOP, action decoding and training. A terminal stale image must stay out of history.

## Feature contract

- `FeatureExtractor()` enables 64 T and F measurements. The experiment YAML adds the two pinned U descriptors for 66 total. List group IDs in the desired order. Every block in `registry.py` declares names, units, dependency and transform. Export via `extractor.schema.serialize()`, reload with `FeatureExtractor.from_schema(text)`. Schema and source content enter the optional per-image disk cache key. Use separate cache directories for offline work. Online extraction requires the acquired image.
- Accept H by W real grayscale arrays. The minimum side is 8 for T/F and 126 with either U. Use uint8 for native SEM parity. T/F divide uint16 by 65535 and other inputs in [0,255] by 255, including floats. The optional robust path clips to percentiles 1 and 99 then rescales, falling back to fixed scaling on a degenerate range. No resize, smoothing or crop precedes T/F. U always receives the original input and delegates conversion to upstream. Metadata is disabled.
- T01–T07 use reflected boundaries, 3 by 3 Sobel derivatives divided by 8, the discrete four-neighbor Laplacian and a global second-moment tensor. T01 and T04–T07 share three sufficient statistics. Axial direction i is iπ/8 from increasing columns towards increasing rows. The tensor ratio and signed terms require energy above epsilon. Energy itself can be a valid zero.
- F01–F06 use a mean-centered 2D Hann FFT. Power is squared magnitude divided by pixel count times summed squared window weights. Frequencies use separate horizontal and vertical grids in cycles per pixel. Bands are left-closed, right-open. Sector i spans [iπ/8,(i+1)π/8) modulo π. Radial and cell values are integrated powers. Angular shares, centroid and axial moments use retained total power. The ratio uses bands 3 and 2, indexed from zero. The initial fixed noise proxy keeps frequencies above three times the median power at radii ≥0.5 and above epsilon per pixel. This heuristic may reject weak signal or pass noise. Counts reflect retained Fourier samples, including conjugate partners. Empty cells are masked.
- For positive channels compare log of aggregate plus fixed epsilon, for signed Q and axial moments subtract directly. The notebook also pools before taking logs but uses per-bin averages on unnormalized power. This implementation changes the scale and masks. The pointwise log-power arm remains a Stage 2 comparison.
- `offline.npz` contains evaluator-only arrays. Rows index eligible entries of `starts.json` through `start_rows`. The single and pair matrices place values before masks. The second raw record and paired counts are also saved. Predictions use only validation rows in their original order. Never pass the archive or controller trace file directly to a policy.

## Attribution

The external [SEM-FASTGym source](https://github.com/zzy-kevin/SEM-FASTGym/tree/95d5048c8623050ba747a8a16940952c23c87350) by Kevin Zhang and collaborators retains its MIT license. The [SEM-FASTGym V1.0 dataset](https://doi.org/10.5281/zenodo.25042491) by Zhang et al. (2026) is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The local measurements are derived from those micrographs. The synthetic fixtures are generated independently.
