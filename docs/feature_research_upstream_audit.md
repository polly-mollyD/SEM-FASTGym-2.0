> **Layout note.** The paths `external/SEM-FASTGym` below are from the original zip delivery. In this repository the upstream package is `sem_fastgym/` at the root and the research code is `src/sem_research/`; install with `pip install -e .`, set `SEM_DATA=data/sem_fastgym_v1`, and run `pytest` from the root.

# Upstream audit · 2026-12-15

## Source and environment

The project folder started with two instruction files and the notebook. The Downloads copies of AGENT.md and AGENTS.md matched the local files by SHA-256. The singular team file and exploratory notebook still match the handoff hashes. Notebook cells were read without execution. No earlier feature implementation or dataset was found. The team specification describes the broader system. The feature track uses its own §12 for sequencing.

The separate [MIT checkout](https://github.com/zzy-kevin/SEM-FASTGym/tree/95d5048c8623050ba747a8a16940952c23c87350) at `external/SEM-FASTGym` is detached at `95d5048c8623050ba747a8a16940952c23c87350`. Git 2.56.0.windows.4 reported no tracked changes. The upstream license is intact. The audited version matches the initial pin. No divergence from the team API was needed.

The Windows launcher listed no installed Python. The bundled Python 3.12.14 created a project-only .venv. Installed the upstream test extra, PyYAML and scikit-learn. The resolved versions include SEM-FASTGym 1.0.0, NumPy 2.5.5, SciPy 1.18.1, OpenCV 5.1.0.95, Gymnasium 1.4.0, scikit-learn 1.10.0, ONNX Runtime 1.32.0 and pytest 9.2.0. See [requirements.lock](../requirements.lock) for the nonlocal packages. CPU only. PyTorch, SB3 and optional training packages were left uninstalled for this track.

## Archive and labels

The upstream downloader fetched [Zenodo record 25042491](https://doi.org/10.5281/zenodo.25042491) with checksum verification enabled. The ZIP is retained alongside the extraction at `external/SEM-FASTGym/data/sem_fastgym_v1`. Remote MD5 verification passed. The archive is 2,688,527,958 bytes.

| Artifact | Digest |
|---|---|
| Archive MD5 | `8a190321e376e09bd40f53b28a421d70` |
| Archive SHA-256 | `2d639973944f99e5e3b1583fceb8c7b4bda495ad13b53484b8b1b4d4bcc23886` |
| volumes.csv SHA-256 | `f99a53e4448da91a34a0ed40662b3c7af30d5802077cb3e8dc4adf319f09b1e0` |
| folds_cv5.json SHA-256 | `dcc1b97e620bc51023a3e0ec1c3636212b3c54cf49799862b6a857c0c0ee45d8` |

The audit checked 25,388 archive entries, 40 complete volume grids and all 25,346 PNG headers for 388 × 388, 8-bit grayscale. Full image decoding was limited to the upstream checks and sampled runs. The archive has 13 grids of side 7, 25 of side 9 and two of side 11. Every label file covers its entire centered grid once. Filenames match the image sets. Axis order is Z, X, Y. For every row, multiplying the integer index by the manifest step gives the recorded DAC offset. Subtracting these offsets from floating-point absolute settings gives one fixed origin per volume.

- Labels contain filename, iz, ix, iy, dZ, dSx, dSy, abs_Z, abs_Sx and abs_Sy. The manifest contains volume_id, acquired_date, grid_size, n_images, image_width, image_height, step_dz_dac, step_dsx_dac, step_dsy_dac and magnification_x.
- Observed focus steps span 8–80 DAC and stigmator steps span 8–180. Nominal magnifications range from 3,500× to 40,000× where available. vol_01 through vol_07 have blank magnification. Simulator fallbacks are excluded from model inputs.
- The archive README describes ten specimens but neither CSV contains the volume-to-specimen mapping. There is no verified transfer split by material. Do not infer identity from acquisition dates or numbering. Request a verified group map before reporting leave-one-specimen-out results.

The five official folds each contain 32 train and 8 distinct validation volumes, with every volume held out once. [Audit output](../outputs/audit_20261215T221820Z_30691333/audit.json) and [evaluator-only starts](../outputs/audit_20261215T221820Z_30691333/official_starts.json) record 15,360 scenarios. The sampling rule mirrors upstream sorted offsets, seeded without replacement, 32 per volume, seeds 0–2, four separate budgets 5/10/25/50, margin 2. These are prepared inputs. No outer-fold score was evaluated. The smoke check uses separate inner starts.

## Executable checks and boundaries

Before extraction, 16 upstream tests passed and 3 real checks skipped. After extraction 18 passed and one failed in this folder. Windows OpenCV imread returned None for the absolute path containing Cyrillic. The same image loaded via an ASCII short path and via a relative path. The upstream simulator itself uses imdecode and fromfile. [test_upstream.ps1](../scripts/test_upstream.ps1) stages a Git archive of the exact revision in ASCII TEMP and links the original dataset for the test duration. The unchanged suite then passed all 19 tests twice. The script removes its temporary junction and leaves the small archived test checkout in TEMP. On a normal ASCII checkout the direct pytest command suffices.

The deployment self-check loaded the 47-dimensional ONNX bundle and produced six valid deterministic actions. Descriptor parity uses the original extract_observation path on native inputs. The U channels are smoothed Sobel tensor minimum eigenvalue at σ=2 and summed FFT magnitude after 7×7 median filtering, Hann window and radius 6 through 63. The direct simulator adapter uses the original ObservationBuilder, RLPolicy and bundle move map. Applied lattice displacements replace hardware DAC conversion. The ONNX model saw all 40 volumes during training.

The benchmark resets once before invoking the controller. A joint move costs one image, STOP is free, and a move past the budget truncates. A left_area attempt increments official steps and returns stale pixels. The adapter tracks fresh acquisitions separately, uses observed motion after clamping, and explicitly stops at the last available frame. No physical microscope interface was used.

Upstream provides build_feature_tables.py, run_cv5.py, train_deploy_model.py and run_benchmark.py. Candidate controls include stop_at_start, random_sampling, coordinate_sweep, hill_climb, quadratic_line_search, nelder_mead, ong1997, beacon, gpr_exploit, mapfost, deepfocus_pair and imitation_dagger variants. Full training and the classical benchmark remain outside this smoke check.
