> **Layout note.** The paths `external/SEM-FASTGym` below are from the original zip delivery. In this repository the upstream package is `sem_fastgym/` at the root and the research code is `src/sem_research/`; install with `pip install -e .`, set `SEM_DATA=data/sem_fastgym_v1`, and run `pytest` from the root.

# Feature research status · 2026-12-15

Stage 0 executed with one unresolved metadata dependency. The minimum Stage 1 feature and Ridge pipeline works on synthetic fixtures and a small real development split. No feature set has been selected. Begin the next session with the Stage 2 checkpoint below.

## Stage 0

[Audit](feature_research_upstream_audit.md) records the source revision, dependency setup, data checks and simulator behavior. The [saved audit](../outputs/audit_20261215T221820Z_30691333/audit.json) contains the checksums and manifest fields. The external Git working tree is clean. Instruction copies match and the reference notebook is unchanged. Upstream self-check passed. The full upstream suite passed 19 tests with the Windows path workaround. The project suite passed 37 tests including real-data checks. There were no skips in those final runs.

A verified volume-to-specimen map is missing. Use volume-disjoint development comparisons until that mapping is available. The ten specimens mentioned by the dataset card cannot be recovered from the manifest alone. Do not treat unknown magnification as a measurement.

## Stage 1

The public [feature package](../src/sem_research/features/__init__.py) implements U01–U02, T01–T07 and F01–F06. The [integration example](../README.md) was executed with first and subsequent observations. The default experiment uses 66 scalars and 66 masks. Registry order, schema round trips, content caching, missing comparisons, signed changes, masks, tensor identities, rotations, controlled blur, seeded sampling, matching, anchor arithmetic and simulator accounting have tests. U matches the pinned extractor at the float32 interface.

### Final runs

| Input | Run | Evidence |
|---|---|---|
| Synthetic periodic Gaussian textures | synthetic_20261215T221931Z_30c1a82f | [Report](../outputs/synthetic_20261215T221931Z_30c1a82f/report.md) · [Metrics](../outputs/synthetic_20261215T221931Z_30c1a82f/metrics.json) |
| SEM training-fold subset | real_development_20261215T221935Z_912a75be | [Report](../outputs/real_development_20261215T221935Z_912a75be/report.md) · [Metrics](../outputs/real_development_20261215T221935Z_912a75be/metrics.json) · [Traces](../outputs/real_development_20261215T221935Z_912a75be/controllers.json) |

Earlier exploratory runs synthetic_20261215T221455Z_ba8f033f and real_development_20261215T221649Z_4fe68655 remain on disk. A training-mean sanity control and separate 25-frame check were added after the initial 5-frame check. Both Ridge arms retained their original split, probe, estimator and parameters. The final run source hashes matched the implementation on disk. Predictions, MAEs, exact counts, matched starts and frame accounting were independently recomputed from saved arrays and traces.

### Protocol and measured results

Seed 0 only for this smoke check. No tuning. Outer fold 0 validation was excluded. Train on vol_03, vol_04, vol_06 and vol_07. Validate on vol_08 and vol_10, 27 eligible pairs each. The four training volumes have missing magnification and 20/60/60 DAC steps. The validation volumes have nominal 20,000× and 3,500× respectively and 40/60/60 steps. These conditions confound transfer. The synthetic and real runs use the same start geometry.

Draw 32 starts per volume without replacement. Both offline image arms and the no-image reference use the same 164 of 192 starts with available +Z endpoints, 110 training and 54 validation. The 28 unavailable pairs stay marked in starts.json. This selection excludes the positive Z face. StandardScaler and Ridge with alpha 10 fit training rows only. The target is the negative initial centered position. Single uses absolute features, pair uses a positive-channel log ratio and signed differences after one +Z step. Offline exact prediction rounds to nearest even without clipping.

| Real input | Z MAE | X MAE | Y MAE | Mean L1 | vol_08 L1 | vol_10 L1 | Exact |
|---|---:|---:|---:|---:|---:|---:|---:|
| Training mean | 1.4633 | 1.5848 | 1.5401 | 4.5882 | 4.6899 | 4.4865 | 1/54 |
| Single | 4.1190 | 4.7993 | 2.5803 | 11.4986 | 4.9408 | 18.0564 | 0/54 |
| Pair | 1.5268 | 2.0521 | 2.2943 | 5.8732 | 6.5705 | 5.1758 | 0/54 |

Pair minus single L1 ranges from −12.8805 to +1.6297 across the two volumes. Neither model beats the training mean overall. The two available groups do not support a reliable uncertainty estimate. The single model has 132 inputs including masks for 110 rows. The large raw errors on vol_10 warrant a training-only scale and extrapolation diagnostic. Do not infer the cause from these results.

On synthetic data the pair model recovered 52/54 rounded corrections and single recovered 0/54. The toy optics are sign symmetric. The gap to real performance leaves H2 inconclusive. The comparison also changes representation. H1 and H3–H12 remain untested. No thresholds, feature rankings or conclusions about downstream PPO follow from the smoke runs.

Uncached U+T+F measured 39.19 ms per real frame across 328 extractions. Ten warm disk reads of the first frame averaged 1.16 ms each. Loading took 0.525 s and comparisons 0.014 s in total. Single and pair training took 2.03 and 1.51 ms respectively. Batch prediction on 54 rows took 0.33 and 0.31 ms respectively. These are local CPU timings from one run. The two validation designs had 100% measured validity. That does not establish reliability on other volumes.

### Simulator check

Using evaluate_controller, sample four unfiltered starts from each validation volume. Match these same eight across controllers and budgets, with margin 2. Reset costs one frame. At the budget the adapter explicitly stops. ONNX uses the original all-40 model. Ridge issues a single estimate and moves toward its rounded target in simultaneous increments of at most two per axis. The pair controller subtracts the observed displacement after probing. Neither Ridge variant re-estimates after its correction.

| Budget | Controller | Exact STOP | Wrong STOP | Left area | Truncated | Steps | Fresh frames | Frames on successes |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 5 | ONNX | 0/8 | 8 | 0 | 0 | 5.000 | 5.000 | — |
| 5 | Single | 0/8 | 7 | 1 | 0 | 2.500 | 2.375 | — |
| 5 | Pair | 0/8 | 8 | 0 | 0 | 3.375 | 3.375 | — |
| 25 | ONNX | 5/8 | 3 | 0 | 0 | 16.875 | 16.875 | 18.2 |
| 25 | Single | 0/8 | 7 | 1 | 0 | 2.500 | 2.375 | — |
| 25 | Pair | 0/8 | 8 | 0 | 0 | 3.375 | 3.375 | — |

The final three columns are means. The ONNX model is an in-domain reference. This tiny integration check does not establish a ranking or justify a speed claim. The shorter failed trajectories have no successful-frame average. The official evaluation has not run.

## Reproduction log

PowerShell at the project root. Setup commands were executed once. The existing dataset and environment may be reused. The initial local checkout used the exact Git pin and the bundled Python executable.

```powershell
git clone --revision=95d5048c8623050ba747a8a16940952c23c87350 https://github.com/zzy-kevin/SEM-FASTGym.git external/SEM-FASTGym
$p="$HOME/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe"
& $p -m venv .venv
.\.venv\Scripts\python.exe -m pip install "./external/SEM-FASTGym[test]" scikit-learn PyYAML --disable-pip-version-check
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m pip freeze | Where-Object {$_ -notlike 'sem-fastgym*'} | Set-Content -Encoding ascii requirements.lock
.\.venv\Scripts\python.exe -u external/SEM-FASTGym/scripts/download_dataset.py --keep-zip > .\download.log
```

For future installations use the lock file as shown in README. Verification and smoke commands follow. The direct upstream test in this Cyrillic path has one known OpenCV failure. The archive-based wrapper provides the complete passing check.

```powershell
$env:PYTHONUTF8='1'
$env:PYTHONPATH='src'
$env:SEM_DATA='external/SEM-FASTGym/data/sem_fastgym_v1'
$py='.\.venv\Scripts\python.exe'
& $py external/SEM-FASTGym/scripts/afas_rl_v2.py --self-check
& $py -m pytest -q -rs external/SEM-FASTGym/tests --tb=short
.\scripts\test_upstream.ps1
& $py -m sem_research.feature_research.audit --data $env:SEM_DATA
& $py -m pytest -q -rs --tb=short
& $py -m sem_research.feature_research.smoke
& $py -m sem_research.feature_research.smoke --data $env:SEM_DATA
& $py scripts/verify_smoke.py outputs/synthetic_20261215T221931Z_30c1a82f outputs/real_development_20261215T221935Z_912a75be
git -C external/SEM-FASTGym status --short
```

The verification command checks the recorded final outputs. For new runs substitute both freshly printed directory names. Each run uses a unique UTC timestamp and random suffix.

## Next checkpoint

Stage 2 starts with the pointwise log-power comparison and robust covariance fit. Use controlled synthetic pairs to verify the power constant, gain intercept, rank checks and signs. Then compare pooling order on a common valid frequency mask with training volumes only. Include a small training-only diagnostic for scale shift, retain the no-image reference and isolate representation from probe count. Continue with matched edges and reliability channels. Keep the outer evaluation closed.

## 2026-12-16 · Experiment 1 · One-axis sweeps

The user prioritized visual inspection before further modeling. Run [axes_vol_03_20261215T230635Z_da16f7b4](../outputs/axes_vol_03_20261215T230635Z_da16f7b4/run.json) used the first inner training volume. The 19 real PNGs give three seven-point sweeps sharing the same expert frame. Each scan varies just one centered lattice coordinate from −3 to +3. The other two stay at zero. These are offline sections through an expert setting, unavailable to an online policy. The CSV lookup uses centered coordinates and checks DAC offsets against the manifest. The test compares all 19 decoded frames with upstream GridImages.

- [Z focus](../outputs/axes_vol_03_20261215T230635Z_da16f7b4/Z.png) · [X stigmator](../outputs/axes_vol_03_20261215T230635Z_da16f7b4/X.png) · [Y stigmator](../outputs/axes_vol_03_20261215T230635Z_da16f7b4/Y.png)
- [Raw values for 66 features](../outputs/axes_vol_03_20261215T230635Z_da16f7b4/measurements.csv) · [schema](../outputs/axes_vol_03_20261215T230635Z_da16f7b4/schema.json). All 1,254 unique scalar measurements were valid. Three rows refer to the same center frame. Image display uses a fixed 0–255 grayscale range. Only the displayed positive curves use the expert value as 100%. Features were computed from original 388 × 388 grayscale PNGs. Source images by Zhang et al., SEM-FASTGym v1.0, DOI 10.5281/zenodo.25042491, CC BY 4.0.

U01, U02 and T01 peak at zero along all three sections. U01 at X = −3 and +3 is 25.76% and 25.94% of its expert value. Similar readings can correspond to opposite corrections. T02 peaks at Z = −3, 18.37% above the expert value. These observations describe only vol_03 with the other axes centered. No estimate of generalization or noise variance follows from a single image per setting. The next visual checkpoint is to repeat identical sections on other inner training volumes before selecting a feature. Specimen IDs remain unavailable.

PowerShell from the project root. The plotting library could not persist its optional font cache in the home folder on the first run. The temporary cache location below avoids that warning.

```powershell
$env:PYTHONUTF8='1'
$env:PYTHONPATH='src'
$env:SEM_DATA='external/SEM-FASTGym/data/sem_fastgym_v1'
$env:MPLCONFIGDIR="$env:TEMP/sem-mpl"
$py='.\.venv\Scripts\python.exe'
& $py -m sem_research.feature_research.axis_sweeps --data $env:SEM_DATA --volume vol_03
& $py -m pytest -q -rs --tb=short
```

Final project check passed 41 tests with zero skips, including four added sweep cases. The three plots use matching vertical scales across axes within each measurement panel. All 21 displayed coordinates and 1,386 chart values were checked against the CSV.

## 2026-12-16 · Experiment 1 · Full feature bank, sections and sensitivity

The user requested all 66 current single-frame scalars and a descriptive analysis before Experiment 2. See [measurements and interpretation](feature_sensitivity.md). The notebook, team snapshot and upstream checkout remained unchanged.

- [Feature bank](../outputs/bank_20261215T232454Z_10379140/complete.json) covers all 40 volumes and 25,346 original PNGs with zero skipped. CPU extraction with eight workers took 178.91 seconds. No model was trained. The [database export](../outputs/database_20261215T232756Z_3165ab5a/run.json) contains 1,672,836 valid scalar measurements. The export checked SQLite integrity, foreign keys and parity with the source bank. Private coordinates and IDs remain outside the feature vector.
- [Sensitivity](../outputs/sensitivity_fold0_20261215T232919Z_d8fe5fb1/run.json) uses the 32 training volumes in fold 0, with 21,058 images, 6,336 axis records, 2,112 interaction records and 54,252 sections. The eight held-out volumes were excluded from descriptive analysis. Use this run in place of the earlier incomplete interaction export ending in e3ac23c2. The intermediate attempt ending in d78b1b78 stopped during residual calculation. The corrected run excludes the uncomputed residual from its own sum.
- [Atlas](../outputs/atlas_20261215T233327Z_e00e7a09/index.html) links original images by relative path. The [summary](../outputs/atlas_20261215T233327Z_e00e7a09/sensitivity.png) and [example](../outputs/atlas_20261215T233327Z_e00e7a09/example.png) were visually inspected. Local HTML navigation was blocked in the embedded browser. Static checks covered JavaScript syntax, element references, all image paths and the embedded arrays. Node also exercised the atlas indexing and color functions for 1,389,828 measurements. Browser interaction remains unverified.
- Independent verification used SQLite and a variance identity to check all 66 step, main and pair summaries. It checked the extrema and maximum positions of every section. A separate PIL and OpenCV path verified the local qx and qy contrast signs on 256 raw PNGs. The project suite passed 50 tests with zero skips, including nine new cases.
- U01 peaked uniquely at the expert point in 31 of 32 complete volumes. It peaked at Z = 0 on all 32 central Z sections and on 1,388 of 2,384 Z lines including ties across all stigmator settings. The contrasts of qx across X and qy across Y reverse sign between Z = −1 and +1 in 32 of 32 volumes at the specified near-center coordinates. This observation motivates a probe experiment. It does not measure predicted correction, transfer to new specimens or exact STOP success.

### Reproduction

Run in PowerShell at the project root. Variables below point to the recorded outputs. For a fresh run, substitute the directories printed by each new invocation before calling the dependent commands.

```powershell
$env:PYTHONUTF8='1'
$env:PYTHONPATH='src'
$env:SEM_DATA='external/SEM-FASTGym/data/sem_fastgym_v1'
$py='.\.venv\Scripts\python.exe'
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
& $py -u -m sem_research.feature_research.bank --data $env:SEM_DATA --workers 8
$bank='outputs/bank_20261215T232454Z_10379140'
& $py -u -m sem_research.feature_research.database --bank $bank --data $env:SEM_DATA
& $py -u -m sem_research.feature_research.sensitivity --bank $bank --data $env:SEM_DATA
$db='outputs/database_20261215T232756Z_3165ab5a'
$run='outputs/sensitivity_fold0_20261215T232919Z_d8fe5fb1'
& $py scripts/check_sensitivity.py --db $db --run $run --data $env:SEM_DATA
$env:MPLCONFIGDIR="$env:TEMP/sem-mpl"
& $py scripts/build_atlas.py --bank $bank --run $run --data $env:SEM_DATA
& $py -m pytest -q -rs --tb=short
```

Next checkpoint is Experiment 2 on matched starts with inner validation by volume. Compare initial-only and +Z paired signed correction, including controls, coverage, per-axis error, direction and incremental benefit. Specimen IDs remain unverified. Keep fold 0 evaluation volumes out of selection.
