> Scripts named here (HTML, packaging, runner and check scripts) are not on `main`; they are on branch `features-research`. See [experiments_2x.md](experiments_2x.md).

# Experiment 2.1 · Individual direction information

[Interactive comparison](../outputs/direction_21_20261216_v2/index.html) · [Z](../outputs/direction_21_20261216_v2/Z.png) · [X](../outputs/direction_21_20261216_v2/X.png) · [Y](../outputs/direction_21_20261216_v2/Y.png) · [Summary](../outputs/direction_21_20261216_v2/summary.csv) · [Volume results](../outputs/direction_21_20261216_v2/by_volume.csv) · [Fold results](../outputs/direction_21_20261216_v2/by_fold.csv)

## Findings

Which sign of movement would correct the **initial** offset? In the default comparison a classifier sees either one raw measurement or two raw measurements plus their change after one positive Z step. A separate classifier was fitted for each scalar and control axis. No classifier receives image IDs, coordinates, volumes, DAC steps, magnification or positions of other frames. Results are cross-validated estimates for exploratory feature screening.

Official five folds, Extra Trees, mean of 40 volume accuracies. Each row tracks the same scalar before and after the probe. The listed scalar has the highest two-frame point estimate for that axis.

| Axis | Feature | Initial (%) | Pair (%) | Paired gain in pp [95% interval] | All 66, initial → pair (%) |
|---|---|---:|---:|---:|---:|
| Z | U01 steer_lmin_s2 | 58.77 | 92.73 | +33.96 [30.23, 37.41] | 58.48 → 90.55 |
| X | F03 power_b0_a7 | 55.30 | 65.02 | +9.71 [7.14, 12.15] | 56.87 → 82.62 |
| Y | F03 power_b0_a1 | 54.29 | 64.06 | +9.77 [7.67, 11.76] | 56.31 → 82.95 |

All three two-frame leaders were also first in logistic regression and in both models under the merged-session split. This is a ranking of observed scores. Small gaps between neighbors require further validation. The F03 leaders measure spectral power at 0.025–0.06 cycles/pixel in image sectors 157.5–180° and 22.5–45°, respectively. Sector angles are measured toward increasing image rows, modulo 180°. They do not label physical stigmator axes.

- **Focus.** For U01, Extra Trees reached 92.78% using just the log change and 86.88% using the two raw values. In the combined arm balanced accuracy was 92.25%, up from 52.59% with one image. No single-frame scalar exceeded the majority baseline by even one point for Z in this default comparison.
- **Stigmators.** On a single image qx led X (57.35%) and qy led Y (57.96%) for official Extra Trees. Individual two-frame scores are far below the combined model on these axes. Adding the explicit change channels to the full raw pair raised Extra Trees from 64.89% to 82.62% on X and 64.78% to 82.95% on Y. The changes are deterministic functions of the two measurements. This comparison tests representation at fixed acquisition cost.
- **Transfer.** When entire merged session groups were held out, Extra Trees using all 66 combined signals reached 89.83%, 77.38%, 78.70% for Z, X, Y. For the held-out group of volumes 25–31 it reached 87.23%, 62.55%, 64.73%. The X and Y results warrant checking small feature subsets across acquisition conditions. Specimen identities remain unverified.

## Evaluation details

The source database has 25,346 images. A same-volume join on (Z+1,X,Y) retains 22,442 actual pairs and excludes 2,904 positive-face starts in **both** arms. No boundary images were synthesized. Each axis uses all matched starts except those already at zero on that axis, leaving 19,538 Z and 19,876 X and Y cases. Results do not cover the zero decision, STOP, distance, boundary behavior or success of a controller.

The target is 1 when the initial offset is negative and 0 when positive. A sign classifier can be correct even if the required step exceeds one. Conditioning on probe availability gives a Z prior of 57.99% for an image-free classifier that always predicts the training majority. X and Y priors are 50%. Balanced accuracy averages sensitivity to the two signs within each volume. It is available for all conditions.

All 66 columns are valid in every record. Positive changes use log(max(q1,0)+1e-12) − log(max(q0,0)+1e-12). Signed changes use q1 − q0. Additional diagnostic arms expose just this change or just the two raw measurements. Arms with a redundant difference can change regularization and split choices. Scalers are fitted on training rows only. Each training start has weight one. Evaluation weights each volume equally. Each split tests every volume once. The second protocol holds out groups 1–13, 14–17, 18–24, 25–31 and 32–40 respectively.

Extra Trees uses 32 trees, all input columns eligible per split, depth 10 and a minimum leaf of 40 observations for individual scalars. The high-dimensional all-66 reference uses 64 trees and square-root feature sampling. Logistic regression uses newton-cholesky, default L2 regularization and a limit of 100 iterations. A discarded preliminary attempt with L-BFGS hit an iteration limit on the combined reference. The complete v2 run refitted all arms from scratch using the same solver with convergence warnings treated as errors. No performance-based hyperparameter search was performed.

The shuffled control permutes direction labels within each training volume once per fold and axis, preserving class counts. True test labels remain untouched. Controls share the same permutation across models, arms and features. Intervals use 2,000 paired volume bootstrap draws on out-of-fold predictions, without refitting. They are descriptive and conditional on these splits, with no adjustment for multiple comparisons, correlated sessions or selecting the top row. Volumes across the five folds have been used for exploratory analysis. Validate selection inside training folds before any final comparison. No keep/drop decisions were made.

## Files and reproduction

[Config and source checksums](../outputs/direction_21_20261216_v2/config.json) · [Feature definitions](../outputs/direction_21_20261216_v2/schema.json). Generated runs live in the local ignored outputs directory. Keep the four scripts, both HTML templates and the database for reproduction. Paths below are relative to the project root. Python 3.12.14, scikit-learn 1.10.0, NumPy 2.5.5, CPU. Project baseline commit 8b5151b. The run used 11 workers and took 233 seconds for classifier fitting and prediction. A fresh directory can be substituted for $run.

```powershell
$env:PYTHONPATH='.;src'
$env:PYTHONUTF8='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$py='.\.venv\Scripts\python.exe'
$run='outputs/direction_21_20261216_v2'
& $py -m sem_research.feature_research.direction --db outputs/database_20261215T232756Z_3165ab5a --run $run --workers 11
& $py scripts/report_direction.py $run
& $py scripts/check_direction.py $run
& $py scripts/plot_direction.py $run
& $py -m pytest -q -p no:cacheprovider tests/test_direction.py tests/test_features.py tests/test_sensitivity.py
```

The 720 job archives store predictions indexed into the matched start and probe arrays. Each archive contains scalar indices, protocol, axis, fold and arm names. Prediction dimensions follow feature, representation, model (Extra Trees, logistic), label mode (true, shuffled), held-out observation. Feature index 66 is the joint reference. The image-free majority reference is computed separately. The independent check reconstructs pairs from SQLite, verifies transformations and split memberships, then recomputes 3,264 summary rows from predictions and the majority rule. Fold averages should be weighted by their volume counts when reconstructing the session aggregate.

Source micrographs by Zhang et al., SEM-FASTGym v1.0, DOI 10.5281/zenodo.25042491, CC BY 4.0.
