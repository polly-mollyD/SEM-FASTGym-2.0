# Image-metrics plan (v6): what we implement, how we measure it, how we decide

Status: proposal for team discussion. Updated 2026-12-16 against `main` at `e9d7557`.
Related issues: #3 (feature audit), #4 (anisotropy linearity), #5 (custom reward), #6 (border
crossing). Backlog form (stories, points, sprints): see the agile drafts shared with the team.

Inputs reviewed: `AGENT.md`; `docs/full_history.md`; `docs/upstream_audit.md`; the team metric-matrix
review; the feature-track spec (`AGENTS.md`, hypotheses H1-H12); the delivered research package
`image-metrics/` (66 features, full feature bank, fold-0 sensitivity study, Ridge smoke test); and
`project_context.md`, a summary of the feature owner's working chat (46 messages). Numbers marked
**[chat]** appear only in that summary, not in the delivered repo docs, and are unverified here.

## 1. Where we are

| Piece | State | Where |
|---|---|---|
| Controller pipeline: full-history memory (absolute / first / previous channels, position columns, validity flags), masked MLP and cross-attention encoders, joint +-2 actions, upstream oracle reward, ONNX and `hill_climb` baselines, matched-start evaluation | on `main` | `sem_agent/` |
| Feature groups: `upstream`, `gradient`, `tensor`, `polar` (radial x 8 sectors, cycles/pixel), `contrast`; paired `SpectralFit` (= `cov_ratio`) with analytic blur tests | on `main` | `sem_agent/features.py`, `spectral.py` |
| Research package: 66 of 101 candidate scalars (families U, T, F), registry, masks, cache, 50 tests; feature bank of all 25,346 frames (1,672,836 values, SQLite + CSV); 54,252 two-dimensional sections; fold-0 sensitivity table; atlas | delivered as a zip, not in the repo | `image-metrics/` |
| Missing everywhere: 35 of 101 candidates (E edge family 26, R reliability 5, F07/F08 covariance 4), held-out feature ranking, estimator with uncertainty, probe schedules beyond +Z, leave-session-out evaluation | - | - |

Stages of the feature-track plan: **Stage 1** physical behaviour (maps, sensitivity) is mostly done;
**Stage 2** individual usefulness of each feature is next; **Stage 3** combinations; **Stage 4**
selection and test of a compact and an extended set in the simulator. This plan follows that order.

### Evidence in hand (descriptive; fold-0 training volumes unless stated)
- **U01 `steer_lmin_s2` locates the expert point but is ambiguous.** Unique global maximum at the
  expert point in 31 of 32 volumes; over Z with correct X, Y the maximum is at the expert focus in 32/32
  sweeps, but over all X, Y positions in only 58.2% of Z sweeps (sequential per-axis tuning can fail).
  On vol_03 (19 images, about 5.5% of its 343 positions) it is symmetric: X = -3 and +3 give 25.8% and
  25.9% of the expert value, and about 26% is produced by five different positions, so one value
  cannot say which axis is wrong or which way to turn.
- **Direction lives in interactions, not main effects.** Variance shares (medians over 32 volumes):
  qx Z x X 60.5% vs X main 1.0%; qy Z x Y 60.0%; cos2 Z x X 70.8%; sin2 Z x Y 68.3%; U01 Z 31.1, X 11.8,
  Y 11.2; centroid Z 47.1 but a unique peak at Z = 0 on only 1 of 32 central sweeps.
- **Sign flip:** moving from Z = -1 to Z = +1 reverses the direction in which qx responds to X (and qy
  to Y) in 32/32 volumes, rechecked on 256 raw PNGs. Whether the physical stigmator direction can be read
  from this with one probe is a hypothesis, not yet measured.
- **Why a probe helps (U01, +1 Z move):** start Z = -2: 35.6% -> 62.2% (+74.5%); start Z = +2: 34.2% ->
  20.1% (-41.2%). Equal first-frame sharpness, opposite responses; the relative change needs no
  expert reference image.
- **Laplacian variance is not a sharpness metric:** on vol_03 it peaks at the blurriest image (Z = -3,
  118.4%). Probable cause (untested): high-frequency noise. It stays in the audit because a poor quality
  metric can still be a good position indicator.
- **Smoke test (6 volumes, 110 training rows, 54 validation starts, +Z probe only, one seed):**
  total L1: training mean 4.59, single 11.50, pair 5.87. **[chat]** Direction accuracy on axes that
  needed a change: Z 53.5% -> 79.1%, X 40.0% -> 55.6%, Y 56.5% -> 37.0% (one vs two images); applying
  the rounded prediction moved closer in 13/14, away in 32/31 of 54, exact 0/0, and left the mean distance
  at 5.80 steps against 4.56 for no action. Synthetic data: pair exact on 52/54; real: 0/54. Reading: a
  +Z probe carries real information about focus direction (Z 79.1%, n small); stigmator direction is
  still poor; **do not use this model for control**. Train and validation volumes differ in magnification
  and DAC step (20/60/60 vs 40/60/60), so no ranking or kill decision comes from it.

## 2. Conventions (single source of truth; settle in sprint 1)

- **Band edges follow `main`:** 0.02, 0.06, 0.12, 0.24, 0.45 cycles/pixel, 8 axial sectors modulo pi,
  angle 0 along increasing image columns, positive toward increasing rows (`Polar` in
  `sem_agent/features.py`). The research package v2 uses these edges, sectors centered at kπ/8 and no
  spectral threshold by default. Legacy v1 used (0.025, 0.06, 0.12, 0.22, 0.38), sectors starting at kπ/8
  and a power threshold. Recompute F01–F06 and refit affected models when switching versions.
  T and U values are unchanged. See `docs/controller_24_aligned.md` for the paired rerun.
- **Package layout:** the research package defines `sem_agent.features` as a package while `main` has
  `sem_agent/features.py`. One path, one adapter; existing column meanings never change silently (bump the
  schema version in `ppo.py` if one does).
- **Axes and signs:** order (Z, X, Y); X and Y are the two stigmator components; Qx and Qy are defined
  along pixel axes and their mapping to the physical stigmators is **not yet verified** (check across
  sessions before any claim).
- **Targets:** the correction is the negative of the centered lattice position, in lattice steps. The
  anchor (initial frame vs current frame) is declared per experiment. Per-volume DAC steps differ (Z 8-80,
  stigmator 8-180, magnification 3,500x-40,000x, blank for vol_01-07); results are shown in lattice steps
  and, offline only, in normalised units (story: offset target unit). The policy never reads DAC or
  magnification.
- **Splits:** official track = the 5 volume folds (`configs/folds_cv5.json`), budgets 25 and 50,
  `open_world_margin` 2 and `null`. Transfer proxy = **leave-session-out** over 7 acquisition-date
  sessions (vol 1-7, 8-13, 14-15, 16-17, 18-24, 25-31, 32-40), always labelled a proxy: the archive says
  10 samples but has no sample-to-volume table, so only transfer to new volumes is testable, not to new
  materials. Sessions of two volumes give noisy folds; report per session. **Held-out volumes stay closed
  until feature selection is frozen**; feature selection uses inner validation grouped by volume/session.
- **Seeds:** 0, 1, 2 where practical; paired differences on identical starts; bootstrap over volumes.
- **Data hygiene:** the bank is rebuilt by script or fetched with a recorded hash, not committed; its
  frame index holds private coordinates and is never a model input.

## 3. What we implement

### 3.1 Feature groups (in `GROUPS`, one at a time, schema appended, never reordered)
Each group declares ordered unique names, a `signed` subset (signed vectors stay linear; positives are
logged and made relative), per-value validity flags (measured zero is not missing), and fixed length for
any image size. Directions are 2-vectors, never raw angles.

| Group | Scalars | Definition | Status |
|---|---|---|---|
| `upstream` | steer_lmin_s2 (U01), polar_total (U02) | pinned upstream extractor | on `main`; parity test vs research U01/U02 |
| `gradient` | T01-T03 | mean gradient energy, Laplacian variance, mean isotropic TV | on `main` |
| `tensor` | T04-T06 (+ T07 8 directional energies) | with a = mean gx^2, b = mean gx gy, c = mean gy^2: eigenvalues (min, max), coherence = (lmax - lmin)/(lmax + lmin + eps), Qx = (a - c)/(a + c + eps), Qy = 2b/(a + c + eps); directional energy n'Jn at 8 axial angles | T04-T06 on `main`; T07 in research package |
| `polar` | F01-F06 | windowed, mean-centred Fourier power in 4 bands x 8 sectors (cycles/pixel); angular shares, centroid, high/mid ratio, cos2/sin2 power moments | on `main` (band edges from `main`) |
| `contrast` | std, clipped fraction | | on `main` |
| `cov_ratio` | paired xx, xy, yy, log gain, rms, rcond, valid fraction vs first / previous | robust least squares on log-amplitude differences, factor -2 pi^2 | on `main` (`spectral_fit`); real-pair validation outstanding |
| `noise` (R01-R05 subset) | noise sigma, spectral plateau level, contrast, saturation fraction, valid frequency fraction | Immerkaer 3x3 kernel; above-cutoff plateau | to add after the usefulness table exists |
| `edge_w8` (E01-E05) | median width per normal-angle bin (8), MAD, valid counts, matched-edge width and squared-width change | gradient non-max suppression, closed-form width step/(sqrt(2 pi) peak gradient) per profile, median per bin, min-count mask; matching across frames with registration | optional, last |

Relative information needs no new feature code: `main`'s memory already derives absolute, first-frame
and previous-frame channels and carries the observed relative position, so the effect of a known probe
(for example qx after +1 Z) is available once the group exists. Do **not** add new feature families before
the Stage 2 usefulness table exists (the feature owner's own rule); only tests and reconciliation happen
first.

### 3.2 Offline analysis code (no policy involvement)
- `sem_agent/analysis.py` (name from `AGENT.md` section 9): loaders for bank features and labels as
  separate objects; session map from an explicit config list; per-axis MAE, direction accuracy on
  nonzero targets, exact-after-rounding rate; Ridge (standardised, training-only scaling) and Extra Trees;
  drop-column, permutation and group Shapley.
- `scripts/feature_audit.py` (issue #3): CLI taking the bank path, session map, model set and seeds;
  writes one CSV of per-feature, per-axis, per-session results and a one-page keep/drop table.
- `tests/`: see 5.

### 3.3 Metric definitions used by every table
- Total error E_total = |dZ_pred - dZ| + |dX_pred - dX| + |dY_pred - dY|; per-axis MAE_k = mean |y_pred,k - y_k|.
- Direction accuracy per axis = #{sign(y_pred,k) = sign(y_k)} / #{y_k != 0}; 50% is chance; zero targets reported separately.
- **Usefulness of a feature** = (E_base - E_feature) / E_base x 100%, with E_base the no-image
  training-mean control (reading: +40% substantial, +5% small, 0 none, negative worse than the control).
- Drop-column importance I_j = E(without j) - E(all). Permutation importance I_j = E(j shuffled with its
  masks and linked channels) - E(intact). For groups, remove dependent masks and derived channels and say what was removed.
- Group Shapley over groups: phi_g = sum_{S in G\{g}} |S|!(|G|-|S|-1)!/|G|! [v(S+g) - v(S)], v = negative error
  or success; the empty set is the no-image control. Contributions must sum to v(G) - v(empty). Needs
  all subsets: first over {T, F} (4 runs), extended to {T, F, E} (8 runs) once the E family exists.
- Variance share (sensitivity table): ANOVA-style main and pair shares of a feature's variance on the 7x7x7 grid.

## 4. Experiments (each yields a row of the decision table)

The deliverable is **one table with a decision per feature**: usefulness for Z, X, Y; stability across
volumes and sessions; decision in {KEEP, OPTIONAL, REDUNDANT, UNRELIABLE, DROP, INCONCLUSIVE}. Decision
rules (proposal, fixed before the held-out volumes are opened): KEEP needs a positive lower interval bound
on usefulness in the pooled held-out sessions and in most sessions; UNRELIABLE if usefulness changes sign
across sessions; REDUNDANT if dropping it changes nothing and a correlated feature carries it; INCONCLUSIVE
when intervals include zero.

**E-A. Individual usefulness (Stage 2.1).** Each of the 66 features alone, three representations
(absolute on image 1; relative change after a known move; combined), Ridge and Extra Trees, per-axis error
and direction, leave-session-out and official folds. Training on thousands of positions and up to 32
volumes, not 110 rows from 4 volumes.
**E-B. Probe value (Stage 2.2).** Compare initial only, +Z, -Z, both Z, then probes along the
stigmators; photo-count ladder 1 (initial), 2 (+ one probe), 3 (+Z and -Z), 4 (+Z, +X, +Y), 7 (+-Z, +-X,
+-Y). Offsets relative to the start, matched coverage (starts with the required neighbours inside the
lattice; the +Z-only smoke test lost 28 of 192 starts on the positive Z face), probe cost charged as frames.
**E-C. Drop-column (Stage 2.3 / Stage 3A) and permutation (3B)** on the full set and on each family.
**E-D. Family combinations and Shapley (Stage 3C):** runs empty, U, A-G over T, F, E, plus R as a
reliability add-on outside the Shapley game.
**E-E. Task decomposition:** treat direction, magnitude and stopping as three separate problems (a
classifier per axis for direction, regression for magnitude on correct-direction cases, a STOP
classifier) instead of one three-axis regression doing everything; compare against the joint model.
**E-F. Joint deviations:** Z scans at fixed non-zero (X, Y), e.g. (+1,0), (+2,0), (+3,0), (+2,+2),
(-2,+2); report shifted or multiple maxima (U01 over all X, Y finds the expert focus in only 58.2% of passes).
**E-G. Step-size and magnification effect:** per-volume DAC step vs feature sensitivity per lattice step;
re-run E-A in lattice and normalised units; training-only extrapolation check of volumes outside the
training range (e.g. vol_10).
**E-H. Axis mapping check:** do Qx/Qy follow the physical X/Y stigmators across sessions (rotation or
swap), by regression of the tensor vector on (sx, sy) per volume (issue #4).
**E-I. Why Laplacian variance misbehaves:** correlate with the noise estimate; test the high-frequency-noise hypothesis.
**E-J. Per-volume reporting everywhere:** the +Z probe cut L1 from 18.06 to 5.18 on one volume and raised it
from 4.94 to 6.57 on another **[chat]**; averages hide this.

Then **Stage 4:** build a compact and an extended feature set; test both in the simulator
(`evaluate_controller`, matched starts, budgets 25 and 50, both margins) against the repo's `hill_climb`
and the ONNX agent, with exact STOP success at matched budget as the primary outcome and the success-versus-frames
curve, inference latency and dimensionality reported separately.

## 5. Tests (written before the experiments they protect)
- Synthetic: known elliptical Gaussian blur recovered by each direction / covariance group, with added
  noise (the existing `SpectralFit` test is the template); 90-degree rotation rotates every axial 2-vector
  by 180 degrees, mirroring flips the sin component; brightness and contrast invariance where claimed;
  fixed length at two image sizes; flat, clipped and empty-band images give masks, not NaN.
- Parity: research U01/U02 equal `main`'s `upstream` columns on 50 random frames; band edges identical in both configs (test fails on divergence).
- Leakage: no model-input column equals `frame_id`, iz/ix/iy, dZ/dSx/dSy, DAC or magnification; split
  disjointness; seeded replay; Shapley additivity; anchor arithmetic.
- Real data (marked `real_data`, skipped without data and never counted as a pass): `SpectralFit` validity
  fraction and condition number on real adjacent frames, with drift (phase-correlation shift).

## 6. Decision and kill criteria
- If the covariance estimate (`cov_ratio`) does not beat U01 on leave-session-out R^2 and sign accuracy,
  stop investing in it and keep the oriented-energy features.
- If a one-probe estimator does not beat the repo's `hill_climb` on fold 0, do not start a long PPO run.
- If leave-session-out results are far below official-fold results, report both and favour session-invariant features.
- No feature is dropped on individual ranking alone: two weak features can work together (blur size plus
  blur direction), hence E-C and E-D before Stage 4.
- Smoke-test numbers count toward no criterion.

## 7. Out of scope for now
New feature families before the usefulness table; PPO with new features; absolute per-image beam-covariance
fitting as a primary feature; per-volume beam fits, DAC or magnification at inference (`AGENT.md`);
DeepFocus-style CNNs and blind deconvolution; large PPO sweeps (CPU only); changes to `simulator.py`,
`gym_env.py`, `actions.py`. Reward (#5): reproduce the upstream oracle reward first; named variants after;
awaiting the author's intent. Border behaviour (#6): awaiting the organisers' evaluation rule.

## 8. Open questions for the team
1. Package layout and where the bank lives (owners: trainer and feature-track owners).
2. Is Qx/Qy aligned with the physical stigmators on every session?
3. What exactly should #5 change in the reward? What does #6 need beyond the margin?
4. Does `onnx_all40` count as an in-domain reference only? (Yes, trained on all 40 volumes; compare held-out numbers only with fold-specific models.)
5. Who owns which story in sprint 1?
