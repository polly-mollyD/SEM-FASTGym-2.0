# Image-metrics plan (v7): what we implement, how we measure it, how we decide

Status: proposal for team discussion. Updated 2026-12-16 after an adversarial review of v6 (ten attack
reports, paired closed-loop tests). Findings are measured on the 40 recorded volumes; numbers are the
reviewers' own computations unless a script is named.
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
| Research package: 66 of 101 candidate scalars (families U, T, F), registry, masks, cache; feature bank of all 25,346 frames (SQLite + CSV, built with the research band edges, so only the F group needs recomputing); fold-0 sensitivity table; atlas. Whole suite: 92 tests pass (6 need the dataset) | merged into this branch | `src/sem_research/` |
| Missing everywhere: 35 of 101 candidates (E edge family 26, R reliability 5, F07/F08 covariance 4), held-out feature ranking, estimator with uncertainty, probe schedules beyond +Z, merged-group and leave-one-setting-out evaluation | - | - |

Stages of the feature-track plan: **Stage 1** physical behaviour (maps, sensitivity) is mostly done;
**Stage 2** individual usefulness of each feature is next; **Stage 3** combinations; **Stage 4**
selection and test of a compact and an extended set in the simulator. This plan follows that order.

### Evidence in hand (adversarial review, all 40 volumes unless stated)
Wording matters: the claims below replace the fold-0 statements of v6, several of which did not survive.
- **U01 `steer_lmin_s2` is a good local peak, not a global one.** Its maximum is at the expert point in 39 of
  40 volumes and in all 40 central Z sweeps. It is the maximum of its 3x3x3 neighbourhood in 97.5% of volumes
  [92.5, 100]. The Z-sweep hit rate at off-centre stigmator offsets depends on the lattice (grid 7/9/11: 79/55/
  43%) and falls with the offset because the best focus shifts by about one step (focus-stigmation coupling).
  The v6 statements "58.2%" as a single number and "26% at five positions" are retired.
- **Direction is in changes, not in a single frame.** One frame gives no sign of Z (49.7% [46.5, 53.1],
  shuffled 50.5%) and about 55% for X and Y. A known previous move lifts X/Y to 75-77%; a +Z probe gives
  Z/X/Y 89.9 / 78.3 / 82.0% (leave-session-out, gradient boosting, coverage 88.5%). The qx/qy interaction shares
  (60-70%) are real but are a by-product of symmetry, not evidence of direction.
- **Sign flip:** the response of qx to X reverses between Z = -1 and Z = +1 in 40/40 volumes at the centre
  (about 89% of cells off-centre), with one sign convention across sessions. The mapping of Qx/Qy to the
  physical stigmators is a reflected linear map that rotates per session (angle matches the beam-fit phi, median
  difference 1.2 degrees) and is only usable with per-session calibration.
- **Probe response of U01:** a +1 Z move increases U01 in 40/40 volumes when Z is below the optimum; the
  magnitude varies from +5% to +293%.
- **Laplacian variance** (T02) peaks at the expert Z in 70% of sweeps (extreme blur: 25%); smoothed and
  noise-subtracted versions reach 88-95%. v6's "not a sharpness metric" (from one volume) is retired.
- **Noise group:** useful only relative to a probe (sign AUC 0.938 -> 0.957, +0.020 [+0.005, +0.036]; |dZ| R^2
  +0.075 [+0.025, +0.138]); absolute noise features do not transfer across sessions.
- **`SpectralFit` (`cov_ratio`):** the algebra and sign convention are correct on synthetic and strongly
  blurred real frames, but on 4,800 real adjacent pairs the trace points toward focus only 28-37% of the time
  and the astigmatic part is at chance. It is not a usable direction feature; do not invest further.
- **Smoke test:** its failure came from Ridge alpha 10, four same-session training volumes and domain shift,
  not from the features. Refit on all 40 volumes, pair features cut L1 by 1.2-2.3 against the zero baseline
  (leave-session-out, a stricter-than-official split, about 35-40% below zero); single-frame features add nothing; shuffled controls add nothing.
  The first-draft figure "hill-climb 11.5%" does not reproduce and is retired.
- **Closed-loop baselines (all 40 volumes, 64 starts each, open-world margin 2, budget 50):** repo `hill_climb`
  (variance metric) 41.1% exact [33.7, 48.9]; the same search with metric U01 63%; **U01 coarse-to-fine (step 2
  then 1) 82-83% exact, final distance about 0.4-0.5, about 40 acquisitions: the bar to beat.** A one-probe
  direction controller (about 12.5 acquisitions) reaches distance 2.87 (6.7% exact): it beats doing nothing
  (-3.24 [-3.82, -2.63]) and ties `hill_climb`, but is worse than U01 ascent. Hybrids (probe steps then ascent)
  are cheaper (25-30 acquisitions) and better at 20 acquisitions, but at 50 acquisitions are worse than
  coarse-to-fine (+0.55 [+0.33, +0.79] distance), degrade under added noise, and are clearly worse on the session
  of volumes 25-31. Previous-move-as-probe controllers do not beat coarse-to-fine at 20 or 50 acquisitions.

## 2. Conventions (single source of truth; settle in sprint 1)

- **Band edges follow `main`:** 0.02, 0.06, 0.12, 0.24, 0.45 cycles/pixel, 8 axial sectors modulo pi,
  angle 0 along increasing image columns, positive toward increasing rows (`Polar` in
  `sem_agent/features.py`). Research Polar v2 (the default) uses these edges, sectors centred at k*pi/8 and no
  spectral threshold, and matches `main` bin for bin (`tests/test_polar_alignment.py`). Legacy v1 used
  (0.025, 0.06, 0.12, 0.22, 0.38), sectors starting at k*pi/8 and a power threshold. Feature banks built
  before this change hold v1 F columns: recompute F01-F06 and refit affected models. T and U values are
  unchanged. See `docs/controller_24_aligned.md` for the paired rerun. Every table states the edges it used.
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
- **Splits:** primary = the official 5 folds (`configs/folds_cv5.json`) with per-volume paired means and a
  volume bootstrap (B = 2000, 95% intervals). Secondary = five merged groups (vol 1-13, 14-17, 18-24, 25-31,
  32-40; the 7-session and 2-volume folds are too small). Robustness = leave-one-setting-out, grouped by grid,
  Z step and magnification. There is no specimen identifier anywhere in the archive and image clustering cannot
  recover one, so session is **not** a specimen proxy; say "held-out volumes, same instrument, settings partly
  shared with training". Measured optimism of the official folds: direction accuracy 0.904 official vs 0.872
  merged groups (drop 0.032 [0.013, 0.053]) vs 0.891 leave-one-setting-out. **Held-out volumes stay closed until
  feature selection is frozen** (section 6); selection uses nested cross-fitting (outer = merged group, inner =
  volume-grouped).
- **Seeds:** 0, 1, 2; closed-loop runs use at least 32 (preferably 64) starts per volume; paired differences
  on identical starts; bootstrap over volumes (and seeds).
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

The deliverable is **one table with a decision per feature**: usefulness for Z, X, Y; stability across volumes
and merged groups; decision in {KEEP, OPTIONAL, REDUNDANT, UNRELIABLE, DROP, INCONCLUSIVE}. Rules below were
agreed by the team on 2026-12-16 and are **frozen before the 66-feature comparison**; they are applied on
validation data, and independent evaluation is reserved for the selected finalists. Intervals are adjusted for
the number of feature comparisons (state the method).

| Decision | Rule |
|---|---|
| KEEP | pooled gain lower 95% bound >= +3 pp, positive in at least 4 of 5 merged groups, and the remaining group investigated; any group with substantial degradation blocks unconditional selection |
| OPTIONAL | lower bound positive but below +3 pp, or a measurable gain in acquisition efficiency or robustness |
| BEATS U01 | paired per-volume L1 gain >= 10% with lower bound > 0 and sign accuracy up >= 5 pp; baseline = U01 plus the same probe |
| REDUNDANT | < 1% change on drop-column and Spearman >= 0.9 with a kept feature |
| DROP | consistently negligible or negative contribution with sufficiently narrow intervals |
| INCONCLUSIVE | interval wider than 10 pp (accuracy metrics) |
| UNRELIABLE | gain changes sign across merged groups |

Challenging the closed-loop bar (**U01 coarse-to-fine**) has two independent routes:
- *Accuracy:* >= 10% paired reduction in mean L1 distance with the 95% interval excluding zero, at 20 and at 50
  acquisitions, and no meaningful loss of exact STOP success.
- *Efficiency:* >= 20% fewer acquisitions with statistically demonstrated non-inferiority in exact STOP success
  (margin 3 pp, paired intervals). The current hybrid (80% at about 25 acquisitions vs 82% at 40) needs a
  paired interval before it counts.
Closed-loop runs use at least 32 starts per volume, three seeds, and report the merged groups.

**E-A. Individual usefulness (Stage 2.1).** Each of the 66 features alone, three representations
(absolute on image 1; relative change after a known move; combined), Ridge and Extra Trees, per-axis error
and direction, official folds, merged groups and leave-one-setting-out. Training on thousands of positions and up to 32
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
(-2,+2); report shifted or multiple maxima (the hit rate depends on the lattice and the offset; see Evidence).
**E-G. Step-size and magnification effect:** per-volume DAC step vs feature sensitivity per lattice step;
re-run E-A in lattice and normalised units; training-only extrapolation check of volumes outside the
training range (e.g. vol_10).
**E-H. Axis mapping check:** do Qx/Qy follow the physical X/Y stigmators across sessions (rotation or
swap), by regression of the tensor vector on (sx, sy) per volume (issue #4).
**E-I. Laplacian variance and noise:** the smoothed / noise-subtracted versions peak at the expert more often (88-95% vs 70%); test the probe-relative noise features on all five folds.
**E-K. One-probe estimator with uncertainty:** quantile regression (0.1/0.5/0.9) or grouped bootstrap per axis; the 80% interval must cover 70-90%; nested cross-fitting; evaluate on official folds, merged groups and leave-one-setting-out; direction only until a closed-loop test shows control gain (issues on the estimator).
**E-L. Applied action as observation:** add the applied (dz, dx, dy) and probe identity to the observation (touches `sem_agent`, needs the trainer's agreement) and test whether a masked MLP then recovers direction.
**E-J. Per-volume reporting everywhere:** averages hide volume-level reversals (for example probe controllers are worse on volumes 25-31).

Then **Stage 4:** build a compact and an extended feature set; test both in the simulator
(`evaluate_controller`, matched starts, budgets 25 and 50, both margins) against the repo's `hill_climb`
the ONNX agent and **U01 coarse-to-fine**, with exact STOP success at matched budget as the primary outcome and the success-versus-frames
curve, inference latency and dimensionality reported separately.

## 5. Tests (written before the experiments they protect)
- Synthetic: known elliptical Gaussian blur recovered by each direction / covariance group, with added
  noise (the existing `SpectralFit` test is the template); 90-degree rotation rotates every axial 2-vector
  by 180 degrees, mirroring flips the sin component; brightness and contrast invariance where claimed;
  fixed length at two image sizes; flat, clipped and empty-band images give masks, not NaN.
- Parity (issue #13): research U01/U02 equal `main`'s `upstream` columns on 50 random frames (they agree to float32 noise today); T-group columns agree within 1%; band edges identical in both configs and the sector convention (edge-aligned vs centred) and noise-floor mask pinned or documented; the test fails on divergence. No such test exists yet.
- Leakage: no model-input column equals `frame_id`, iz/ix/iy, dZ/dSx/dSy, DAC or magnification; split
  disjointness; seeded replay; Shapley additivity; anchor arithmetic.
- Real data (marked `real_data`, skipped without data and never counted as a pass): `SpectralFit` validity
  fraction and condition number on real adjacent frames, with drift (phase-correlation shift).

## 6. Decision and kill criteria
- **Kill 1 (restated):** a probe-difference feature or the covariance estimate must beat **U01 plus the same
  probe** (not U01 alone, which has no direction information in one frame) on direction accuracy and L1; if it
  does not, keep the oriented-energy / tensor features and stop investing in it. `cov_ratio` has already failed
  the real-pair check (Evidence) and is closed unless the fixed-band log-amplitude variant (addendum) passes.
- **Kill 2:** compute official folds, merged groups and leave-one-setting-out for every claim; if the merged
  or leave-one-setting-out results are far below official, report both and favour setting-invariant features.
- **Kill 3 (restated):** a one-probe estimator or hybrid is not taken into PPO unless it beats the reconciled
  closed-loop bar, U01 coarse-to-fine, by the accuracy or efficiency rule in section 4. `hill_climb` is a
  weak reference (41% exact), not the bar.
- **Freeze step:** the selected feature set, thresholds, estimator settings and seeds are written down and
  committed before the held-out volumes are opened for Stage 4.
- No feature is dropped on individual ranking alone: two weak features can work together, hence E-C and E-D.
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
6. Does the organisers' data include a sample-to-volume map? Without it nothing can be claimed about unseen materials.
7. May the observation carry the applied move (dz, dx, dy) and a probe id (E-L)? It touches `sem_agent`.
8. Session of volumes 25-31: learned controllers are clearly worse than U01 coarse-to-fine there. Is anything different about that session (hardware, magnification, specimen)?
9. Issue #5 asks for a configurable reward; issue #6 proposes blocking border crossings with a message and a training penalty. Both are compatible with the plan as long as the upstream reward is reproduced first and the evaluation rule for borders is confirmed.
