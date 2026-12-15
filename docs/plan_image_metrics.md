# Image-metrics plan (v4): audit, extend and validate the `sem_agent` feature stack

Status: proposal for team discussion. Written 2026-12-15 against `main` at `e9d7557`.
Related issues: #3 (feature audit), #4 (anisotropy linearity). Inputs reviewed: `AGENT.md`,
`docs/full_history.md`, `docs/upstream_audit.md`, and the team's metric-matrix review
(`sem_metric_matrix_review.md`).

## 1. Where we are

`sem_agent` (CrusadOr) already provides the whole controller pipeline, so this plan does **not**
build infrastructure. What exists:

| Layer (matrix review) | Already in `main` | File |
|---|---|---|
| 1 Image features | `upstream` (steer_lmin_s2, polar_total), `gradient`, `tensor` (lambda_min/max, anisotropy, signed axial cos/sin), `polar` (power by radial band x 8 axial sectors, in cycles/pixel), `contrast` | `sem_agent/features.py` |
| 2 Temporal / action response | append-only memory, absolute / first / previous channels, validity flags; optional `SpectralFit` = `cov_ratio` (signed covariance change xx, xy, yy, log gain, rms, rcond vs first/previous) | `sem_agent/memory.py`, `sem_agent/spectral.py` |
| 3 Supervised estimate | **missing** | - |
| 4 Controller | masked MLP / cross-attention encoder, PPO, joint (Z,X,Y) +-2 actions, original oracle reward, ONNX and hill-climb baselines, matched-start evaluation | `sem_agent/ppo.py`, `encoders.py`, `evaluate.py`, `configs/full_history.json` |

Existing tests already cover `SpectralFit` on analytic periodic Gaussian blur (known xx/xy/yy and
gain recovered, material cancels, noisy pair degraded or rejected): `tests/test_spectral.py`.

## 2. What is missing (our contribution)

1. **A ground-truth audit.** Nobody has yet measured whether each feature predicts the offset
   (dZ, dSx, dSy), with sign, on held-out sessions. Issues #3/#4 ask for exactly this.
2. **Metrics not yet implemented:** `aniso_ang` (E(theta) fit), `aniso_fft` (cos2theta fit of the
   existing polar sectors), `noise` (Immerkaer and above-cutoff spectral plateau), optional
   `edge_w8` (closed-form edge widths per 22.5 degree bin).
3. **Resolution independence.** `polar` and `SpectralFit` are in cycles/pixel (good). `upstream`
   keeps the original pixel bins (6/13/29/63), 7x7 median and sigma-2 Gaussian on purpose, so it
   is not resolution independent; `gradient` is in pixel units. Requirement from the review: each
   extractor returns a fixed-length vector for any image size within a scenario. Decide per group
   (scale with image size, or mark as "upstream-fixed baseline").
4. **Supervised offset estimator** (layer 3) with uncertainty, cross-fitted, as an optional
   feature group or stage, to test hybrid vs pure RL.
5. **The two central experiments** and the focus-metric ablation from the review.
6. **A session-based evaluation split.** `configs/folds_cv5.json` is random over volumes and
   there are only 10 specimens. The archive has no specimen id (README; `AGENT.md` forbids
   inferring it from volume number). The only derivable grouping is acquisition date, 7 sessions:
   vol 1-7, 8-13, 14-15, 16-17, 18-24, 25-31, 32-40. Use **leave-session-out** as a stricter
   proxy and say so wherever it is reported. `split` in the config accepts explicit disjoint lists.

## 3. Metric catalogue, role and status

Status follows the matrix review: keep, experimental, or prioritise testing.

| Metric | Layer | Role | Status | Implemented |
|---|---|---|---|---|
| `steer_lmin_s2` | image | focus + weakest-direction sharpness; upstream baseline | keep | `upstream` |
| `polar_total` | image | focus; upstream baseline | keep | `upstream` |
| `bands` (band energies, centroid) | image | focus, less contrast-sensitive | keep | via `polar` bands; centroid and band ratios are derived columns to add |
| `grad` (gradient energy, Laplacian var, TV) | image | focus; likely redundant | experimental | `gradient` |
| `aniso_st` | image | astigmatism direction from the structure tensor | keep | `tensor` |
| `aniso_ang` | image | same job, E(theta) least-squares fit; compare with `tensor` | experimental | to add |
| `aniso_fft` | image | independent spectral anisotropy (cos2theta fit over polar sectors) | keep | derivable from `polar`; to add |
| `noise` | image | reliability; corrects noise-inflated metrics | keep | to add (`contrast` has std and clipping only) |
| `cov_ratio` | temporal | signed beam-covariance change across a known move: sign of astigmatism, specimen cancellation (approximate) | **prioritise** | `spectral_fit` |
| `edge_w8` | image | per-direction edge widths; independent check | optional | to add last |
| action-response (which parameter, size, direction, resulting change) | temporal | lets the controller interpret responses | keep | position/step bookkeeping in memory; verify the previous action is explicit in the observation |
| `est_offset` + uncertainty | supervised | predicted distance to optimum; a prediction, not a measurement | experiment | to add |
| confidence | derived | validity flags exist; add rms/rcond style reliability for new groups | keep | partially (validity flags) |

Conventions for every new group: register in `GROUPS` with ordered unique `names`, a `signed`
subset (signed vectors stay linear, positive values are logged), and per-value validity flags;
direction is always a 2-vector (b/a, c/a) or (cos2phi, sin2phi) scaled by confidence, never a raw
angle. Anisotropy is **evidence of directional structure, not proof of astigmatism**: specimen
anisotropy (fibres, grain lines) confounds single-image estimates, which is why `cov_ratio`
and differences across known moves are prioritised.

`cov_ratio` caveats to test, not assume: both images must show the same region; the specimen
term cancels only approximately (separate acquisitions, different noise, possible drift, charging);
a comparison with the first frame breaks down when the offset between frames is large; the
controller needs the identity and size of the move to interpret the response.

## 4. Steps

**Step 0 - coordinate and measure baselines (day 1).**
- Run the references already in the repo:
  `python -m sem_agent.evaluate --config configs/full_history.json --starts-per-volume 2 --output outputs/references`
  and a full evaluation of the ONNX agent and `hill_climb` on all 5 folds. Record the numbers.
  Earlier project notes quote 11.5% exact success for a naive Laplacian hill-climb on fold 0; that
  was a separate smoke test, so use the repo's own `hill_climb` baseline for comparisons.
- Agree on the issues (#2 CrusadOr: integer steps; #3/#4 M4rxman: audit): who owns
  `scripts/feature_audit.py`, and that new groups are added through `GROUPS` without changing
  existing column meanings (bump the schema version in `ppo.py` if one changes).
- Write the 7-session map into a config helper (explicit train/val/test lists).

**Step 1 - synthetic tests before any real image (day 1-2).** Extend `tests/` (no dataset needed):
- blur with a known elliptical Gaussian, recover it with each new anisotropy / noise group, also
  with added noise;
- rotating an image by 90 degrees rotates every axial 2-vector by 180 degrees (2 theta); mirroring
  flips the sign of the sin component;
- brightness and contrast scaling invariance where claimed; fixed-length output at two image sizes.
`SpectralFit` already has its analytic blur test; add a registered-image-pair test with drift.

**Step 2 - feature audit with ground truth (day 2-3), `scripts/feature_audit.py` (issue #3).**
Cache all features for the 25,346 images (one npz keyed by volume and lattice index). For every
metric and axis report: monotonicity and peak-to-label offset (is "(0,0,0)" the metric peak?),
leave-session-out R^2 and sign accuracy for the signed and unsigned offset, focus-vs-stigmator
cross-talk, noise sensitivity. Include the focus ablation from the review:

| Experiment | Metrics |
|---|---|
| A | `steer_lmin_s2` |
| B | `polar_total` |
| C | `bands` |
| D | `grad` |
| E | all focus metrics |
| F | best combination |

Plots for at least 3 sessions, including one with strong intrinsic anisotropy. Issue #4: linearity
of the anisotropy vector in (sx, sy) at iz = 0, +-1, +-2, sign flip with focus, and the
one-image / one-probe / two-probe information budget.

**Step 3 - supervised estimator and stop rule (day 3-4).** Ridge or gradient-boosted regression
from the current features (and one or two probe differences) to (dZ, dSx, dSy), with an
uncertainty estimate (e.g. bootstrap or quantile model), cross-fitted so the policy never sees
in-sample predictions, leave-session-out. First as a stand-alone controller (move toward the
estimate, STOP when the estimated distance is small) through `evaluate_controller`. This is the
cheapest way to find the ceiling of the features before spending CPU on PPO.

**Step 4 - the two central experiments (gated by Steps 2-3).** Same seeds, same matched starts,
leave-session-out plus the official fold 0:
1. `cov_ratio` off vs on (existing `spectral` variant against its base; add matching variants for
   new groups).
2. Pure RL vs hybrid (estimated offset and uncertainty appended to the history).
Report exact success, mean steps, failure distance, volume-macro success, with bootstrap
intervals over volumes. Reproduce the upstream reward first; reward changes are later,
one-at-a-time ablations.

## 5. Kill and decision criteria
- If the covariance estimate (`cov_ratio` / `SpectralFit`) does not beat `steer_lmin_s2` on
  leave-session-out R^2 (signed and unsigned offset), stop investing in it and keep the
  oriented-energy features.
- If the stand-alone estimator (Step 3) does not beat the repo's `hill_climb` on fold 0, do not
  start a long PPO run; improve features first.
- If leave-session-out results are far below 5-fold results, report both and prioritise
  session-invariant features over policy changes.
- Drop any group that does not add held-out performance in the ablations (redundancy is expected
  among focus metrics).

## 6. Out of scope for now
Per-image absolute beam-covariance fitting as a primary feature (degenerate without a reference
across a known move); `edge_w8` as a primary feature (noisy at 388x388 uint8); using per-volume
beam fits or DAC/magnification at inference (`AGENT.md` forbids it); DeepFocus-style CNNs and
blind deconvolution; large PPO sweeps (CPU only); changes to `simulator.py`, `gym_env.py` and
`actions.py` (issue #2 is in progress). An LSTM encoder is not currently provided; the repo has a
masked MLP and cross-attention, which cover the history-encoder role in the review.

## 7. Evaluation protocol
- Primary: leave-session-out (7 sessions), declared as a proxy for unseen specimens.
- Secondary: official 5-fold split by volume, for comparison with the paper.
- Boundary: `open_world_margin` 2 and `null`; report both.
- Baselines: ONNX plain47 agent, `hill_climb`, and the `baselines/` methods where needed.
- Independent checks: ground-truth labels, analytic synthetic tests, agreement between
  independently computed anisotropy estimates, label-noise check on the expert optimum.
