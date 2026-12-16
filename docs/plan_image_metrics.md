# Image-metrics plan (v5): audit, extend and validate the feature stack

Status: proposal for team discussion. Updated 2026-12-16 against `main` at `e9d7557`.
Related issues: #3 (feature audit), #4 (anisotropy linearity), #5 (custom reward), #6 (border
crossing). Inputs reviewed: `AGENT.md`, `docs/full_history.md`, `docs/upstream_audit.md`, the team
metric-matrix review, the feature-track spec (`AGENTS.md`, hypotheses H1-H12) and the feature
research package delivered as `image-metrics/` (66 features, full feature bank, fold-0 sensitivity
study, Ridge smoke test).

## 1. Where we are

Two implementations already exist. This plan builds infrastructure for neither; it decides what to
measure next and how to judge it.

| Piece | State | Where |
|---|---|---|
| Controller pipeline (full-history memory, masked MLP / cross-attention, joint +-2 actions, upstream reward, ONNX and hill-climb baselines, matched-start evaluation) | on `main` | `sem_agent/` (CrusadOr) |
| Feature groups on `main`: `upstream`, `gradient`, `tensor` (signed axial pair), `polar` (radial x 8 axial sectors, cycles/pixel), `contrast`; paired covariance fit `SpectralFit` (= `cov_ratio`) with analytic blur tests | on `main` | `sem_agent/features.py`, `spectral.py`, `tests/test_spectral.py` |
| Feature research package: 66 scalars (U01-U02, T01-T07, F01-F06), registry, validity masks, content cache, tests (41-50 pass, no skips); **feature bank for all 25,346 frames** in SQLite and CSV (extraction 179 s on 8 CPU workers); fold-0 sensitivity analysis and atlas; small Ridge smoke test | delivered as a zip, **not in the repo** | `image-metrics/` (feature-track owner) |
| Not yet done anywhere | pairwise covariance fit in the research package (their Stage 2), edge features, reliability group, importance analysis, any feature selection, estimator with uncertainty, leave-session-out evaluation | - | - |

### Evidence already in hand (fold-0 training volumes, descriptive only)
- Sharpness U01 has a unique global peak at the expert point in 31 of 32 volumes and peaks at
  Z = 0 on 32/32 central Z sweeps, but only on 58% of Z sweeps once the stigmators are off center
  (focus and stigmation are coupled).
- The signed tensor contrasts (qx across X, qy across Y) reverse sign between Z = -1 and Z = +1 in
  32/32 volumes (checked independently on 256 raw PNGs). The X main effect of qx is about 1% of its
  variance while the Z x X interaction is about 60%: a stigmator sign is readable only at a known
  focus, so a controlled focus probe is justified. This supports the `cov_ratio` / probe design but
  is an offline contrast with four known positions, not a measure of controller accuracy.
- Spectral centroid has the largest Z main effect (47%) yet peaks at Z = 0 on 1 of 32 sweeps:
  strong sensitivity is not the same as a usable peak.
- Smoke test (4 training, 2 validation volumes, 164 matched starts, +Z probe): neither Ridge arm
  beat the training-mean control (mean L1: training mean 4.59, single 11.50, pair 5.87), and the controller
  check scored 0/8 for both. **Uninformative, not negative:** train and validation volumes differ in
  magnification and DAC step (20/60/60 vs 40/60/60), only 6 volumes, one seed, 110 training rows for
  132 inputs. Do not change decisions because of it.

## 2. What is missing (our contribution)

1. **Held-out predictive audit on the existing bank:** leave-session-out R^2, sign accuracy,
   per-axis errors, cross-talk. The delivered study is sensitivity (variance shares, peak
   locations), not prediction.
2. **Per-volume linearity of the anisotropy vector in (sx, sy)** at iz = 0, +-1, +-2: R^2, gain,
   rotation, valid range (issue #4). Only the sign reversal has been measured so far.
3. **Metrics not yet implemented anywhere:** `noise` (Immerkaer, above-cutoff spectral plateau),
   edge widths (optional), pairwise covariance fit validated on real adjacent frames.
4. **Offset-target normalisation across volumes.** Step sizes differ per volume (Z 8-80, stigmator
   8-180 DAC per `volumes.csv`) and magnification is blank for vol_01-07, so one lattice step is not the same physical
   change everywhere. Decide how targets and errors are reported and whether a training-only per-axis
   scale is allowed (the policy must not read DAC or magnification at inference, per `AGENT.md`).
5. **Supervised estimator with uncertainty**, cross-fitted, then a stand-alone stop rule.
6. **The two central experiments** (`cov_ratio` on/off, pure RL vs hybrid) and the focus ablation.
7. **A session-based evaluation split** (below) next to the official folds.

## 3. Conventions to settle first (single source of truth)

- **Band edges follow `main`:** radial edges 0.02, 0.06, 0.12, 0.24, 0.45 cycles/pixel, 8 axial
  sectors modulo pi, angle 0 along increasing columns, positive toward increasing rows
  (`Polar` in `sem_agent/features.py`). The research package's defaults (0.025, 0.06, 0.12, 0.22,
  0.38) must be changed to these, or its F-group recomputed with them (cheap: one FFT per frame;
  the T-group and U values are unaffected). Report which edges every table used.
- **Package layout:** the research package defines `sem_agent.features` as a package while `main`
  has `sem_agent/features.py`, and both install a top-level `sem_agent`. Agree one path before any
  merge: port blocks into `GROUPS` on `main`, or migrate `features.py` into a package with an adapter
  that keeps current imports and the config schema (`{"name": ...}` groups). Never ship both.
  Existing column meanings must not change silently (bump the schema version in `ppo.py` if one does).
- **Splits.** Official track: the 5 volume folds in `configs/folds_cv5.json`, budgets 25 and 50,
  `open_world_margin` 2 and `null`. Transfer proxy: **leave-session-out** over the 7 acquisition-date
  sessions (vol 1-7, 8-13, 14-15, 16-17, 18-24, 25-31, 32-40, from `volumes.csv`). No specimen IDs
  exist and none may be inferred from volume numbers, so call this a proxy, not leave-specimen-out.
  A session may contain several specimens and a specimen may span sessions.
- **Data hygiene:** the delivered folder is 84 MB (SQLite, CSVs, plots). Keep it out of git; agree
  where the bank lives and publish only schema, scripts and summary tables. The bank holds
  private coordinates in its frame index; model inputs must never read them.

## 4. Metric catalogue, role and status

| Metric | Layer | Role | Status | Implemented |
|---|---|---|---|---|
| `steer_lmin_s2`, `polar_total` | image | focus, weakest-direction sharpness; upstream baseline | keep | U01-U02 / `upstream` |
| `bands` (band energies, centroid, ratios) | image | focus, contrast-robust | keep, test centroid critically | F01-F05 (research) / `polar` (main) |
| `grad` (gradient energy, Laplacian var, TV) | image | focus; likely redundant | experimental | T01-T03 / `gradient` |
| `aniso_st` | image | astigmatism direction from the structure tensor | keep | T04-T06 / `tensor` |
| `aniso_ang` | image | directional energies at 8 axial angles; compare with tensor | experimental | T07 |
| `aniso_fft` | image | spectral anisotropy (cos 2theta / sin 2theta moments) | keep | F06 |
| `noise` | image | reliability, noise-inflated metrics | keep | **to add** (research package only has a fixed noise mask inside F) |
| `cov_ratio` | temporal | signed covariance change across a known move: sign of astigmatism, approximate specimen cancellation | **prioritise** | `SpectralFit` on `main`; not yet in research package |
| `edge_w8` | image | per-direction edge widths, independent check | optional | **to add last** |
| action-response record (which axis, size, direction, resulting change) | temporal | lets the controller interpret responses | keep | position bookkeeping in memory; verify the previous action is explicit |
| `est_offset` + uncertainty | supervised | predicted distance to optimum; a prediction, not a measurement | experiment | **to add** |

Conventions for every group: ordered unique names, a `signed` subset (signed vectors stay linear,
positives are logged and made relative), per-value validity flags, direction as a 2-vector never a
raw angle. Anisotropy is evidence of directional structure, not proof of astigmatism (fibres, grain
lines confound single images), which is why differences across known moves are prioritised.
`cov_ratio` caveats to test: same region, approximate cancellation (separate acquisitions, noise,
drift), the first-frame reference degrades when frames are far apart, and the controller needs the
move identity and size.

## 5. Steps

**Step 0 - coordinate, baselines (day 1).**
- Decide package layout and band edges (section 3); decide where the bank lives.
- Run the repo's references: `python -m sem_agent.evaluate --config configs/full_history.json
  --starts-per-volume 2 --output outputs/references`, then full ONNX and `hill_climb` evaluation on
  all 5 folds. The "11.5%" figure from earlier notes came from a separate smoke test; do not compare to it.
- Ask on #5 what the custom reward should change (the issue body is empty) and on #6 which border
  behaviour the organisers' evaluation allows. Reward work follows reproducing the upstream reward.

**Step 1 - tests before real data (day 1-2).** Synthetic checks (no dataset): known elliptical blur
recovered by each anisotropy / noise group, with added noise; rotating an image by 90 degrees
rotates every axial 2-vector by 180 degrees, mirroring flips the sin component; brightness/contrast
invariance where claimed; fixed-length output at two image sizes. The research package already tests
tensor identities, rotations and controlled blur; reuse them. Add a real-pair check of `SpectralFit`
validity fraction and condition number on adjacent frames with drift.

**Step 2 - held-out audit on the existing bank (day 2-3), `scripts/feature_audit.py` (issue #3).**
Do not recompute the 25,346 frames; read the bank and, if needed, recompute only the F-group with
main's band edges. Per metric and axis report: peak-to-label offset (is the expert point the metric
peak, i.e. label noise), leave-session-out and official-fold R^2 and sign accuracy for signed and
unsigned offset, focus-vs-stigmator cross-talk, noise sensitivity, validity rate. Focus ablation
A-F from the metric-matrix review (A `steer_lmin_s2`, B `polar_total`, C bands, D gradient, E all focus
metrics, F best combination). Output a ranked table, plots for at least 3 sessions including one with
strong intrinsic anisotropy, and a **recommended observation set of 10-20 numbers** with the
baselines beside it. Issue #4 part: per-volume linearity table (R^2, gain, rotation) at iz = 0,
+-1, +-2; sign flip with focus (already 32/32 offline); consistency across sessions and where it
breaks; the one-, two- and three-image budget; an offline-only comparison with the shipped
`oob_beam_fits_v1.json` (diagnostic only, never a policy input) and with MAPFoSt.

**Step 3 - estimator and stop rule (day 3-4).** Ridge / gradient-boosted regression from the current
features and one or two probe differences to (dZ, dSx, dSy), leave-session-out, with uncertainty
(bootstrap or quantile) and cross-fitting so the policy never sees in-sample predictions. Target
convention declared (initial-frame anchor vs current-frame anchor) and reported in lattice steps and
in per-volume normalised units (section 2, item 4). Matched coverage with +-Z probes, since the
smoke test lost 28 of 192 starts by requiring +Z. Stand-alone controller through
`evaluate_controller` (move toward the estimate, STOP when the estimated distance is small).

**Step 4 - central experiments (gated by Steps 2-3).** Same seeds and matched starts, leave-session-out
plus the official fold 0:
1. `cov_ratio` off vs on (existing `spectral` variant and a matching variant per new group);
2. pure RL vs hybrid (estimated offset and uncertainty appended to the history).
Map to the feature-track hypotheses: H1/H2 relative encoding and probes, H3/H5 direction, H8 pooling
order, H9 physical estimate, H11 pruning, H12 probe count. Primary outcomes are fixed before opening
final test volumes. Report exact success, mean official steps, genuine frames, failure distance,
macro-by-volume success, with bootstrap intervals over volumes.

**Reward (#5).** Reproduce the upstream oracle reward first. Candidate changes afterwards, one at a
time at reduced budget: distance weighting by physical effect per axis, step penalty, STOP shaping
from the estimator. Hypotheses, not findings.

## 6. Kill and decision criteria
- If the covariance estimate (`cov_ratio`) does not beat `steer_lmin_s2` on leave-session-out R^2
  (signed and unsigned), stop investing in it and keep the oriented-energy features.
- If the Step 3 estimator does not beat the repo's `hill_climb` on fold 0, do not start a long PPO run.
- If leave-session-out results are far below official-fold results, report both and favour
  session-invariant features.
- Drop any group that adds nothing on held-out data in the ablations.
- The smoke-test numbers do not count toward any criterion (different magnification/step, tiny, one seed).

## 7. Out of scope for now
Absolute per-image beam-covariance fitting as a primary feature; edge widths as a primary feature
(noisy at 388x388 uint8); per-volume beam fits, DAC or magnification at inference; DeepFocus-style
CNNs and blind deconvolution; large PPO sweeps (CPU only); changes to `simulator.py`, `gym_env.py`,
`actions.py` (issues #2 and #6). The repo has a masked MLP and cross-attention history encoder, no LSTM.

## 8. Evaluation protocol
- Primary comparability: official 5 folds. Transfer proxy: leave-session-out (7 sessions).
- `open_world_margin` 2 and `null`, budgets 25 and 50, reported separately, never pooled.
- Baselines: ONNX plain47 (in-domain reference, trained on all 40 volumes), `hill_climb`, and
  `baselines/` where needed.
- Independent checks: ground-truth labels, analytic synthetic tests, agreement between independently
  computed anisotropy estimates, expert-optimum label check.
- Every run records config, schema, split and start hashes, seeds, and costs (extraction, training,
  inference); missing results are left blank, not filled.
