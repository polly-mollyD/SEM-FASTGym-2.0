# Which image features help choose a correction direction?

**Experiments 2.2 and 2.3 · 16 December 2026 · SEM-FASTGym · exploratory results**

The most useful compact candidate for a transfer test is **U01_b0_moments**. Keep **b0** as the eight-feature challenger. Keep **U01_b0** to separate the effect of the two spectral moments and **full** as the 66-feature comparison. These choices concern the direction of the first correction. They have yet to demonstrate an advantage over U01 coarse-to-fine search.

The reading package opens at `index.html`. The six-sheet figure collection is `figures/ablation.pdf`. For automated analysis use `agent_handoff.json` for the table inventory, `tables/panels.json` for the inputs and `tables/feature_evidence.csv` for the 66 individual assessments. All paths in this document refer to the results directory. The repository location is `outputs/direction_22_23_20261216`.

## Main comparison

Extra Trees, both frames and explicit change, seed 42. Each row gives the mean percentage of correct directions over 40 volumes. Triples follow Z / X / Y. The joint metric requires all three signs to be right at the same start. It uses the 15,340 starts with three nonzero coordinates. It cannot be computed by multiplying the marginal accuracies.

| Available scalars | Official folds | Joint | Held-out session groups | Joint | Joint on 25–31 held out |
|---|---|---:|---|---:|---:|
| b0 · 8 | 90.11 / 81.67 / 80.92 | 60.75 | 90.12 / 79.14 / 78.40 | 56.47 | 49.33 |
| U01_b0 · 9 | 92.03 / 81.83 / 81.01 | 62.35 | 91.90 / 79.44 / 78.60 | 57.73 | 49.30 |
| U01_b0_moments · 11 | 91.91 / 82.50 / 83.09 | 64.92 | 91.88 / 79.24 / 81.13 | 60.21 | 44.83 |
| U01_b0_Q_moments · 13 | 92.35 / 82.73 / 83.16 | 65.56 | 91.90 / 78.24 / 80.29 | 59.47 | 44.07 |
| full · 66 | 90.55 / 82.62 / 82.95 | 64.25 | 89.83 / 77.38 / 78.70 | 56.56 | 34.44 |

The 13-feature alternative is competitive on the official folds. The 11-feature candidate retains the smaller input dimension and higher observed joint score on session holdout. The joint difference for 11 versus 66 was +0.67 pp [−1.12, +2.34] on official folds and +3.65 pp [+1.45, +5.72] across session groups. The latter interval widens to [−3.10, +10.40] when comparing the 37 panels simultaneously. The data support testing the compact panel. A universal improvement or noninferiority within 1 pp remains unproven.

**The difficult session matters.** When all of volumes 25–31 were held out, full reached 87.23 / 62.55 / 64.73. The 11-feature candidate reached 93.90 / 68.43 / 73.19. Eight b0 powers alone reached 94.15 / 74.83 / 73.59. Even the latter gets all three signs right on fewer than half of eligible starts there. Those seven volumes contribute to the session-group aggregate. They are a stress slice and provide no independent confirmation.

**How to implement the candidate.** Use `steer_lmin_s2`, `power_b0_a0` through `power_b0_a7`, and `cos2`, `sin2` in schema order. The eight b0 values are F03 directional powers in the first radial band [0.025, 0.06) cycles/pixel. The F06 moments cover the retained spectrum. The optional Q pair is `qx`, `qy`. Do not substitute the radial sum `power_b0` for its eight sectors. With 11 scalars, the combined model sees 33 inputs ordered by channel and then schema index. The reduction from 198 inputs does not directly measure extraction cost. The spectrum is still needed.

## Where the predictive information is

| Representation, 11 scalars | Z | X | Y |
|---|---:|---:|---:|
| Initial image | 60.0 | 57.8 | 57.8 |
| Both raw values | 74.5 | 67.9 | 68.3 |
| Explicit change alone | 92.0 | 75.2 | 75.4 |
| Both values and change | 91.9 | 82.5 | 83.1 |

These are official-fold Extra Trees accuracies in percent. The change is deterministic given the two values. Its benefit measures how readily this model uses the comparison. Logistic regression with the same 11 combined scalars reaches 92.2 / 72.0 / 71.4. The gain from combining channels on X and Y depends on the estimator. See `tables/groups.csv` for paired differences to the single-frame arm and the balanced accuracy.

**Family-level attribution.** U contains two base scores, T contains 16 gradient and tensor scalars, F contains 48 spectral scalars. On official folds removing F and refitting costs about 6.0 / 9.0 / 11.1 pp. Removing T from the full model costs about −0.1 / +0.5 / −1.1 pp. Yet T contributes +1.85 / +9.02 / +7.53 pp when averaged over its possible positions in the three-family build-up. This is compatible with T providing information already available through F. The corresponding U contributions are +14.14 / +1.94 / +2.29 and the F contributions are +16.57 / +21.66 / +23.13. Exact Shapley values average all six orders with the training-majority rule for the empty set. They sum to full accuracy minus that rule. These are model- and grouping-dependent values.

## Which features change the answer?

**The b0 sectors work together.** On the official folds the largest loss from removing one scalar was 1.41 pp on Z (steer_lmin_s2), 0.76 pp on X (power_b0_a4) and 0.77 pp on Y (power_b0_a2). The Y interval includes zero. With the same candidate count at each tree split on both sides, the three losses shrink to 0.86, −0.08 and 0.19 pp. The highest-ranked scalar is sensitive to the estimator and the split. Block losses are much larger.

| What was removed or shuffled | Official Z / X / Y, pp | Session Z / X / Y, pp |
|---|---|---|
| Remove eight b0 powers and refit | 7.01 / 6.79 / 6.22 | 5.76 / 6.42 / 6.32 |
| Same deletion, matched split candidate count | 6.46 / 5.95 / 5.64 | 5.29 / 6.88 / 5.88 |
| Jointly shuffle b0 on test data | 18.92 / 14.49 / 14.24 | 19.65 / 11.42 / 12.84 |
| Remove all 11 candidate scalars and refit on 55 | 10.32 / 8.25 / 8.29 | 11.01 / 7.57 / 9.07 |

For b0 removal the marginal 95% session intervals were [4.33, 7.21], [4.93, 7.88] and [5.04, 7.67] pp. Simultaneous lower bounds over the 102 removals were 1.95, 2.00 and 2.77 pp. Removing all 11 candidate scalars clears the stricter +3 pp simultaneous lower bound on every axis in both protocols, with a positive loss in all five folds. This identifies a valuable block. It says nothing about whether every member is necessary.

**Additions to a small baseline.** Using the 2.1 settings on both sides, adding qx to U01 gains 28.11 pp on official X and 27.50 pp on session X. Adding qy gains 31.68 and 31.83 pp on Y. Spectral cos2 and sin2 give similar respective gains of 28.02 and 31.15 pp officially, 27.38 and 30.83 pp by session. For Z even the largest official gain is only 0.74 pp (lambda_min). A cheap per-axis addition could be attractive if spectral powers are unavailable. The pairwise results cannot be added to predict the score of a larger panel.

**How many individual scalars meet the proposed screen?** Extra Trees with both values and change. Require a paired lower 95% bound ≥3 pp and a positive gain on each of five held-out folds. Each cell shows ordinary / simultaneous counts. The session columns apply the proposed merged-group condition. A row failing this screen may have a smaller effect or wide uncertainty.

| Contrast | Official Z | X | Y | Session Z | X | Y |
|---|---:|---:|---:|---:|---:|---:|
| Solo vs training majority, of 66 | 27 / 17 | 25 / 17 | 20 / 16 | 20 / 12 | 19 / 13 | 19 / 16 |
| Added to U01, of 65 | 0 / 0 | 34 / 29 | 32 / 28 | 0 / 0 | 28 / 26 | 29 / 26 |
| Lost when removed from full, of 66 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |

**Stability.** The 11-feature candidate’s session differences to full were positive for every axis at all three tree seeds. The range was +1.83 to +2.85 pp on Z, +0.48 to +1.87 pp on X and +1.24 to +2.42 pp on Y. Official X and Y differences changed sign across seeds. In the session holdout, restricting starts to the central ±2 cube gives 96.1 / 82.8 / 85.5 for 11 versus 95.6 / 82.6 / 85.2 for full. Outside this cube the comparison is 90.8 / 78.2 / 79.8 versus 88.5 / 76.1 / 76.8. The observed benefit is larger away from the center. Zero coordinates remain excluded per axis.

## Two controls that change the interpretation

**Candidate features at a tree split.** In the official combined Z task the 2.1 U01 reference scored 92.73% with 32 trees and all three inputs available at every split. Using the common 64-tree panel settings gave 66.12%. The number of available candidates falls to one when there are three inputs. Restoring all candidates with 64 trees brought accuracy to 92.82%. Using the square-root rule with 32 trees gave 65.77%. The raw gap between the two U01 rows largely reflects this choice. Always match settings for the add-one comparison. U01 alone is a strong Z reference and gives only 51.22% and 51.35% on X and Y in 2.1.

**Training-label controls.** A first shuffle gave 56.16% for the 11-feature candidate on session Y. This prompted a post-hoc check using 32 within-volume training-label shuffles including that first draw. Its mean was 50.08% with a 2.64 pp standard deviation and a range from 44.53% to 56.16%, compared with 81.13% on real labels. On session X the mean was 50.64% versus 79.24%. The original Y draw was the maximum for all three tested panels. The highest shuffled score across the six panel-axis combinations was 57.83%. This sensitivity check on the null control uses a fixed tree seed. Its range describes the draws only.

## Redundancy in recorded measurements

Across 2,145 unordered pairs, 38 had absolute median within-volume Spearman correlation of at least 0.90 on the matched first frames, 16 on the changes and 15 on both. Complete linkage at this threshold gave 59 clusters including six non-singletons. The distance is one minus the smaller absolute median across the two representations. This descriptive clustering uses all volumes. It never sets the inputs inside a training fold.

- `correlations/pairs.csv` compares pooled and within-volume Pearson and Spearman estimates for all raw frames, matched first frames and matched changes. The twelve square matrices contain pooled estimates or medians of signed within-volume estimates. The per-volume data are in `within_volume.csv` under the same directory.
- `correlations/identities.csv` verifies 26 arithmetic relations over every recorded frame. The largest relative L2 residual was 1.09 × 10⁻⁷. For example, tensor trace equals the sum of eigenvalues. Trace and Q determine the directional energies. The 32 F03 cells yield the four radial powers and eight angular shares. This helps explain why single-column losses can be small.
- Algebraic dependence, high rank correlation, and empirical substitutability answer different questions. A derived feature can help a shallow learner. Removing b0 columns leaves the radial sums and other summaries that encode some of that power. A joint permutation preserves relationships within the selected channels but can break identities with other columns. It measures sensitivity to disruption and can produce implausible combinations.

## Selection without using outer test scores to choose a panel

For each protocol and each classifier in the combined arm, hold out one of five outer folds. Rotate the four remaining folds as inner validation groups. Train only on the other three. The two inner fits that exclude the same pair of folds share a model. Score 29 candidate panels of at most 14 scalars and a full fallback. Require inner accuracy on **each** axis to be within the specified margin below the inner full model, or better. Choose the fewest scalars, then the best worst-axis difference, the largest mean and finally the name. Score the chosen set using the outer model trained on all four available folds.

| Extra Trees, margin 1 pp | Outer accuracy Z / X / Y | Z difference to full | X difference | Y difference |
|---|---|---|---|---|
| Official | 91.80 / 82.31 / 82.15 | +1.24 [−0.22, +2.54] | −0.31 [−1.52, +0.86] | −0.79 [−2.36, +0.63] |
| Session groups | 90.08 / 78.02 / 78.33 | +0.25 [−2.30, +2.44] | +0.64 [−0.75, +1.98] | −0.37 [−2.86, +1.91] |

Official folds picked 11, 11, 11, 9 and 11 scalars. Session folds picked 8, 8, 8, 11 and 8. At a 3 pp margin all ten Extra Trees selections used b0. The ablation library and margins were informed by this project’s preliminary results. This nested check tests a rule conditional on that library. It does not turn previously seen data into a fresh trial. `selection/inner_scores.csv`, `choices.csv`, `by_volume.csv` and `summary.csv` in that directory record every choice at 1, 2 and 3 pp for both classifiers. These margins are exploratory tolerances, separate from a proposed +3 pp lower confidence bound for a positive gain.

## Design and verification

**Data.** The immutable SQLite feature database contains 25,346 real frames from 40 volumes and 1,672,836 finite scalar measurements. The analysis uses the same feature schema, database, official split file and +Z pairs as experiment 2.1. `config.json` and `schema.json` preserve source hashes, groups, estimators and transformations. No raw image generation, interpolation or imputation is involved.

**Matched starts.** For each frame look up the real frame at (z+1,x,y) in the same volume. Exclude the 2,904 positive-face starts without that probe from every arm, including the single image. The target is the sign of the correction from the **initial** coordinate. Positive means that the initial coordinate is negative. Exclude a zero only for the axis being scored. This leaves 19,538 Z, 19,876 X and 19,876 Y decisions among 22,442 starts. The majority baseline averages about 58% on Z and 50% on X and Y. A controller already at the probe location would need to account for the displacement. No STOP label or step size is inferred.

**Inputs.** `single` uses q0. `combined` concatenates q0, q1 and the change. `change` uses the change alone. `absolute` concatenates q0 and q1. For `log_ratio` in the schema the change is log(max(q1,0)+ε) − log(max(q0,0)+ε) with ε = 10⁻¹². Other changes use q1 − q0. An ablation removes every channel belonging to the selected scalars. The models have no coordinates, volume IDs, session IDs or frame IDs as predictors. All validity flags are constant and omitted.

**Splits.** The five official folds hold out eight volumes each. The exploratory session protocol holds out volumes 1–13, 14–17, 18–24, 25–31 and 32–40 as five separate groups. Frames and probes from a volume always stay together. Specimen identities remain unverified. An official test volume can have related acquisition conditions in training. Each eligible training row has equal weight. Each test volume contributes equally, even when grid sizes differ.

**Models.** Standardization is fit on the training rows only. We train separate Z, X and Y classifiers. Extra Trees uses 64 trees, maximum depth 10, minimum leaf 40, floor(√p) candidate columns per split, seed 42. The logistic comparison uses Newton–Cholesky, default L2 regularization, maximum 100 iterations and tolerance 10⁻⁶. The combined arm repeats 16 panels with tree seeds 43 and 44. Those seeds measure algorithmic stability on identical data.

**What changes in each contrast.**

| File under `tables/` | Interpretation |
|---|---|
| `groups.csv` | 20 principal and 17 additional panels. A positive `vs_full` means that panel outscored full. `gain_vs_single` compares the current arm and the initial frame for the same panel. |
| `importance.csv` | Remove one of 66 scalars or 36 overlapping blocks and refit. Positive `drop` means full was better. A negative value means the reduced model scored higher. `permutation` holds the trained model fixed and jointly shuffles the block within each test volume, five times. |
| `drop_fixed_k.csv` | For Extra Trees, refit full with the reduced model’s integer candidate count. Standard loss equals the split-budget component plus the fixed-k loss. Subtracting a scalar from 198 inputs changes the count from 14 to 13. This check isolates that change, with model randomness still present. |
| `add_to_U01.csv` | Add each of the 65 other scalars separately. Positive `add_gain` means a gain over U01. Extra Trees uses the 2.1 scalar settings on both sides. `add_default` uses the common panel settings on both sides. |
| `feature_evidence.csv` | One row per scalar, axis, arm and model, with both protocols side by side. `strong_peer` uses the largest minimum similarity across raw and change. `review_redundancy` also requires both ordinary removal intervals strictly inside ±1 pp. These are review flags only. The support flags require a positive simultaneous lower bound in both protocols. |
| `joint_sign.csv`, `axis_macro.csv` | All three signs correct simultaneously on a shared subset, versus the mean of three marginal accuracies. Only the former restricts starts to three nonzero coordinates. |
| `by_volume.csv`, `by_fold.csv` | All 204 named input sets. There are 189 distinct sets after reusing exact aliases. `near` means max absolute coordinate ≤2, `face` means any coordinate at a grid boundary. These two partitions are evaluated separately. |
| `importance_by_volume.csv`, `add_by_volume.csv` | Paired contributions by volume, including each of five test permutations and the matched U01 baseline for additions. |
| `tree_controls.csv`, `seed_stability.csv`, `shuffle_sensitivity.csv` | Split and tree-count controls, three tree seeds, and the post-hoc 32-draw training-label check on session X/Y. |
| `shapley_UTF.csv`, `shapley_by_volume.csv` | Contributions of the three disjoint families, including a volume-level sum check. |
| `feature_sets.csv`, `panels.json` | Canonical aliases, input widths, scalar names, grouping and change transforms. |
| `threshold_screen.csv` | Proposed sensitivity rule evaluated separately for solo versus training majority, addition to U01 and full versus removal. Require a lower 95% bound of at least +3 pp and strictly positive mean differences in all five folds. The session protocol implements the five merged groups. The simultaneous version applies the wider contrast-family band. |
| `counts.npz`, `diagnostics.npz`, `times.csv` | Sufficient counts, controls and observed fit/predict timings. Timings reflect parallel load and exclude extraction, image capture and movement. |

A solo scalar in `importance.csv` comes from 2.1, while a named group uses the common panel settings. Thus U01 as a group and its one constituent as a solo scalar can have different baselines even when the removal results coincide. Fold indices are zero-based. Volumes are numbered 1–40. All gains and losses use percentage points. Near/far and face/interior refer to initial coordinates.

**Uncertainty.** Using seed 2026, resample 40 volumes with replacement 2,000 times, with common weights for the alternatives. `_lo` and `_hi` are the 2.5th and 97.5th percentiles. `_sim_lo` and `_sim_hi` use the 95th percentile of the maximum absolute centered bootstrap deviation across the rows of one contrast family, such as the 102 removals at fixed axis, protocol, arm and model. This gives an approximate simultaneous band for that family. There is no global correction across the entire investigation. The bootstrap conditions on existing out-of-fold predictions without retraining. Shared training data and within-session dependence can increase uncertainty, especially for transfer to new sessions. Positive folds are descriptive. No raw-frame independence, fresh-specimen validation or formal KEEP/DROP decision is implied.

**Checks.** All 37 groups include a training-label shuffle within each training volume. Each group uses the same shuffle for a given split and axis. The other refits use real labels and the shared full model controls. The 2.1 full-model and shuffled accuracies must match in every volume, arm, protocol, axis and model. The replay verifies the SQL pairing independently, reconstructs the primary test indices and tallies from stored predictions, checks the 11,340 distinct primary panel × fold × protocol × axis × arm cells for both classifiers, and checks permutation baselines, addition scores, Shapley sums and all 60 nested selections. See `quickstart.md` for the commands.

## What colleagues can test next

Freeze the feature lists and controller settings before evaluation on new sessions. Compare the 8-, 9-, 11- and 66-feature probes with the colleagues’ U01 coarse-to-fine schedule (2,1) under matched starts, seeds and acquisition budgets. Keep raw U01 direction performance separate from that search algorithm. Charge the initial frame, every probe and any required return move consistently. Evaluate distance at 20 and 50 acquisitions, final-position distance, exact STOP, acquisitions, at-boundary behavior and performance under realistic noise and jitter. Report session 25–31 separately and preserve the distinction between resampled starts and independent sessions. Require a predeclared paired controller gain before claiming a search improvement. This experiment provides no such distance or cost estimate.

Source measurements derived from Zhang et al., SEM-FASTGym v1.0, DOI 10.5281/zenodo.25042491, CC BY 4.0. Changes include scalar extraction, pairing, transformations, statistical analysis, models and figures. The replay contains derived data and code. Raw micrographs are excluded. The original software license is included in LICENSE.
