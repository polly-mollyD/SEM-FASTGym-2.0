# SEM-FASTGym 2.4 | Closed-loop feature comparison

**16 December 2026 · Recommendation to the team**

Keep U01 coarse-to-fine (2,1) as the reference for a 50-acquisition episode. If a learned estimator is required, prioritize the 11-feature panel. It improved on the same controller using 66 inputs in the official, session and setting splits. None of the tested learned policies cleared the final-distance gate against coarse-to-fine. The best application of the probe in this study is early positioning when the budget is tight. The advantage depends on which position counts.

This is an independent reconstruction using the local project at base commit 8b5151b, the direction briefing and addendum through section 8, and the supplied messages summarizing sections 9–10. Exact H2 implementation, handover search, starts, noise recipe and intermediate-position scoring were unavailable. Our controllers have their own names. Treat the results as exploratory on held-out volumes with some shared acquisition conditions. The same 40 volumes informed the panel library. Specimen identities remain unknown.

Open `index.html` for interactive comparisons, `figures/controller24.pdf` for four figures and `agent_handoff.json` for the field inventory, input sets, results and decision data. `design.md` records the plan written before scoring. The most useful table to start with is `tables/leaderboard.csv`.

## Primary experiment

Official five-fold, 32 starts per volume, three start seeds, 40 equal-weighted volumes. Smaller L1 means closer to the expert offset. The initial L1 was 6.222. Each method sees the same 3,840 sampled episodes, with some overlap across seeds. All positions are in lattice indices. STOP is successful only when explicitly declared at exactly zero on all three axes. Physical distances include failures.

| Controller | D20 | Final D50 | Exact STOP | Acquisitions |
|---|---:|---:|---:|---:|
| U01 coarse-to-fine (2,1) | 3.004 | 0.478 | 81.6% | 39.86 |
| U01 ascent (1) | 3.824 | 1.104 | 63.3% | 40.16 |
| Fixed hybrid, 8 | 4.136 | 1.207 | 57.2% | 40.10 |
| Fixed hybrid, 9 | 4.165 | 1.210 | 56.8% | 40.27 |
| Fixed hybrid, 11 | 3.742 | 1.099 | 62.1% | 38.06 |
| Fixed hybrid, 66 | 4.167 | 1.236 | 55.4% | 40.12 |

**Feature effect.** Holding the controller fixed, 11 versus 66 lowered final L1 by 0.137 [0.087, 0.195], increased exact STOP by 6.69 percentage points [4.51, 9.01] and saved 2.06 [1.39, 2.75] images. The distance reduction was about 11% relative to **66**, not relative to the reference search. The 11-feature advantage over 66 was 0.122 [0.076, 0.174] with session holdout and 0.119 [0.077, 0.167] with setting holdout. These paired intervals are conditional on this dataset.

**Controller effect.** Against coarse-to-fine, fixed 11 increased final L1 by 0.621 [0.452, 0.819] and lost 19.53 pp of exact STOP [14.64, 24.64]. It used 1.80 fewer acquisitions [0.49, 3.10]. The final-distance loss was still positive with a simultaneous band over the four panel sizes. Shorter inputs and fewer acquisitions answer different cost questions. We did not benchmark end-to-end hardware latency.

**Sampling checks.** From all 25,346 recorded starts, weighting each volume equally, the reference scored 0.472 final L1 and 81.7% exact. Fixed 11 scored 1.101 and 62.1%. With 64 starts at seed 0 the same comparison was 0.500 / 81.6% versus 1.138 / 60.8%. Full-grid evaluation covers the common controls and fixed variants. Extra policies use the paired sampled starts. Seeds create no new volumes.

## What changes with the controller?

Same official test, same budget. Tuples follow panel sizes **8, 9, 11, 66**. For the controller definitions see below.

| Policy | Final D50 | Exact STOP, % |
|---|---|---|
| Fixed | 1.207 / 1.210 / 1.099 / 1.236 | 57.2 / 56.8 / 62.1 / 55.4 |
| Nested handover | 0.904 / 0.930 / 0.836 / 0.997 | 70.8 / 70.0 / 73.5 / 66.7 |
| Probe then (2,1) | 0.622 / 0.629 / 0.574 / 0.629 | 70.7 / 70.4 / 73.7 / 69.9 |
| +Z only | 1.288 / 1.213 / 1.210 / 1.265 | 53.9 / 57.6 / 57.7 / 55.0 |
| Probe only | 2.072 / 2.145 / 1.711 / 1.973 | 34.1 / 27.8 / 46.7 / 45.0 |

- **Tuned 11** saved 7.15 [5.25, 9.04] images versus the reference. It lost 0.359 [0.189, 0.558] final L1 and 8.05 pp [3.18, 13.10] of exact STOP. Its physical D20 gain was 0.276 [−0.092, 0.647].
- **Warm 11** was the closest learned alternative on physical D50. It still lost 0.097 [0.044, 0.162] and about 7.9 pp of exact STOP. Its best observed U01 at 50 was within 0.004 [−0.020, 0.033] of the baseline in the gain convention.
- **Probe-only 11** reached mean physical D20 of 1.866 vs 3.004. The gain was 1.138 [0.651, 1.628], or 37.9%. With a paid final return the gain dropped to 0.435 [−0.013, 0.853]. It used 14.52 acquisitions on average, with only 46.7% exact STOP. The regressor and dead zone differ from the earlier sign-only controller.
- **Shuffled controls** all scored 1.330 final L1 and 50.5% exact. The within-volume permutation drives predicted corrections towards zero. All four immediately transition to the common U01 tail after paying for the probes and return. This explains their identical results. Fixed 11 improved over this control by 0.232 [0.143, 0.335].

## Why does the fixed hybrid lose?

The mean magnitude of the initial predicted correction for 11 was 2.43 in L1 units versus 6.22 actual. The model predicts a conditional signed vector. Uncertainty can cancel the signed components, so the norm can be small even far from the optimum. With threshold 3, 69.8% of episodes transferred to step 1 after the first two probe images and a return. For 66 inputs this proportion reached 84.5%. On 11 features the first move improved 29.5% of all starts and worsened just 0.2%. The remaining starts include immediate transfers and unchanged distances.

Nested selection chose threshold 2 on every outer fold for 11. The number of allowed moves in official fold order was 4, 4, 2, 3, 4 and in session order 4, 2, 4, 3, 3. The proportion taking a first correction rose from 30.2% to 63.6%. Truncations fell from 26.6% to 15.7%, versus 9.1% for the reference. A practical next test would predict expected absolute distance or a probability of profitable handover directly, then compare against a reference allowed the same paid-return logic. Freeze this choice before evaluating fresh sessions.

## Reconciling the published baseline

| U01 (2,1) | At 20 | At 50 |
|---|---:|---:|
| Colleague’s message, endpoint rule unavailable | 2.08 | 0.38 |
| Actual physical position | 3.004 | 0.478 |
| Highest U01 measured so far, no return | 1.987 | 0.393 |
| Reserve a return to the best prior U01 | 2.099 | 0.402 |

An optimizer often measures a neighbor far from the current incumbent. The repository scores where the instrument ends. Selecting a past measurement after the budget runs out answers a different question. The colleague’s 82% exact and 40 acquisitions agree closely with our 81.6% and 39.86. For step 1 the earlier reported 63% also agrees with 63.3%. These checks do not identify the original snapshot rule or the cause of the residual discrepancies. Do not equate any row with an exact H2 reproduction.

## Transfer, boundaries and perturbations

Session holdout gave fixed D50 of 1.248, 1.242, 1.150 and 1.272 for 8, 9, 11 and 66. On volumes 25–31 held out, reference D50 was 0.180 and exact STOP 88.8%. Fixed 11 gave 1.104 and 48.8%, tuned 11 gave 0.859 and 61.2%, warm 11 gave 0.399 and 72.3%. Volumes 14–17 were also difficult, with reference 1.089 and fixed 11 at 2.661. Across official starts on the recorded faces fixed 11 reached 1.639 versus 0.595 for the reference. In the central ±2 cube that gap narrowed to 0.213 vs 0.183. Near and boundary cuts use initial coordinates for scoring only.

**Stress comparison.** Physical final L1 on 16 starts per volume at seed 0. Pair every row with the clean 16-start subset. Extra stress trials for tuned, warm and probe-only were added after seeing the clean comparisons. Settings were frozen.

| Perturbation | U01 (2,1) | Fixed 11 | Tuned 11 | Warm 11 | Probe-only 11 |
|---|---:|---:|---:|---:|---:|
| Clean | 0.389 | 1.020 | 0.747 | 0.472 | 1.536 |
| Noise ×1 | 0.484 | 1.191 | 0.947 | 0.553 | 1.839 |
| Noise ×2 | 1.514 | 2.100 | 1.833 | 1.605 | 2.356 |
| Position jitter | 0.642 | 1.530 | 1.122 | 0.680 | 1.700 |
| Noise ×2 plus jitter | 1.663 | 2.355 | 2.061 | 1.819 | 2.448 |

The colleague’s noise ×2 reference of 0.46 did **not** reproduce. At ×2, 10.3% of reference episodes left the permitted area, versus 0.9% for tuned 11. The difference was 9.38 pp [4.22, 15.63]. Exact STOP was 74.2% versus 64.1%. The tuned distance loss was 0.319 [−0.038, 0.648]. Inspect both failure modes and means before deciding which risk matters. Noise scaling, clipping, draw reuse and boundary handling need alignment with the original code. This stress test models synthetic disturbances, with no measured hardware repeats.

## Reproduction contract

**Data and features.** 25,346 fixed PNG-derived measurements from 40 volumes. A two-layer margin adds 53,632 images from the bundled SEM-FASTGym Gaussian MTF renderer at draw 0. No synthetic examples train the model. The same renderer supplies evaluation frames beyond the recorded grid. Its per-volume physical fit is confined to the simulator. The policy reads only charged images or their measured features and episode-relative actions. U01 is the upstream smallest gradient eigenvalue at scale 2, stored in float32. Empty sectors in 70 synthetic frames on 23 volumes use the extractor’s zero convention. The full missing-cell lists are in the replay. The clean invalid_triplet flag counts whether a used probe window touched any such frame, including invalid channels outside the selected panel.

Eight features are the F03 b0 directional powers. Nine adds U01, eleven adds F06 cos2 and sin2 to those nine, and 66 uses the full schema. U01 is available to every search tail. A diagnostic recommendation may use U01 even for a probe-only policy. See `schema.json` and `agent_handoff.json` for exact order.

**Estimator.** Separate refits for each panel and split. Train on eligible real triples with nonzero **or zero** coordinates. Predict the three signed corrections from the starting setpoint. Concatenate q0, q+, change+, q−, change− in panel order. The plus arm uses the first three blocks. A log_ratio change is log(max(q1,0)+10⁻¹²) − log(max(q0,0)+10⁻¹²) and all others use q1 − q0. Fit training-only standardization and a joint ExtraTreesRegressor with 64 trees, depth 10, minimum leaf 40, square-root split candidates and seed 42. Every saved forest passed numerical comparison to scikit-learn on a deterministic grid subsample. The controller’s regression target and ±Z measurements differ from the 2.3 nonzero binary sign task. It uses no metadata or absolute position predictors.

**Closed loop.** Starting image costs one request. For each proposal acquire center+Z, then center−Z, and apply the correction relative to the center. Each component with absolute prediction ≥0.5 moves one signed lattice unit. Others remain still. The fixed handover uses predicted L1 ≤3, a zero step or three completed moves. An early handover reacquires the center. Reuse an already acquired image when the correction lands exactly on the last probe. The warm arm changes the tail to (2,1). The probe arm stops with L1 ≤1, zero step or eight corrections. All search tails scan Z, X, Y, negative then positive, with strict improvement. Logical incumbent updates reuse stored scores. Each image request, including a revisit or final return, costs one. STOP is free. Reaching 50 still permits STOP. An extra image request truncates without movement. Leaving the margin counts as a step and failure with no new image. The final attempted position sets its distance. Summary steps includes failed exit requests, acquisitions counts returned images. At a paid budget B the controller reserves request B to return to the highest U01 seen through B−1 unless already finished. The paid metric is a counterfactual distance. It does not redefine the main STOP result.

**Selection and splits.** Five official folds, five merged session groups 1–13 / 14–17 / 18–24 / 25–31 / 32–40 and 21 groups defined by exact (grid_size, step_dz_dac, magnification_x) values with missing magnification retained. The local CSV yields 13 singleton groups, versus 11 in the briefing. Report setting summaries cautiously. For nested selection exclude one outer fold and one inner validation fold. Fit on the remaining three. Rotate inner validation, sharing models with reciprocal exclusions. Use 16 starts with seed 77 per inner volume. Minimize mean physical D50 across inner volumes, then mean steps, cap and threshold in that order. Refit on all outer training volumes and use that one choice for every test episode in the fold. The shuffle permutes complete target vectors within each training volume with a common permutation across panels.

**Noise.** Estimate per-image sigma using sqrt(π/2) times the mean absolute interior response to the outer product of [1,−2,1] with itself divided by 6. The median over distinct requested positions was 7.60 grayscale counts. Add zero-mean Gaussian noise scaled by sigma times 1 or 2, round and clip to 0–255 before extraction. Couple noise by volume, observed position and within-episode visit index. Revisits get a fresh draw. Different starts share a draw for the same position and visit. Jitter substitutes one uniformly chosen adjacent image with 10% probability per request, ignoring out-of-margin substitutions. The commanded position is unchanged. The jitter stream is paired by start and request. Estimate noise per frame, with no parameter fitting to noisy results. The perturbed cache stores a finite U01 and NaNs in unused channels for search-only exposures. Full model inputs are always finite.

**Uncertainty.** Equal weight per volume. Sample sorted indices without replacement per volume using NumPy default_rng with seeds 0, 1, 2 in volume order. Average all three samples within each volume first. Bootstrap the matched volume means 2,000 times with seed 2026 and 95% percentile limits. Gains use reference minus candidate for distances and cost, candidate minus reference for exact STOP. The distance gate requires a ≥10% relative reduction in mean final L1 and a positive lower bound on paired improvement. The four-panel simultaneous bands use the maximum absolute centered deviation within each fixed contrast. No global selection correction, training refit in the bootstrap or independent specimen claim. Session dependence can increase uncertainty. Within a one-volume group the bootstrap is degenerate. The earlier sign-accuracy gate cannot be inferred from these controller outcomes.

## Machine guide

- Join on scenario, sample, protocol, mode, n and scope. Common controls use protocol common and n=0. Select clean / three_seeds / official / fixed / overall for the primary comparison. The trajectory for each budget is in `tables/curves.csv` and `tables/curves_volume.csv`. The recommended curve uses all acquired U01 scores.
- `tables/summary.csv` gives raw means and bounds. Rates are fractions. `tables/paired.csv` gives gains for the explicitly named reference. Rate gains are in percentage points. Relative L1 improvements are in percent. Blank relative bounds occur with zero bootstrap denominators. `tables/stress_minus_clean.csv` uses raw perturbed minus clean values on matched stress16 starts.
- `tables/decision.csv` holds the final gate. `tables/by_volume.csv` and `tables/starts.csv` expose the sample definitions. The same episode can serve several samples. `tables/first_decision.csv` and its volume counterpart separate taking a move from its effect. The improved and worsened fractions use all starts as denominator.
- `tables/inner_validation.csv`, `tables/inner_grid.csv`, `tables/choices.csv` and `tables/models.csv` document the 284 model partitions and 40 held-out choices. `tables/rendering.csv` records synthetic coverage. `tables/simulator_parity.csv` checks 120 live trajectories spanning all 40 volumes, two baselines and a rotating fixed panel. All 4,797 steps, including 200 synthetic-margin observations, matched the accelerated path or terminal outcome as applicable.
- The replay has 716,630 stored trajectory records across controls, panels, splits and scenarios. Count shared starts once per stored policy instance. These records are repeated measurements on the same volumes. In clean, stress and extra folders each gzip CSV contains one volume. Decode trajectory and best_trace by converting hex to bytes, subtracting 16 from each byte as signed integers and reshaping to request × (Z,X,Y). Roles 0–6 mean start, +Z, −Z, search, correction, handover, return. Predictions list the request number and three correction components rounded for display. Recompute from the saved model for exact values.

Source measurements derived from Zhang et al., SEM-FASTGym v1.0, DOI 10.5281/zenodo.25042491, CC BY 4.0. Changes include feature extraction, simulation, perturbations, learning and evaluation. Raw micrographs are excluded. The original software license is included.
