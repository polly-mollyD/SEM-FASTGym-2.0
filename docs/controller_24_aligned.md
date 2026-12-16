# SEM-FASTGym 2.4 | Polar v2 correction

**16 December 2026. Use this run for the agreed Fourier definition.** The previous results describe the legacy extractor. The main 50-acquisition conclusion survives the change. U01 coarse-to-fine is still the reference, and 11 features give the lowest mean final distance among the four fixed hybrids. Certain secondary results changed materially.

## What changed

The earlier research configuration used edges (0.025, 0.06, 0.12, 0.22, 0.38) cycles/pixel, sectors starting at kπ/8 and a power threshold. We updated all three together. V2 uses **(0.02, 0.06, 0.12, 0.24, 0.45)** cycles/pixel, eight axial sectors centered at kπ/8, mean subtraction, a 2D Hann window and no spectral threshold. Radial intervals include their lower edge. The first band covers [0.02, 0.06). All 32 F03 powers match sem_agent.features.Polar exactly after conversion to the database float32 format on 782 deterministic real frames spanning all 40 volumes. F01–F02 and F04–F06 are research summaries of the corrected spectrum. F06 covers all four bands. This comparison cannot isolate the effect of changing the edges alone.

Regenerated 48 Fourier scalars on 25,346 real frames. Preserved all U and T values and verified the regenerated SQLite inputs against the training arrays. Refit all 284 controller models, repeated inner selection, and reran all 716,630 episode records across clean and disturbed settings. Every U01-only control and start list agreed with the previous run. Live SEMSimulator checks matched 120 sampled trajectories, 4,806 steps. The simulator still supplies synthetic images in a two-step margin. For speed, the cache stores full Fourier inputs on real frames, the two probe faces and additional requested locations. NaN Fourier slots on unused margin cells indicate omitted computation. No model accepted a missing predictor.

## Main matched comparison

Official folds, equal weight for each of 40 volumes, 32 starts per volume sampled without replacement for each of seeds 0, 1 and 2. Each policy sees the same sampled starts. D20 and D50 are physical Manhattan distances including truncations and exits. Exact STOP requires an explicit stop at the expert point.

| Policy | Legacy D50 | V2 D20 | V2 D50 | V2 exact STOP | Mean acquisitions |
|---|---:|---:|---:|---:|---:|
| U01 coarse-to-fine | 0.478 | 3.004 | 0.478 | 81.6% | 39.86 |
| Fixed 8 | 1.207 | 3.992 | 1.156 | 59.7% | 39.53 |
| Fixed 9 | 1.210 | 4.103 | 1.197 | 57.7% | 40.15 |
| Fixed 11 | 1.099 | 3.774 | 1.102 | 62.0% | 38.34 |
| Fixed 66 | 1.236 | 4.202 | 1.239 | 55.1% | 40.38 |
| Tuned 11 | 0.836 | 2.661 | 0.839 | 74.0% | 32.39 |
| Probe then (2,1) with 11 | 0.574 | 3.462 | 0.575 | 73.8% | 40.20 |
| Probe only with 11 | 1.711 | 1.882 | 1.758 | 38.7% | 14.33 |

- **11 vs 66 within V2.** Fixed 11 cut mean final distance by 0.137 [0.091, 0.188] and raised exact STOP by 6.88 pp [4.69, 9.06]. Under merged sessions it cut final distance by 0.113 [0.078, 0.151]. The reference still led fixed 11 by 0.624 [0.451, 0.820] on official D50. On the full recorded grid fixed 11 scored 1.106 vs 1.250 for 66.
- **V2 vs legacy within each policy.** Fixed 11’s D50 gain was −0.003 [−0.040, 0.032]. Fixed 8 gained 0.051 [0.022, 0.083] and 2.45 pp [0.91, 4.09] of exact STOP. The probe-only 11 exact rate fell from 46.7% to 38.7% on official folds, −8.07 pp [−16.72, −0.57]. The session estimate moved the other way, +7.24 pp [−0.34, 15.63]. Treat these secondary contrasts as exploratory.
- **Transfer and stress.** Session D50 for fixed 8 / 9 / 11 / 66 was 1.203 / 1.225 / 1.161 / 1.274. For held-out volumes 25–31 fixed 11 scored 1.085 and 49.6% exact. At 2× noise on the 16-start subset the reference scored 1.514 vs 2.150 for fixed 11 and 1.863 for tuned 11. The earlier mismatch with the colleague’s noise study remains unresolved.

## Direction screen

For 2.1 the single and combined +Z arms were updated for all 48 changed scalar inputs with both Extra Trees and logistic regression. The other 18 scalar scores are carried forward. The same 22,442 matched starts were used and zero coordinates excluded per axis. The follow-up group check covers the four panels and removal of b0 and the 11-feature block. Official combined Extra Trees for 11 is 92.01 / 82.11 / 83.45% for Z / X / Y. Session accuracy is 91.70 / 78.14 / 80.09%. Removing the eight b0 columns and refitting costs 6.46 / 6.65 / 6.73 pp on the official folds. This fast update does not replace the full historical 2.2–2.3 correlation, ablation, permutation, shuffle or subset-selection sweep. Do not mix v1 and v2 importance values.

## Protocol and files

Use `index.html`, `figures/controller24.pdf` and `agent_handoff.json`. The controller definitions and pre-scoring plan are in `design.md`. This remains a reconstruction of the supplied protocol. Exact H2 source, original start list and snapshot conventions were unavailable. The fixed version uses signed multi-output Extra Trees predictions from both Z probes and their changes, a dead zone below 0.5 per axis, cap 3 and predicted L1 threshold 3. It then uses U01 step 1. The nested handover chooses cap and threshold on outer-training folds only. All search tails use U01 even with the 8-feature estimator. The first image, probes, revisits and returns count. Outside the margin a failed exit consumes a step without an image.

- `tables/paired_versions.csv` compares legacy and aligned results at matched starts. Positive distance gain means legacy minus aligned. Exact gain is aligned minus legacy in percentage points. Columns ending in _old and _new hold raw values, with rates as fractions.
- `tables/paired.csv` compares controllers **within v2**. Positive gain favors the candidate. `tables/leaderboard.csv` and `tables/summary.csv` give means. Use clean / three_seeds / official / fixed / overall for the primary test. Common reference rows have protocol common. Best scores use the highest U01 seen, paid scores reserve a final return.
- `tables/direction_before_after.csv` reports sign accuracy in percent, with change in pp. The corresponding NPZ arrays use protocol, axis, arm, model, input and volume order. Protocols are official/session, axes Z/X/Y, arms single/combined and models ExtraTrees/Logistic.
- Uncertainty uses 2,000 paired volume bootstrap draws after averaging starts. Intervals above are marginal 95% limits. Seeds are sampling replicates, with no global multiplicity correction or new-specimen claim. Earlier runs informed candidate choice.
- Disturbances use 16 starts per volume at seed 0. Per-frame Gaussian noise scales with the Immerkaer estimate. Position jitter substitutes a randomly adjacent observation with probability 0.1, skipping moves outside the allowed margin. Trials share position and revisit-index noise draws. No tuning on noisy images.

Zhang et al., SEM-FASTGym v1.0, DOI 10.5281/zenodo.25042491, CC BY 4.0. Derived measurements, model outputs and figures. Raw micrographs are excluded. Software license included.
