# SEM feature sensitivity on recorded grids

Experiment 1 · 16 December 2026 · Fold 0 training volumes

[Open the atlas](../outputs/atlas_20261215T233327Z_e00e7a09/index.html) · [See the three example slices](../outputs/atlas_20261215T233327Z_e00e7a09/example.png) · [Compare all 66 channels](../outputs/atlas_20261215T233327Z_e00e7a09/sensitivity.png) · [Download the summary CSV](../outputs/sensitivity_fold0_20261215T232919Z_d8fe5fb1/sensitivity.csv)

## First inspection

Open the HTML in its original folder. Select vol_03 and qx. Keep Y at zero. On the Z × X panel, compare the two cells at X = −1 and X = +1, first in the Z = −1 column and then at Z = +1. The value at positive X minus the value at negative X changes from −0.164 to +0.205. Click a cell to update the three sections and the recorded micrograph. Try qy on the Z × Y panel with X at zero. The colors share one scale across all slices for the current channel and volume. A new selection can change the scale. The table under “All 66 features” sorts each metric independently.

![Central slices for sharpness, qx and qy](../outputs/atlas_20261215T233327Z_e00e7a09/example.png)

## What changes with the controls?

The database contains 25,346 original frames across 40 volumes. We computed the same 66 scalars independently on every frame. All 1,672,836 scalar values passed their validity checks. Only the [32 training volumes](../outputs/sensitivity_fold0_20261215T232919Z_d8fe5fb1/split.json) entered the maps and sensitivity estimates. They contain 21,058 frames and 18,674 adjacent pairs per axis for each scalar. We evaluated every possible fixed coordinate for each of the three section orientations, yielding 54,252 sections.

| Question | Observed on training grids | Implication |
|---|---|---|
| Can a focus sweep locate the expert Z? | The U01 sharpness measure had a unique maximum at Z = 0 on all 32 central Z sweeps. Across all fixed X,Y combinations, Z = 0 was among the maxima on 1,388 of 2,384 sweeps (58.2% pooled, 63.0% median per volume). | A focus search may settle at a different Z when the stigmators are off center. The pooled figure weights large grids more heavily. |
| Is the global U01 maximum the expert point? | In 31 of 32 volumes it was the unique maximum. In vol_35 the maximum was at (0, −1, 0), one X step away. | A scalar can localize a peak while leaving opposite directions hard to distinguish from one measurement. |
| Which features respond to the sign of a stigmator offset? | The median X main effect for qx was 0.99%, while Z × X accounted for 60.54%. For qy the Y main effect was 0.96% and Z × Y accounted for 60.03%. The analogous interactions were 70.77% for cos2 and 68.26% for sin2. | Averaging over focus can hide much of the response. A controlled focus change is worth testing. |
| Is strong sensitivity equivalent to a peak at the target? | Spectral centroid had the largest median Z main effect (47.13%), yet peaked uniquely at zero on just one of 32 central Z sweeps. | The direction and shape of a response matter when choosing how to use it. |

In **all 32 volumes**, the qx contrast between X = +1 and X = −1 was negative at Z = −1 and positive at Z = +1, holding Y at zero. The qy contrast between Y = +1 and Y = −1 had the opposite pattern, holding X at zero. An independent calculation on 256 source PNGs confirmed the signs. This offline contrast uses four positions per channel with known offsets. A controller observing an arbitrary start and one additional frame has less information. The measured reversal rate does not estimate its direction accuracy.

## How to read the measurements

For each channel, we measured each complete volume separately. The grid uses centered lattice indices in Z, X, Y order. Values are raw, with no interpolation. The [per-volume records](../outputs/sensitivity_fold0_20261215T232919Z_d8fe5fb1/by_volume.csv) include the actual DAC step on each axis. A single step can differ in physical meaning between grids.

- **Step change** is the median absolute difference between neighboring settings with both other axes fixed, divided by the volume's 95th to 5th percentile span and multiplied by 100. For U01 the median across volumes is 10.56% of this span for Z, 3.37% for X and 2.96% for Y. These percentages measure change relative to a range, independent of the starting value.
- **Main share** for axis A is 100 × Var(E[f | A]) / Var(f), with uniform weight on each grid point. A small main share can result from opposing responses at different positions.
- **Pair share** for A and B is 100 × Var(E[f | A,B] − E[f | A] − E[f | B] + E[f]) / Var(f). It captures the part of their joint response left after subtracting the individual profiles. The remaining three-way term includes measurement variability. There is only one recorded image per setting. The total effect of A also includes interactions involving A.
- **Odd share** uses the variance of (m(k) − m(−k)) / 2 relative to the full feature variance, where m is the profile averaged over both other axes. It describes asymmetry.
- **Center counts** require a unique maximum along the line through the expert point. The separate all-lines statistic includes ties. The global maximum is measured on the entire 3D grid.
- **Aggregation** uses the median and the 25th and 75th percentiles over equally weighted volumes unless explicitly pooled. Medians of the components need not sum to 100%. Variation between volumes does not establish transfer to new specimens. Reliable specimen identifiers are unavailable.

[Detailed summaries](../outputs/sensitivity_fold0_20261215T232919Z_d8fe5fb1/sensitivity_details.csv) · [Interactions](../outputs/sensitivity_fold0_20261215T232919Z_d8fe5fb1/interactions.csv) · [All slice extrema](../outputs/sensitivity_fold0_20261215T232919Z_d8fe5fb1/planes.csv) · [Run metadata](../outputs/sensitivity_fold0_20261215T232919Z_d8fe5fb1/run.json)

## Reuse and next experiment

The [SQLite database](../outputs/database_20261215T232756Z_3165ab5a/features.sqlite) stores features and validity in separate tables. The CSV equivalents are [features](../outputs/database_20261215T232756Z_3165ab5a/features.csv) and [frame index](../outputs/database_20261215T232756Z_3165ab5a/frame_index.csv), joined by frame_id. See the [schema](../outputs/database_20261215T232756Z_3165ab5a/schema.json), [bank manifest](../outputs/bank_20261215T232454Z_10379140/bank.json) and [run commands](feature_research_status.md). The following offline query reproduces the four qx values in the opening example.

```sql
SELECT iz, ix, iy, qx
FROM frame_index JOIN features USING (frame_id)
WHERE volume = 'vol_03' AND ABS(iz) = 1 AND ABS(ix) = 1 AND iy = 0
ORDER BY iz, ix
```

The archive includes held-out volumes for deterministic storage only. Apply explicit splits before training or analysis. Keep identifiers, labels, full-grid statistics, expert coordinates and unobserved frames private to offline evaluation. The maps use expert-relative coordinates unavailable to the controller.

For Experiment 2 compare the signed correction from the initial frame with the same initial frame plus a known +1 Z step on matched starts in inner validation. Report eligible coverage, per-axis error and direction accuracy, then test incremental value by removing one feature at a time and refitting. Use an empty baseline and the upstream pair. No feature selection or controller success claim follows from the maps alone.

Source images by Zhang et al., SEM-FASTGym v1.0, DOI 10.5281/zenodo.25042491, CC BY 4.0. The sections, measurements and figures are derived analyses.
