> **Historical handoff (2026-12-15).** This file is a snapshot from the feature-research track's start; the instruction to answer in Russian was addressed to one person and does not apply to other contributors or agents. Current plan: `docs/plan_image_metrics.md`. Team spec: `AGENT.md`.

# AGENTS.md — SEM Feature Research, Phase 1

**Owner** Mykhailo Saienko · **Challenge** 3.25, Fast and Robust Autofocus–Autostigmation Adjustment on SEM · **Handoff** 2026-12-15

## 1. Start here

Work on the **feature research track** of SEM-FASTGym. The immediate deliverable is an interpretable, modular feature library and experimental evidence for choosing features and probes. The team owns the integrated policy, full episode memory, reward, action decoder and PPO training. Provide compatible interfaces and a lightweight evaluation controller. Coordinate shared-file changes and preserve existing work.

Read this file and the complete team specification in [team_context/AGENT.md](team_context/AGENT.md) before changing code. The singular team file is a reference snapshot. Keep it intact. If the team has since updated it, reconcile interfaces and log differences. Apply the team-wide requirements to this track. Its §14 describes the whole team's roadmap. The work order for this track is §12 below. Follow any newer direct user instructions. Use English for code, docs, plots, exports and reproducibility logs. Explain decisions and progress to Mykhailo in Russian, including the reasoning, measurements and limitations.

**First implementation request that can be used in a fresh Codex chat**

> Read AGENTS.md and team_context/AGENT.md. Resume SEM Feature Research from the first unfinished item in §12. Complete Stage 0 and the smallest runnable Stage 1 feature pipeline, tests and smoke report. Preserve the notebook and upstream code. If real data is unavailable, exercise independent components on labelled synthetic fixtures, record blockers and continue feasible work. Report the exact commands, outputs and next checkpoint in Russian.

### Handoff state

- Planning completed. No new feature package, training run, measured real-data ranking or closed-loop result is claimed. The first implementation pass starts at Stage 0. Check the actual working tree again.
- [SEM_AFAS_325.ipynb](SEM_AFAS_325.ipynb) is an exploratory prototype. Inspect it without executing all cells blindly. It contains a toy Gaussian model, sample acquisition, gradient scoring, a 4×8 polar spectrum, single/pair Ridge and matched-start controller examples. Preserve the original. Its tiny subsets, synthetic observations and heuristics are not evidence of SEM performance. Its log of aggregate band power is the aggregated arm of H8.
- At handoff the workspace held the notebook, no local Git checkout or dataset. Git was available. A bundled Python 3.12.14 had NumPy, pandas and openpyxl but lacked SciPy, scikit-learn, OpenCV, matplotlib, pytest, torch and sem_fastgym. The Windows py launcher listed no installed interpreter. Recheck the new environment, prefer an isolated project environment and avoid modifying the bundled runtime.
- Team reference SHA-256 `54f67f288e18afa30f9a46ee194c57d9534f1e1b08cedb415c11cfacdb541eaf`. Original notebook SHA-256 `1909933321ab410bc7df9aa5f79409db9f2f2c5f1fdddb2e1ef5ef16f70013f0`.
- Reviewed upstream source remotely at [95d5048c8623050ba747a8a16940952c23c87350](https://github.com/zzy-kevin/SEM-FASTGym/tree/95d5048c8623050ba747a8a16940952c23c87350). Use this as the initial reproducibility pin. README, pyproject, downloader, folds, features, simulator and benchmark were inspected. Installation, tests, archive integrity, specimen IDs, magnifications and DAC scales remain unverified locally. Record actual revision and drift. Preserve upstream MIT notices.
- Dataset [Zenodo v1.0, DOI 10.5281/zenodo.25042491](https://doi.org/10.5281/zenodo.25042491), CC BY 4.0 per team. Upstream manifest lists 25,346 micrographs in 40 volumes. Team expects 10 specimens, 8-bit 388×388 images and cubes of side 7, 9 or 11. Verify against the archive. Keep the data path configurable.
- Background reading: [DeepFocus](https://doi.org/10.1038/s41467-024-45042-3) for controlled focus perturbations, [MAPFoSt](https://pubmed.ncbi.nlm.nih.gov/23380003/) for physical inference, [Rieger & van Veen](https://home.imphys.tudelft.nl/~brieger/publications/Rieger2008.pdf) for directional SEM edge profiles. Our one-sided probe and engineered feature hypotheses are our experiments. Avoid unsupported novelty claims.

## 2. Research objective and decisions

Which measurements and combinations best recover the signed focus and two stigmator errors on unseen specimens with the fewest acquired images? A sharper-looking image can miss the expert reference. Optimize **exact STOP success at matched budgets**, prioritize reliable unseen-specimen performance and fewer acquisitions at comparable success. Report the success–acquisitions Pareto frontier, inference latency, training cost and dimensionality separately. Keep trade-offs visible. Do not select solely by one averaged score or success-only speed.

Extract a broad candidate catalog from each acquired frame. Select a smaller or richer deployment set using validation evidence. New descriptors need no extra acquisition when they reuse available frames. Additional probes always consume budget. Compare usefulness, redundancy, robustness, failure rates and cost. No assumed winner.

## 3. Integration contract and observability

- Axis order is always (Z, X, Y). Z controls focus, X and Y control two stigmator components. Pixel axes differ from control axes. Define angle zero along increasing image columns, positive angles towards increasing rows, modulo π. Edge angle means the **normal** to the edge. Calibrate signs and rotations on training data.
- Let p be the hidden centered lattice position, p0 the hidden start and r = p − p0 the observed episode-relative coordinate. At reset r = (0,0,0). The expert reference is hidden p = (0,0,0). Relative origin does not imply perfect focus. Distinguish lattice indices, DAC offsets and physical units. Never infer step counts from filename suffixes.
- A policy receives only acquired-image features, masks, real observable metadata, relative coordinates, applied motion, order and remaining budget. Exclude private positions, IDs, filenames, labels, optimum images, synthetic flags, per-volume oracle fits, distances, future statistics and rewards. Keep labels and hidden scenario data in the offline trainer/evaluator. Fit scalers, floors, calibration, thresholds and feature selection on training data with inner validation only.
- Action = (dz, dx, dy, stop), integer lattice deltas plus Boolean STOP. A valid joint move produces one frame. Team default ±2 per axis, 124 nonzero moves plus STOP, is a policy choice. Preserve upstream semantics. STOP ignores deltas, costs zero frames and succeeds only at the exact expert position. Do not turn a zero move into a free measurement.
- Reset consumes one image. At the final allowed frame explicitly STOP if ending. Count every probe, return and verification. Log official steps **and** fresh frames. Leaving the allowed area can count a step and return the previous image. Do not append stale terminal images. Respect actual clamped moves. Never look ahead, mask actions with hidden bounds, or query unvisited cache entries.
- Preserve all valid episode records, including revisits. Keep raw records immutable. Compare with initial and previous frame, optionally earlier observed references. Use observed displacement, order, valid masks and remaining budget. Never normalize using future frames. Reset episode state. An initial missing comparison has a false validity mask. Never confuse unavailable, padded and measured zero values.
- Keep the team's simulator, policy, history encoder and training independent. Supply data compatible with full-history masked MLP and later attention encoders. Team PPO comparison uses the same reward, encoder, action table, training steps, seeds and STOP handling across feature variants. No hardware control.

## 4. Modular design

Adapt to the checked-out team package. Prefer one public import path. If a team module named features.py already exists, preserve imports via an adapter or agreed migration. Do not shadow it with an incompatible package.

| Location | Responsibility |
|---|---|
| `src/sem_agent/features/{base,registry,extractor}.py` | Typed records, schema/version, group registration, composition |
| `features/{preprocessing,baseline,gradients,tensor}.py` | Shared per-frame operations, exact upstream adapter, spatial features |
| `features/{fourier,edge_spread,reliability}.py` | Spectra, directional edge profiles and measurement quality |
| `features/{differential,covariance}.py` | Frame comparisons, robust spectral fit, diagnostics |
| `src/sem_agent/feature_research/{dataset,experiments,regression}.py` | Offline labels, split manifests, controlled experiments |
| `feature_research/{importance,evaluation,visualization}.py` | Ablations, paired statistics, controllers, plots and reports |
| `configs/{features,experiments,splits}.yaml` | Groups, parameters, estimators, probes, seeds, budgets and splits |
| `tests/`, `notebooks/`, `outputs/<run_id>/` | Tests, thin exploration notebooks, reproducible generated artifacts |

Suggested interfaces, reconciled with team §9:

```python
FeatureExtractor.extract(image, metadata=None) -> FeatureRecord
FeatureExtractor.compare(current, reference, *, applied_delta) -> DifferentialRecord
SpectralAnalyzer.compare(current, reference) -> DifferentialRecord
FeatureExtractor.feature_names() -> tuple[str, ...]
EpisodeMemory.append(record) -> None  # team integration boundary
```

Each plugin declares stable IDs, scalar names, units, dependencies, scope (single or paired), validity, signed/positive transform, version and parameters. Output fixed-order finite float32 values, Boolean validity flags and optional compact auxiliary data. Keep timing/debug info separate from policy input. Preserve precision for fitting. New plugins register through configuration without rewriting training, evaluation or report code. Fail loudly on duplicate names, unknown IDs, incompatible schemas or missing required inputs.

Compute compatible preprocessing, gradients, FFTs, masks and edge candidates once. Share buffers by configuration. Cache deterministic features by content, source revision, preprocessing and schema hash. Cache per-frame spectral data or matched profiles where pairs require them. Keep training caches and online access separate. Test reload parity. Include extraction time with and without caching.

## 5. Initial feature catalog

Provisional scalar counts include diagnostic and pair-only columns. The **101** scalars are the research inventory before masks or extra transforms. A configuration chooses valid subsets. Never force 101, 47 or a fixed history length into the model.

| ID | Candidate features | Count |
|---|---|---:|
| U01–U02 | Upstream steer_lmin_s2 and polar_total, unchanged | 2 |
| T01 | Mean gradient energy | 1 |
| T02 | Laplacian variance | 1 |
| T03 | Mean isotropic total variation | 1 |
| T04 | Tensor eigenvalues, sorted min then max | 2 |
| T05 | Coherence | 1 |
| T06 | Normalized tensor Qx, Qy | 2 |
| T07 | Directional gradient energies at 8 axial angles | 8 |
| F01 | Radial band powers | 4 |
| F02 | Angular power distribution | 8 |
| F03 | Radial × angular powers | 32 |
| F04 | Spectral centroid | 1 |
| F05 | High/mid power ratio | 1 |
| F06 | cos(2θ), sin(2θ) power moments | 2 |
| F07 | Paired covariance difference xx, xy, yy | 3 |
| F08 | Paired covariance fit residual | 1 |
| E01 | Median edge width | 1 |
| E02 | Directional median widths | 8 |
| E03 | Robust width dispersion (MAD) | 1 |
| E04 | Valid profile counts per direction | 8 |
| E05 | Median matched squared-width changes by direction | 8 |
| R01–R05 | Noise estimate, contrast, saturation fraction, valid frequency fraction, valid edge fraction | 5 |

Totals U=2, T=16, F=52, E=26, R=5. U is the upstream control. Use distinct IDs for experiment letters. Keep masks in all arms including arms without optional R channels. Paired F07/F08/E05 cannot be observed in single-frame arms. Export the effective scalar list and dimension for every run. Future additions (multiscale, Gabor, HOG, wavelets, autocorrelation, LBP) wait for evidence of a gap.

## 6. Measurement definitions and assumptions

**Preprocessing.** Accept finite grayscale H×W arrays, including rectangular frames and varying supported sizes. Declare minimum sizes per plugin. Use floating point before arithmetic. Document scale, border handling, pixel units, crop, smoothing, finite differences and window. Do not silently resize. Compare fixed intensity scaling with robust normalization while retaining raw contrast. Use per-pixel averages, normalized power and frequency grids in cycles/pixel independently for each axis. Handle flat, clipped and undersampled frames. A fixed-length schema alone gives no magnification invariance. Add physical scale only if genuinely observable.

**Upstream parity.** Reuse the pinned upstream feature path and its original inputs. Verify smoothed Sobel tensor minimum eigenvalue (σ=2) and the original median-filtered and windowed mid-band Fourier magnitude. Compare numerically against the upstream implementation. Separate descriptor parity from reproducing a trained PPO controller.

**Tensor.** Set a=mean(gx²), b=mean(gx·gy), c=mean(gy²). J=[[a,b],[b,c]]. Energy=a+c, Qx=(a−c)/(a+c+ε), Qy=2b/(a+c+ε). Coherence=(λmax−λmin)/(λmax+λmin+ε). Directional energy is nᵀJn with n=(cos θ,sin θ). T01 and T04–T07 share the same three sufficient entries when preprocessing matches. Label deterministic redundancy. A directional specimen can produce anisotropy at optimum.

**Spectrum.** FFT of windowed, mean-centered images. Exclude DC and noise-dominated frequencies. Start with four bands delimited by [0.025, 0.06, 0.12, 0.22, 0.38] cycles/pixel from the notebook and eight equal axial sectors. Use fixed documented band edges across splits. Record power normalization, sample counts and invalid bins. Aggregate positive power before the log in the initial notebook arm. For the paired alternative, compute log-power differences per common valid frequency first, then robustly aggregate by the same bins. Ratios of sums generally retain specimen dependence. Use comparable masks to isolate operation order.

**Covariance fit.** Under shift-invariant Gaussian blur on a common specimen, fit pointwise log-power differences as

```text
D(u,v) ≈ intercept − 4π² [ΔΣxx u² + 2 ΔΣxy uv + ΔΣyy v²].
```

For log amplitude use −2π². Use robust or weighted least squares with an optional gain intercept. Return residual, valid count, conditioning and uncertainty. Reject rank-deficient fits. A covariance difference can be indefinite. Under the ideal symmetric beam model M=[[a+b,c],[c,a−b]], Σ=MMᵀ and a known focus-only increment δ, ΔΣ=2δM+δ²I. This motivates signed corrections. Verify calibration on training groups. Never use hidden per-test-volume fits. Real noise, crop, gain, drift and nonstationarity can invalidate cancellation. Evaluate on real pairs separately from synthetic boundary frames.

**Edges.** Detect isolated high-contrast boundaries, estimate normals and interpolate transverse profiles. Reject weak, overlapping, clipped, nonmonotone or poorly fitted transitions. Normalize local contrast and order intensity consistently. Estimate subpixel 10–90% width (optional error-function fit). Aggregate medians, dispersion and counts in eight normal-angle bins. Register common regions if needed. Match the same physical edges between frames with documented spatial and angle tolerances. Compare w1−w0 and w1²−w0² per match before aggregation. Under Gaussian step blur w≈2.563σ and variances add. Cancellation of native edge width depends on those assumptions. Subtracting separately pooled widths or squaring (w1−w0) tests a different quantity. Mask sparse bins, report coverage and preserve difficult episodes.

**Relative channels.** Compare current values against initial and previous acquired frames. For positive quantities use log(qt+ε)−log(qref+ε), with training-only floors. Use direct differences for signed components. Use axial components for orientation. Never log signed changes or apply a second temporal difference to a pair-only descriptor accidentally. Keep reference displacement and validity. Confidence indicators must be available at inference.

## 7. Hypotheses and controlled comparisons

| ID | Question | Predefined contrast |
|---|---|---|
| H1 | Does relative encoding generalize better? | Absolute pair vs relative vs combined on unseen specimens |
| H2 | Does a known probe resolve signed ambiguity? | Single vs paired signed error and direction accuracy |
| H3 | Does direction help stigmation? | Scalar gradients vs tensor channels, X/Y separately |
| H4 | Does frequency scale help? | Matched total vs radial bands |
| H5 | Does Fourier orientation help? | Radial vs radial × angular |
| H6 | Do edge profiles add information? | T+F vs T+F+E |
| H7 | Does Gaussian variance cancellation help? | Matched width difference vs matched difference of squares |
| H8 | Does per-frequency cancellation help? | Log ratio before pooling vs after pooling |
| H9 | Can physical fitting estimate errors? | Covariance-only, calibrated physical estimator and regression with/without fit |
| H10 | Do reliability channels improve robustness? | Same masks with/without R, stratified by quality |
| H11 | Can redundant features be pruned? | Full vs validation-selected subset on locked evaluation |
| H12 | Is another photograph worth its cost? | 1, 2, 3, 4 and 7-frame probes, then closed-loop outcomes |

Record supported, contradicted or inconclusive with effect sizes, uncertainty, run IDs and limitations. Predefine primary outcomes before opening final test results. Never fill missing experiments with assumed values.

### Experiment matrix from the planning discussion, section 8

| Run | Feature families |
|---|---|
| Ø | No image features, training-mean correction on matched starts for Shapley reference |
| U | Exact two upstream descriptors under the same local estimator |
| A | T |
| B | F |
| C | E |
| D | T + F |
| E | T + E |
| F | F + E |
| G | T + F + E |
| G+R | T + F + E + R |
| Selected | Subset chosen on validation and frozen before test |

Use explicit IDs such as `run_E` vs `family_E`. Keep Ø and A–G aligned by estimator, data, representation, probe, target, folds and seeds. If common metadata or motion enters an arm, make it available to the empty reference as well. Keep R outside the primary three-family Shapley game.

1. Map training landscapes. Vary Z, X, Y separately and in 2D slices. Quantify extrema and ties relative to expert center, local traps, smoothness, near-center separation, sign response, prevalence of invalid measurements, noise, specimen and magnification variation. Directional channels need not peak at the center.
2. Run fast supervised screening with standardized Ridge and seeded Extra Trees. Establish the basic A–G comparison with a common +Z probe. On identical two frames compare absolute concatenation, relative-only and combined. Use shared single-frame-compatible descriptors for the pure representation contrast. Evaluate pair-only fits in separate extensions. Single-frame experiments use only the initial image. No fake zero response. Add boosted trees or a small MLP only for a documented need.
3. Isolate observation count. From the same start compare initial only (1), initial plus one of +Z, +X or +Y (2 each), initial plus ±Z (3), initial plus +Z,+X,+Y (4), initial plus ±Z,±X,±Y (7). Offsets are relative to the start, not cumulative. Compute actual movement between successive targets. Count any extra movements, returns, final corrections and verification. Include boundary failures. If an offline paired diagnostic requires real endpoints, report the matched coverage and use the same common subset for all compared arms. Never prefilter official controller starts using hidden bounds.
4. Predict the correction −p_anchor in lattice steps. Declare the anchor for each run. For initial-frame labels set predicted target r_start + predicted correction. Command predicted target minus r_current after probing. For current-frame labels command the predicted correction directly. Test both conventions. Report raw continuous errors before clipping, and separately exact integer prediction using a declared rounding rule. No hidden target in model inputs.
5. Run importance analysis on validation splits, freeze selected schemas, then evaluate finalists in closed loop using the same regression controller and STOP rule. Compare with upstream and at least one classical search on matched starts. Hand off a shortlist to the team for controlled full-history PPO evaluation. Distinguish correction accuracy, controller success and downstream RL gains. Never infer one from another.

## 8. Splits, accounting and reproducibility

- Build one evaluator-only manifest of specimen group, volume, hidden start, seed, budget and margin. Replay independently. Assert paired episode keys and counts. Keep failed and missing measurements visible. Never drop failed starts silently.
- **Official track** uses the pinned five volume folds (32 training, 8 held out each), budgets 25 and 50 and open_world_margin=2. Run separate 5 and 10 frame budgets for early efficiency. Never pool different budgets. The all-40 ONNX deployment is an in-domain reference. Use retrained matched folds for held-out PPO claims.
- **Transfer track** groups by actual verified specimen. Prefer outer leave-one-specimen-out with inner grouped validation. Keep every view and probe pair of one specimen in its fold. Report each specimen, macro mean and variability. If IDs are unavailable, limit conclusions to unseen volumes. Distinguish magnification shifts. Fix selection before each outer evaluation. Use real-only and changed-margin studies separately from official conditions.
- Use seeds 0,1,2 when practical and log deviations. Pair differences on the same starts. Bootstrap at specimen level or report per-group ranges and dispersion. Thousands of similar frames do not create thousands of independent materials.
- Each run writes an immutable config, schema, split and start hashes, environment and source versions, dataset checksum, seeds, device, model settings, effective training size, attempts, skipped cases and timings. Separate data loading, feature extraction, prediction, training and simulator costs. Document the rerun command. Use atomic or unique run directories.

## 9. Metrics and contribution analysis

- **Offline** — MAE per Z/X/Y, sum of per-axis MAEs (mean L1), direction accuracy on nonzero errors with zero-target behavior separately, exact rounded 3-axis correction rate, eligibility and validity. Break out near-optimum vs distant starts.
- **Controller** — exact STOP success overall, macro by volume and specimen, wrong_stop, truncated, left_area, failure L1 and per-axis errors, official mean steps, genuine frames across all episodes and among successes, median and quantiles. Report denominators. Compare success at each budget, acquisition distribution and paired differences. Record requested and applied action, observable history, timing and STOP reason. Isolate oracle columns.
- **Standalone** — train on one scalar or logical feature group at a time. Include no-image and upstream controls. Use the same data and estimator. Show per-axis usefulness.
- **Drop-column** — remove each scalar and each group, retrain under the same protocol. Positive error contribution = MAE_without − MAE_full. Positive success contribution = success_full − success_without in percentage points. Positive frame savings = frames_without − frames_full at comparable success. Remove dependent masks and derived channels for group removal, record exactly what was removed. Mark unavailable closed-loop results as missing.
- **Permutation** — repeatedly shuffle individual columns or jointly shuffle related blocks on held-out validation observations, preserving aligned masks and any paired channels. Respect groups and unit of observation. Report mean and spread. Correlated proxies can hide importance. Inspect correlations, algebraic duplicates and validity-only predictive effects.
- **Exact group Shapley** — for T,F,E use Ø and A–G. For each family i average v(S∪{i})−v(S) over the six orders, where S precedes i. Equivalently weight the empty subset by 1/3, each singleton by 1/6 and the other pair by 1/3. Use a separate utility for each objective, e.g. negative MAE or exact success. Assert contributions sum to v(G)−v(Ø). Only compute where all eight comparable results exist. Report per fold and uncertainty.
- **Decision** — KEEP, OPTIONAL, REDUNDANT, DROP or UNRELIABLE with measured reasons. Mark unresolved comparisons INCONCLUSIVE. Select using held-out validation, reliability and acquisition trade-offs. Do not mistake model-specific rankings for intrinsic physical importance.

## 10. Deliverables for the team

Generate `feature_research_results.xlsx` and machine-readable CSVs from the same saved results. Preserve unrounded values, filterable stable names, units, direction of improvement, denominators, run IDs and uncertainty. Use blank numeric cells with a status/reason for unmeasured values. Never enter illustrative scores as measurements.

| Worksheet | Required content |
|---|---|
| Feature Ranking | One row per scalar and representation, parent family, standalone MAE Z/X/Y, drop-column and permutation importance, valid %, latency |
| Family Comparison | Ø, U, A–G, G+R, Selected, estimator, feature count, probe, MAE, exact prediction, group Shapley by objective |
| Ablation Study | Removed channels and masks, paired ΔMAE per axis, success difference in pp, frame savings, variability |
| Acquisition Efficiency | Strategy, success at 5/10/25/50, mean steps, genuine frames overall and successful, median, failures, latency |
| Generalization | Per-specimen, per-volume and magnification results, split type, macro mean, spread and worst group |
| Feature Selection | Focus/X/Y contribution, redundancy, stability, coverage, cost, decision and rationale |

Also save per-episode traces, per-fold metrics, feature manifest, selected config, hypothesis ledger H1–H12 and summary report. Plot training landscapes, correlation matrix, ranked contributions, axis heatmap, success vs acquisitions, representative successes and failures. Include a short English integration example and a recommended compact and expanded feature set when evidence permits.

## 11. Test gates

- Validate rectangular and varying image sizes, dtype/range, minimum size, finite outputs, blank/noisy/clipped images, empty bands, missing edges, deterministic ordering, registry toggles, cache invalidation and schema round trips.
- Check tensor identities, rotations, opposite signs, known Gaussian blur, synthetic step widths, matching under drift, covariance recovery, amplitude/power constants, rank deficiency, exposure gain, noisy spectra and where specimen cancellation fails. Distinguish controlled synthetic checks from real findings.
- Test first-frame masks, identical observations, signed transforms, no future information, episode resets, revisits, actual applied displacements, no repeated initial frame, STOP, exhaustion, bad moves and stale images. Assert that equal observable histories imply equal deterministic outputs independent of private labels.
- Verify upstream descriptor parity, split disjointness, seeded replay, anchor arithmetic, no leakage, outcome accounting, Shapley additivity, sign conventions, workbook/CSV consistency and cost accounting. Gate real-data tests explicitly and log skips.
- A smoke run must yield a traceable frame → features → comparison → correction → metrics path with a tiny fixture before scaling. Label synthetic runs clearly. A skipped real-data check never counts as a pass.

## 12. Implementation sequence and resume log

At each milestone update `docs/feature_research_status.md` with completed tasks, exact commands, test counts, output paths, verified findings, blockers and next action. Keep this instruction file stable. On resume read the status and inspect the actual files before repeating work. The following checklist is the initial plan.

- [ ] **Stage 0 — local audit.** Inspect team tree, existing instructions, upstream checkout and tests. Locate or obtain the pinned repository separately from team code. Verify Python ≥3.11 and dependencies in an isolated environment. Check existing data before downloading. Use the upstream downloader and verify the checksum and archive layout. Confirm volumes.csv, labels, specimen groups and DAC scaling. Run upstream tests and ONNX self-check where possible. Write `docs/upstream_audit.md` with revision, dependencies, facts and blockers. Prepare matched starts and baseline parity.
- [ ] **Stage 1 — first usable module.** Implement schema, config, shared intermediates, U, T and initial polar F, masks, basic relative transforms and tests. Produce the smallest end-to-end single/pair Ridge smoke run. Give the team a stable import and example early.
- [ ] **Stage 2 — physics and edges.** Add pointwise spectral comparisons, covariance fit, matched edges and reliability channels. Validate independently, then on training volumes. Produce coverage and landscape reports.
- [ ] **Stage 3 — controlled experiments.** Run Ø/U/A–G, G+R and representation/probe comparisons with Ridge and Extra Trees. Establish validation-only importances and freeze Selected. Prioritize a small complete matched comparison over a partial grid.
- [ ] **Stage 4 — integration.** Evaluate finalists in the simulator, match classical and upstream controls, export feature schemas and selected configs for full-memory PPO. Record any downstream comparisons still pending.
- [ ] **Stage 5 — reporting.** Export six sheets, CSVs, plots, hypothesis outcomes, uncertainty and reproducibility instructions. Verify that every reported conclusion maps to a saved run and every missing result is identified.

If blocked on data or setup, carry out feasible independent work on small deterministic fixtures, document the exact blocker and leave real results pending. Avoid expensive training until the small pipeline passes. Keep exploration separate from final evaluation. Do not overwrite the original notebook, team snapshot, upstream code or existing experiment outputs.

# SEM-FASTGym team experiment logging

Read [AGENT.md](AGENT.md) for project context and [SEM_FASTGym_Tracker_Instructions.md](SEM_FASTGym_Tracker_Instructions.md) for the full tracker contract. Follow the workflow in [README.md](README.md#team-experiment-logging).

1. Confirm the owner, hypothesis, run directory and agreed primary protocol. Use the training CLI with --owner and --hypothesis. Each fresh run creates tracker.json before learning. Reuse its UUID on every retry. Never register tests, examples or past smoke checks as team experiments.
2. The [original workbook](https://docs.google.com/spreadsheets/d/17un68RP21mOVSMKM_-4gZlXDsiZCTwmc/edit) is XLSX. Await the team's shared native Sheets link and authenticated writer. Never edit parallel copies. Without access, preserve the local record and report pending sync. Never ask for secrets in chat.
3. Only the designated single writer may publish. For an authorized team run sync at startup once model details exist, during progress, after training and after an agreed primary evaluation. Other sessions hand off tracker.json and artifact paths. Never assume another session has synced. Check actual config, pinned simulator and benchmark, logs, owner and any missing fields. Never guess counters or outcomes. For outside runs use the same schema and require supporting artifacts.
4. Via the authenticated Sheets API read Experiments from row 5 through the last row with FORMULA rendering. Save the returned values array temporarily outside Git. Run python -m sem_agent.sheet_plan RUN/tracker.json VALUES.json. Submit its nonempty data in one spreadsheets.values.batchUpdate using RAW. A connector supporting only updateCells must use explicit stringValue or numberValue for those cells. Never edit formula cells, insert, sort or append beyond prepared capacity. Stop on conflicts.
5. Immediately reread and rerun the planner. Require empty data, exactly one matching UUID and intact formulas. Verify calculated rates and Results check after evaluation. Report sheet link, row, UUID and status only after verification. On failure reread before retrying. Remove temporary snapshots after use. Never put tokens in artifacts.
6. Only use --primary for the agreed evaluation. Check scenario coverage, raw ppo.benchmark.json and episode outcomes. Keep other evaluations separate. Completed refers to training. A failed evaluation leaves counts blank.
