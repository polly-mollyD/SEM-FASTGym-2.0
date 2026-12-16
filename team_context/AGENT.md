# AGENT.md | SEM-FASTGym autofocus & autostigmation

**Project:** Microscopy Hackathon 2026, Active Experimenting challenge  
**Purpose:** implementation specification and consolidated context for an AI coding agent.  
**Status:** architecture proposal, not an implemented or validated method.  
**Source snapshot:** upstream `main` and Zenodo v1.0, inspected 2026-12-15. Pin the actual Git commit when starting implementation.  
**Language:** English for code, documentation and reproducibility. The project discussion was mainly in Russian.

## 0. Instructions for the coding agent

Read this entire document before changing code. First inspect the actual workspace, the upstream repository and its tests; do not assume any project modules already exist. Preserve upstream behavior and keep our code separate where feasible. Work incrementally, with unit tests and a runnable end-to-end smoke test before expensive training. Keep experiments configurable, reproducible and comparable. Record assumptions, versions, deviations, unresolved issues and measured results. Never invent benchmark values or silently change the evaluation protocol. If data or dependencies are missing, implement and test the independent components on small synthetic fixtures, report the blocker, and do not claim real-data performance.

This file distinguishes:

- **Required**: decisions established in the project discussion.
- **Proposed**: concrete starting defaults for implementation, not constraints imposed by the organizers.
- **Experimental**: alternatives to evaluate, not features that must all ship in the first version.
- **Upstream**: behavior observed in the public SEM-FASTGym sources, to be verified against the pinned checkout.

The scope is the selected SEM autofocus/autostigmation challenge. Earlier exploration of other microscopy hackathon challenges (inpainting, registration, segmentation assessment, force-curve compression, atomic manipulation, etc.) is background only; do not implement those unrelated tasks.

## 1. Scientific problem and objectives

An SEM micrograph can be blurred by defocus and by astigmatism (direction-dependent aberration). The instrument has three controllable quantities:

- `z` / `Z`: focus (coarse focus in the hardware interface).
- `x` / `X`: stigmator X.
- `y` / `Y`: stigmator Y.

A microscope image acquisition is expensive in time and potentially in electron exposure. Changing multiple settings before taking one new image is desirable if the interface permits it. The controller must decide which settings to change, by how much, and whether to stop. The official offline benchmark checks convergence to an expert-tuned reference configuration, not merely an attractive-looking image.

**Required goals**

1. Maximize exact success rate while minimizing the number of acquisitions and keeping controller inference fast.
2. Generalize to unseen specimens/materials and, where possible, magnifications. Do not equate random image-level splits with generalization.
3. Accept grayscale images of arbitrary supported height and width, not a hard-coded 388x388; images have consistent shape within a scenario. Physical sampling scale is a separate issue.
4. Store the complete history of acquired images' parameters and features in an episode. No fixed last-five-history restriction; no required six-neighbor representation; no required 47-dimensional input.
5. Allow simultaneous changes of all three parameters. The external action contract is `(dz, dx, dy, stop)`, three integers and a Boolean.
6. Use mathematical, interpretable image descriptors, especially relative and differential features. Raw-image neural inference is an optional comparison, not the primary architecture.
7. Compare with upstream PPO and classical baselines on identical scenarios. Never assume our controller outperforms them until measured.

The essential difficulty is not only maximizing a quality score; it is **active inference of hidden aberrations from the reaction of the same specimen to controlled changes**. The first action may deliberately probe the system to obtain information, even if it temporarily worsens image quality.

## 2. Sources, data and upstream interfaces

### 2.1 Sources of truth

- Repository: <https://github.com/zzy-kevin/SEM-FASTGym>
- Dataset: <https://zenodo.org/records/25042491> (DOI `10.5281/zenodo.25042491`, CC BY 4.0).
- Repository code is MIT-licensed; preserve attribution and license notices when reusing it.
- [Simulator](https://github.com/zzy-kevin/SEM-FASTGym/blob/main/sem_fastgym/simulator.py), [Gym wrapper](https://github.com/zzy-kevin/SEM-FASTGym/blob/main/sem_fastgym/gym_env.py), [actions](https://github.com/zzy-kevin/SEM-FASTGym/blob/main/sem_fastgym/actions.py), [features](https://github.com/zzy-kevin/SEM-FASTGym/blob/main/sem_fastgym/features.py), [legacy feature environment](https://github.com/zzy-kevin/SEM-FASTGym/blob/main/sem_fastgym/env.py), [oracle reward](https://github.com/zzy-kevin/SEM-FASTGym/blob/main/sem_fastgym/rewards.py), [benchmark](https://github.com/zzy-kevin/SEM-FASTGym/blob/main/sem_fastgym/benchmark.py), [out-of-bounds synthesis](https://github.com/zzy-kevin/SEM-FASTGym/blob/main/sem_fastgym/oob_synth.py).
- [Deployment config](https://github.com/zzy-kevin/SEM-FASTGym/blob/main/configs/deploy_all40.json), [CV folds](https://github.com/zzy-kevin/SEM-FASTGym/blob/main/configs/folds_cv5.json), [pretrained bundle](https://github.com/zzy-kevin/SEM-FASTGym/tree/main/pretrained/plain47_64_64_32), [deployment script](https://github.com/zzy-kevin/SEM-FASTGym/blob/main/scripts/afas_rl_v2.py).
- Physical/inference inspiration: Schubert, Saxena & Kornfeld, *DeepFocus: fast focus and astigmatism correction for electron microscopy*, Nature Communications 15, 948 (2024), <https://doi.org/10.1038/s41467-024-45042-3>. Read the paper for the two-image controlled-perturbation approach. Our proposed spectral fitting is not a claim that DeepFocus implements that fit.

### 2.2 Dataset

SEM-FASTGym v1.0 contains 25,346 real 8-bit 388x388 SEM micrographs from 40 field-of-view volumes across 10 specimens, acquired on a Hitachi SU7000. Each volume samples one region with different settings, on a complete regular 3D lattice centered at the expert reference `(0,0,0)`:

| Volumes | Lattice | Centered integer index range per axis |
|---:|---|---|
| 13 | 7^3 | -3 to +3 |
| 25 | 9^3 | -4 to +4 |
| 2 | 11^3 | -5 to +5 |

The archive is about 2.7 GB; it was not downloaded or executed while preparing this specification. Verify actual paths and schema after extracting. Zenodo advertises `volumes.csv`, a `README.md`, and folders `vol_01` through `vol_40` with per-volume `dataset_labels.csv`. Previous inspection identified centered indices `iz,ix,iy`, DAC offsets `dZ,dSx,dSy`, absolute settings `abs_Z,abs_Sx,abs_Sy`, and filenames; confirm spelling/types and specimen grouping from the files. Do not infer specimen identity from volume number alone. Image filenames encode integer physical offsets, not necessarily lattice indices; use the upstream loader or metadata rather than treating filename numbers as steps.

### 2.3 Coordinate systems: never confuse them

Let the hidden centered lattice position be `p=(iz,ix,iy)` and the hidden start be `p0`. The policy sees `r=p-p0`, with `r=(0,0,0)` initially. In a hypothetical episode starting at `(2,-3,1)`, the optimum in observable coordinates is `(-2,3,-1)`. It is not disclosed to the policy.

Physical DAC offsets from expert settings equal `p * h`, elementwise, for volume-specific lattice step sizes `h=(h_z,h_x,h_y)`. Actual absolute DAC is expert absolute DAC plus this offset. The hardware-compatible simulator getters may return neutral pseudo-absolute coordinates, not the actual dataset absolutes. Physical step sizes vary between volumes and axes, e.g. 20 or 80 DAC for focus and 60 or 180 for a stigmator in previously inspected metadata. Magnification also varies. Use manifest values, not hardcoded examples. If metadata is genuinely available on a real instrument, include it as an optional input with missingness indicators. Do not feed IDs, expert settings, centered offsets or hidden distances to the policy.

**Discrete vs continuous:** the original simulator is fundamentally an indexed real-image lookup with optional boundary synthesis. The expert target and starts are lattice points, so exact convergence is possible on that lattice. This does not imply a real microscope's target is an integer multiple of an arbitrary coarse DAC step from its initial setting. Fractional step inputs are not supported as subgrid queries: `step()` casts to integer, while DAC setters round changes to lattice steps. A real instrument also has finite hardware resolution. Continuous simulation is explicitly out of scope for the first implementation (see §12).

### 2.4 Simulator contract

Illustrative use of the verified public API:

```python
from sem_fastgym import SEMSimulator

sim = SEMSimulator(dataset_root, volume_id="vol_01", max_steps=25,
                   open_world_margin=2, seed=0)
image = sim.reset()
r = sim.rel_pos                         # initial (0, 0, 0)
image, done, info = sim.step(dz=2, dx=-1, dy=1)
if not done:
    result = sim.stop()
else:
    result = sim.result
```

- `step(dz,dx,dy)` applies an integer relative displacement to the current position. It supports joint moves and does not have the same per-axis ±2 limit as the stock RL wrapper. Validate integer actions ourselves instead of relying on silent truncation.
- `move_to(rz,rx,ry)` uses episode-relative target coordinates; `acquire` is an optimizer-friendly version that raises `EpisodeDone` on termination. Do not confuse these with `step` deltas.
- Reset consumes one image. A valid subsequent acquisition increments the count by one regardless of how many axes changed. Reaching the optimum does not automatically stop the controller. STOP requires no additional image. In upstream, an attempt to move after the acquisition budget triggers truncation; STOP remains possible at the last acquired image. An out-of-area move may increment the official step counter while returning the previous image. Keep official counts and distinguish genuine new frames in history/logs.
- Outcomes: `success`, `wrong_stop`, `truncated`, `left_area`. Exact success requires STOP at centered `(0,0,0)`.
- Boundary behavior: default `open_world_margin=2` allows synthetic frames two steps beyond the sampled cube; farther movement terminates. `0` permits only recorded grid; `None` clamps to the recorded boundary. Use the same setting for all compared policies. Do not use knowledge of hidden bounds to mask actions; only use limits that would actually be available to a deployed controller.
- Never append stale images after terminal failed acquisitions as if they were fresh. Use actual observable `rel_pos` after clamping, not the requested target. Do not duplicate the initial observation on reset.

The provided `SEMFastGym` Gymnasium wrapper has `discrete13` and `delta_box` modes. The former chooses STOP or an individual ±1/±2 axis move. The latter decodes four values in [-1,1], scales and rounds the first three to integers in [-2,2], and stops when the fourth is positive. It is not truly continuous physical control. For our custom integer actions and history use a separate Gymnasium wrapper around `SEMSimulator` or a carefully tested extension of the stock wrapper.

### 2.5 Baselines and installation

Inspect the pinned README and scripts before running commands. Typical setup:

```sh
git clone https://github.com/zzy-kevin/SEM-FASTGym.git
cd SEM-FASTGym
python -m pip install -e '.[dev]'
python scripts/download_dataset.py
python scripts/afas_rl_v2.py --self-check
```

The repository provides an ONNX PPO deployment model, a feature-based training pipeline and benchmark scripts. The deployment config uses 47 input features, a 64/64/32 tanh MLP, `full13`, 5-step history, neighbor/current/relative information and 3.5M training timesteps. These are **upstream baseline choices only**, not our architecture constraints. Its two base image descriptors are `steer_lmin_s2` and `polar_total` (§4). The deployment config is a final fit on all 40 volumes, without a held-out validation set. It is not a fair unseen-specimen baseline unless retrained with the same splits as our policy.

Inspect `baselines/`, `scripts/run_benchmark.py`, `scripts/run_cv5.py`, `scripts/train_deploy_model.py`, and `scripts/build_feature_tables.py`. Earlier discussion identified random sampling, coordinate sweep, hill climbing, quadratic search, Nelder-Mead, GP-based search, MAPFoSt, DAgger, DeepFocus-style CNN and PPO as candidate upstream comparisons; verify the exact available names/commands. Use existing implementations rather than reimplementing all baselines. Typical upstream workflow includes feature and boundary-table precomputation, CV training, and benchmark execution. For a first baseline run the supplied ONNX self-check and one small matched evaluation; for scientific claims use retrained held-out policies.

## 3. Target architecture

```mermaid
flowchart TD
    S[SEM simulator / image acquisition] --> F[Single-image feature extraction]
    F --> M[Append to complete episode memory]
    S --> M
    M --> D[Within-episode normalization and differential analysis]
    D --> E[Memory encoder]
    E --> A[RL actor / action-value network]
    A --> J{STOP?}
    J -->|No| U[Apply joint integer delta Z, X, Y]
    U --> S
    J -->|Yes| O[Return final configuration and acquired image]
    S -. training-only oracle .-> R[Reward and outcomes]
    R -. update during training .-> A
```

At step `t`, record `r_t` and feature vector `q_t` (and optional auxiliary information). The raw measurement history is a matrix of shape `(t+1, 3+k)` for `k` scalar image descriptors. Its row count grows, not its feature schema. For paired image analysis keep spectra or compact per-frequency data separately; raw images may be retained or cached if useful. History storage and history encoding are distinct. Never discard historical rows simply because an encoder has fixed output width.

Define a public policy API, independent of SB3 and upstream private internals:

```python
@dataclass(frozen=True)
class Action:
    dz: int
    dx: int
    dy: int
    stop: bool

# Policy only receives policy-safe observation and budget information.
# The environment decodes Action, applies simulator operation and handles reward.
```

Use consistent `(Z,X,Y)` ordering everywhere. Internal image orientation is a separate coordinate convention; document whether angle zero is horizontal (column axis) or vertical (row axis), and validate stigmator sign/orientation through experiments. A feature angle is not automatically a stigmator command.

## 4. Image processing and candidate descriptors

### 4.1 Requirements and preprocessing

No universal absolute sharpness or astigmatism score is guaranteed across specimen texture, contrast, scale, noise and magnification. A highly textured but blurred specimen can have more gradient energy than a smooth sharp one. A naturally oriented structure can look anisotropic even with perfect optics. Consequently, extract complementary features and compare their response to controlled setting changes. Do not enforce an unconditional minimum anisotropy as the true optimum.

Implement a deterministic, configurable `FeatureExtractor`. Input grayscale `(H,W)` and optionally pixel size/magnification; output a named fixed-length numeric vector, validity flags, and optional spectrum auxiliary data. Support rectangular arrays and varying resolutions with a documented minimum image size. Convert to float, validate finite values and shape, handle flat images safely. Apply intensity scaling consistently; per-image normalization may remove genuine contrast changes, so keep raw contrast statistics and compare fixed-intensity vs robust-normalized channels. Crop annotations/borders if known; do not silently resize all images. Denoising and windowing should be controlled and logged: Gaussian smoothing, median filtering or robust estimators help but can suppress real fine detail. Use averages rather than unnormalized sums when aiming for size-independent features. Report processing latency.

Represent Fourier bins in cycles/pixel (use FFT frequency grids for H and W independently); choose shared normalized frequency bands up to Nyquist. When calibrated pixel size is available, also consider cycles per physical unit. A size-independent vector does not imply magnification invariance. Compare multiscale descriptors and consider pixels-per-feature / physical sampling; do not use fixed FFT index 6..63 for arbitrary resolutions except in an explicit upstream-compatible baseline.

### 4.2 Candidate feature bank

Implement groups separately so they can be enabled by config and evaluated individually. Use stable feature names and schema version; all dimensions below are proposals, not a fixed prescribed vector length.

| Group | Candidates | Purpose / caveat |
|---|---|---|
| Upstream | `steer_lmin_s2`, `polar_total` | Reproduce baseline exactly before adding changes |
| Focus | mean gradient energy (Tenengrad-style), Laplacian variance/energy, total variation, intensity variance | Sharpness; sensitive to contrast and noise |
| Multiscale focus | gradient/Laplacian at several Gaussian scales, wavelet detail energy | Different feature sizes, noise vs details |
| Directional | structure tensor elements/eigenvalues, normalized anisotropy, orientation | Directional blur and intrinsic orientation are confounded |
| Fourier | radial and angular band energy, high/mid-frequency ratios, spectral centroid, angular harmonics | Loss of frequency content; robust noise exclusion needed |
| Structure/content | HOG, Gabor bank, autocorrelation length/periodicity, wavelet statistics, optionally LBP | Describe morphology, orientation, characteristic scale and texture |
| Edge profiles | per-direction robust edge widths, edge count and reliability | Estimate blur width rather than only total edge strength |
| Reliability | robust high-frequency noise estimate, contrast, clipping/saturation, texture/edge coverage | Identify unreliable measurements and prevent false sharpness from noise |
| Differential | log-feature ratios, angular/radial spectral changes, covariance differences, fit residual and valid-frequency count | Main candidate for specimen-invariant optical response |

Prioritize the following implementation order: upstream pair, gradient/Laplacian, tensor, polar Fourier, noise/contrast, spectral differences, then Gabor/edge/autocorrelation. Avoid building a giant untested feature bank before the first working controller.

### 4.3 Spatial and directional formulas

Let `I` be the preprocessed image, with finite differences (e.g. Sobel or Gaussian derivatives) scaled consistently. Let `g_x` be column-direction derivative and `g_y` row-direction derivative. Use valid interior pixels or consistent boundary handling.

- Mean gradient energy: `mean(g_x**2 + g_y**2)`.
- Laplacian variance: `var(laplacian(I))`.
- Total variation: `mean(sqrt(g_x**2 + g_y**2))`.
- Global gradient tensor:

\[
J=\begin{pmatrix}\langle g_x^2\rangle&\langle g_xg_y\rangle\\\langle g_xg_y\rangle&\langle g_y^2\rangle\end{pmatrix}.
\]

Compute `lambda_min`, `lambda_max`, trace, and `(lambda_max-lambda_min)/(lambda_max+lambda_min+eps)`. For directional angle `theta`, energy is `mean((cos(theta)*g_x + sin(theta)*g_y)**2) = u(theta)^T J u(theta)`. Eight orientations are a reasonable prototype, but these particular global directional energies are fully determined by the three tensor entries, so avoid treating them as eight independent measurements. Local tensor distributions, scale-specific tensors and angular spectra add richer information. Use `cos(2theta), sin(2theta)` or normalized tensor differences for axial orientation without angle wrap discontinuity. Include confidence when anisotropy is near zero.

Upstream baseline uses a specific smoothed Sobel tensor and weakest eigenvalue plus a windowed/median-filtered middle-frequency Fourier magnitude. Reuse its function for parity instead of silently substituting our mean-energy formula or normalized bins.

### 4.4 Fourier and structure descriptors

Compute `F = fft2(window*(I-mean(I)))`, consistent power normalization, `P=abs(F)**2`. Exclude DC and noise-dominated frequencies. A proposed fixed-length descriptor is 4 radial bands × 8 axial angle sectors with aggregate powers/shares, plus radial moments. Set angle convention modulo pi because real image power is centrosymmetric. For normalized powers use stable denominators and flag empty bins on small images. Test rotation behavior with controlled synthetic cases.

Gabor filters: start with 4 or 8 orientations and 3 scales (configurable); aggregate response energies, median/quantiles, or normalized shares. They describe both native structure and blur. HOG can aggregate global or local orientation statistics. Autocorrelation can estimate characteristic spacing and anisotropy. Edge-spread method: select sufficiently strong, isolated edges, sample intensity along the normal, estimate 10–90% width or fit an error-function profile, aggregate median/quantiles by orientation. Reject ambiguous/low-contrast edges and include counts and fit quality. No feature of a single image uniquely identifies its native morphology and blur in general.

## 5. Differential imaging: key scientific hypothesis

### 5.1 Why a first image is insufficient in general

For symmetric blur, equal and opposite defocus may create identical images. A scalar score, hand-engineered features, CNN or other model cannot uniquely determine opposite corrections from identical observations. Structural features can provide statistical priors and improve selection of a probe, not remove the fundamental ambiguity. All relative-to-start features are zero at the first observation. Thus compare:

- A predetermined first focus probe, e.g. `(+1,0,0)`, selected without hidden information.
- A learned first action based on dimensionless structural features, absolute descriptors and metadata; not assumed to be reliable out of domain.
- An optional two-sided focus probe if required for identifiability/robustness. Every probe counts against budget. Keep a configuration to force the initial probe for ablation.

### 5.2 Relative spectra and specimen cancellation

Approximate image formation on the same field of view by `I_t = S * h_t + noise_t`, with a fixed specimen `S` and a shift-invariant blur kernel `h_t`. Ignoring noise and gain changes, `F(I_t)=F(S)F(h_t)`. Therefore at frequencies with nonzero signal:

\[
\log |\widehat I_t(\omega)|-\log |\widehat I_j(\omega)|
=\log |\widehat h_t(\omega)|-\log |\widehat h_j(\omega)|.
\]

The unknown specimen cancels **under these assumptions**. This cancellation is frequency-wise; ratios of summed band energies generally do not cancel the specimen exactly. Prefer robust per-frequency log ratios, then aggregate by band/angle. If image gain changes, include an intercept in a spectral fit or carefully normalize. Handle zeros with noise-aware floors/masks; clipping alone is not enough. Low SNR, image drift, different field of view, nonlinear contrast, nonstationary blur and the SEM signal formation model can all break exact cancellation. Translation does not alter ideal Fourier magnitude, but finite crops/windowing do; registration and shared ROI may be needed. Evaluate both real and synthetic data.

Store a compact spectrum or relevant log-power samples per acquired frame. Compare the current frame to the initial one, previous one and optionally best or other informative historical frames. Avoid recomputing FFTs repeatedly. Compute a fixed-size vector of differential band summaries plus fit quality, noise validity and relative parameter displacement. Do not store only a scalar Fourier total if the goal is pointwise cancellation.

### 5.3 Physics-inspired covariance fit (experimental, high priority)

For a Gaussian blur with covariance `Sigma_t` in pixel units and frequency `omega` in cycles/pixel, Fourier amplitude attenuation is `exp(-2*pi**2 * omega.T @ Sigma_t @ omega)`. The paired log-amplitude relation is

\[
\log \frac{|\widehat I_t(\omega)|}{|\widehat I_j(\omega)|}
= -2\pi^2 \omega^\top(\Sigma_t-\Sigma_j)\omega.
\]

Fit the three symmetric entries of the difference by weighted or robust least squares using columns `omega_x**2`, `2*omega_x*omega_y`, `omega_y**2` and optional gain intercept. If using power spectra rather than amplitude, the multiplier is `-4*pi**2`; do not mix the two. The covariance difference is not necessarily positive semidefinite. Return coefficients, fit residual, valid sample count, conditioning/uncertainty and validity flag. A flat or unidirectional spectrum can make this inference ill-conditioned; reject or downweight instead of fabricating a correction.

Upstream boundary synthesis uses a Gaussian MTF model with

\[
M=\begin{pmatrix}a+b&c\\c&a-b\end{pmatrix},\qquad \Sigma=MM^\top,
\]

with `a` related to focus and `(b,c)` a calibrated transformation of stigmator coordinates. In an idealized model with fixed stigmation and a known focus probe `delta_a`, the matrix difference obeys `DeltaSigma = 2*delta_a*M + delta_a**2*Id` because `M` is symmetric. If calibration is known and `delta_a != 0`, this suggests estimating `M` directly from a pair, and hence inferring the signed defocus and astigmatism components. This is a proposed derivation, not a verified performance result or an assumption that all real SEM images follow this model. Fit shared calibration on training specimens or use genuinely available instrument calibration, not per-test-volume bundled oracle fits. If calibration varies, provide estimates and uncertainties as features, or use multi-probe fitting. Do not access the expert optimum image to compute differential features at inference.

A standalone physics-informed controller is also worth benchmarking. If it reliably estimates corrections without RL, that is a meaningful result, not a failure of the project.

## 6. Memory and within-episode normalization

### 6.1 Raw storage (required)

Use an append-only `EpisodeMemory` with records containing:

- episode-relative observed integer `(z,x,y)`, acquisition index, raw feature vector and validity mask;
- optional spectrum auxiliary data, optional image cache or reference local to the episode;
- metadata available to a real controller, requested/applied displacement and measurement quality as appropriate;
- no oracle reward, distance, optimum label, specimen ID or hidden offset in policy-visible observations.

Keep raw features immutable so that history normalization can be recomputed at decision time from the measurements actually observed so far. Reset memory and recurrent hidden state every episode. Keep the current measurement explicitly identifiable. Include remaining budget (e.g. normalized `remaining/max_steps` and/or integer count) and actual current coordinate; this matters for STOP and planning. Preserve every acquisition even if a separate cache deduplicates identical coordinates. History entries remain auditable.

### 6.2 Normalization (required as an experiment; exact formula configurable)

For nonnegative features, proposed channels are

\[
\widetilde q_{t,j}=\log(q_{t,j}+\epsilon_j)-\log(q_{0,j}+\epsilon_j),
\quad
\Delta q_{t,j}=\log(q_{t,j}+\epsilon_j)-\log(q_{t-1,j}+\epsilon_j).
\]

Use feature-specific noise floors learned/fixed on training data. For signed features use differences or robust scaled differences, not logs of negative values. Orientations use circular/axial representations. Optionally add current-vs-best-so-far features (define best without oracle), online median/MAD normalization, local trend or fitted slope. Early history has poor scale estimates; provide masks and fallbacks. If normalized relative to the first image, do not access the future episode maximum or any unvisited point. Fit global standardizers on training volumes only, and freeze them for validation/test. Any online state updates must use the current episode only and be reproducible.

Ablations: absolute-only; relative-only; combined; paired spectral difference. Relative-only is the generalization hypothesis, not a hard requirement to discard all absolute features. Structure/contrast/noise and dimensionless absolute descriptors may help first-action selection. Ratios remove simple multiplicative specimen scaling, not arbitrary specimen-dependent changes in the feature landscape.

### 6.3 Memory encoders: choices and implementation order

| Encoder | Input and output | Trade-offs |
|---|---|---|
| Masked padded MLP | All records, padded up to configured acquisition budget, plus mask/current/budget | Fastest implementation; positional flattening can overfit and fixed cap |
| GRU/LSTM / recurrent PPO | New record at each step, persistent hidden state | Variable-length episodes naturally; compressed memory can forget early details |
| Transformer encoder | Masked full set/sequence of records, pooled current token or summary token | Direct interaction with all observed rows; custom extractor/training complexity |
| Deep Sets | Shared record embedding followed by masked mean/sum/max and current/budget conditioning | Permutation invariant; simple, small; may lose relationships |
| Set Transformer | Self-attention over set of measurement records, learned pooling | Models geometric relationships without needing chronology; more parameters |
| Cross-attention | Current record/budget as query, all records as keys/values | Explicit retrieval from full history; efficient for 25–50 records |
| Gaussian process / quadratic surrogate | Fit observed features vs setting coordinates, output posterior/trend/uncertainty | Interpretable model-based memory; can also act as classical optimizer |
| Sparse spatial map | Coordinates and recorded features, sparse conv or set encoder | Natural for lattice geometry; never align map with hidden optimum |

**Proposed implementation order:** (1) padded masked MLP as smoke-test baseline; (2) small cross-attention or Deep Sets encoder as main full-memory approach; (3) RecurrentPPO/LSTM as comparison; (4) Set Transformer/standard Transformer if justified. GRU requires custom support if not available in the chosen library. RNN hidden state is not a substitute for storing full raw history. Padded tensors are only batching representations, not a constraint on the conceptual memory. To evaluate larger budgets, size the batch padding appropriately; an attention encoder can process different sequence lengths if its design allows it.

For the proposed main encoder:

1. Each observed record has a shared learned embedding of relative position, features, relative features, validity and optional age/order.
2. Concatenate or embed pairwise displacement `r_i-r_t` and optionally paired differential features relative to the current record. No hidden centered coordinates.
3. Query using the current record and remaining budget. Apply masked multi-head cross-attention over all valid records. Combine with current embedding and pooled global history; return fixed-dimensional latent vector.
4. Use a small model (e.g. hidden 64, 2–4 heads, 1–2 attention layers, configurable) due to only 10 independent specimens. Distinguish observed zero features from padding through Boolean masks. Ensure masked entries cannot affect outputs. Current identity and budget must remain visible for set encoders. If chronology is informative, include acquisition index/age explicitly rather than assuming order is irrelevant.
5. Actor and critic can share or separately encode the latent; keep this configurable. Use PyTorch modules with clear interfaces. SB3 `Dict` observations can hold padded `history`, `mask`, `current`, `budget`, plus optional paired features; use a custom feature extractor for attention. Confirm actual SB3 version and support.

At training time do not let normalization or attention use later trajectory rows. At inference no backpropagation or reward is required.

## 7. Action space and RL algorithms

### 7.1 Action semantics (required)

Return exactly three integer deltas in lattice steps and a Boolean STOP. A STOP action ignores deltas, terminates at the current configuration and takes no new image. A non-STOP action applies the three deltas together and requests one image. Define no-op behavior explicitly. For the primary experiments exclude `(0,0,0,False)` (a wasted repeated acquisition); if a variant allows it, charge it exactly like any other acquisition and log it. Do not silently convert a no-op into STOP. Do not silently round real-valued outputs in a supposedly integer policy. Use a fixed, documented bijective encoding/decoding table.

Initial action range: each component in `{-2,-1,0,1,2}`. This is a proposed fair comparison to their ±2 per-axis baseline, not a simulator limitation. Later compare ±1, ±3 and ±5 with the same boundary protocol. Larger jumps can reduce steps but increase risk of leaving the area and of missing useful informative observations.

For an oracle who knows the optimum, if all intermediate positions along a monotone path are allowed, and max per-axis change is `L`, the minimum number of movements is `sum(ceil(abs(p_i)/L))` for single-axis changes and `max(ceil(abs(p_i)/L))` for joint changes. Add one for the starting image. Joint movement can reduce this ideal count by up to a factor of three in movements, not necessarily acquisitions or real performance. This is an upper-bound opportunity, not a performance claim.

### 7.2 Encodings

**Proposed primary implementation: categorical joint action.** For `L=2`, enumerate 124 nonzero joint moves plus STOP, yielding `gymnasium.spaces.Discrete(125)`. Reserve ID 0 for STOP, and store the deterministic move table in checkpoints. Use standard categorical PPO and optionally DQN with the exact same table. This models correlations between axis corrections, excludes redundant STOP variants and invalid no-op, and requires only 125 outputs. External API still returns `(dz,dx,dy,stop)`.

**Alternative: factorized policy.** `spaces.MultiDiscrete([5,5,5,2])` yields three categorical distributions over deltas and a two-way STOP distribution. Map each of the first three indices to index minus 2. Standard factorization assumes conditional independence given the latent; this can reduce ability to express correlated choices. It also includes redundant STOP tuples and non-STOP no-op. Use a documented no-op penalty or a custom hierarchical distribution that samples STOP first and only samples moves if continuing. For the latter, compute log-probabilities and entropy of the actual decision consistently during PPO training. A conditional autoregressive policy can capture dependencies among axes. Do not fake masking by post-hoc remapping sampled actions without accounting for it in the policy distribution.

**Alternative: upstream continuous `delta_box`** or custom SAC/TD3 policy, quantized to lattice steps. This may introduce many-to-one actions and discontinuities; lower priority for this discrete benchmark. True continuous controls belong to §12.

### 7.3 Algorithms

PPO (Proximal Policy Optimization) trains an actor (policy distribution) and critic (expected return). It is not a particular neural architecture. Use a small encoder + actor/critic; PPO's clipped objective constrains updates. Train stochastically, evaluate deterministic actions unless explicitly comparing stochastic policies. PPO is on-policy, so trajectories need to be collected repeatedly from the simulator; precompute immutable per-image features where appropriate to accelerate training.

| Algorithm | Action compatibility | Memory integration | Priority |
|---|---|---|---|
| PPO (SB3) | Discrete and MultiDiscrete | Masked full history/custom encoder | First |
| RecurrentPPO (sb3-contrib) | Discrete and MultiDiscrete | LSTM with persistent state | Compare |
| Double DQN | Enumerated Discrete(125) | Full-history encoder and replay | Compare after PPO |
| DQN | Discrete only in standard SB3 | Full-history encoder and replay | Optional baseline |
| A2C | Discrete/MultiDiscrete | Same encoder interface | Optional |
| SAC/TD3 | Standard versions target Box | Quantized or continuous variants | Lower priority |
| Model-based RL / planning | Any with suitable model | GP, learned transition/feature model | Experimental |
| Supervised regression / imitation | Integer correction via decoding | History encoder; optional pretraining | Valuable auxiliary comparison |

Do not label stock SB3 DQN as Double DQN: verify implementation; if comparing Double DQN, implement the online-network action selection and target-network evaluation correctly, or use a vetted implementation. Replay buffers must store enough past observations to reconstruct the exact history available at that decision, never future rows. Recurrent replay is a separate implementation challenge. In recurrent PPO evaluation propagate hidden states and episode-start flags; a stateless `.predict(obs)` loop is insufficient. Verify installed library versions and use CPU for small models initially.

Optional supervised warm start: training data has target correction `-p` in centered lattice coordinates; use labels only during training, potentially train a distribution/uncertainty over the target from several acquired observations. A single-image regression may average incompatible directions and is not guaranteed to generalize. Imitate oracle-shortest moves only as pretraining, because an oracle with hidden-state access does not solve the information-gathering problem. Compare a model that iteratively predicts target correction and updates it with new measurements, optionally combined with Bayesian optimization. Do not use any of these labels at deployment.

## 8. Reward, stopping and information boundaries

This is a partially observable sequential control problem: the true centered settings and specimen are hidden; observations are image-derived features and known relative positions. The offline training environment has access to ground truth and may provide privileged rewards. The actor never does.

Reproduce upstream reward semantics initially. With `d_t = |iz_t|+|ix_t|+|iy_t|` (centered indices), the movement term is `alpha*(d_t-d_next)-0.05`. Upstream deployment configuration also has first-center bonus +2, correct STOP +10, wrong STOP `-(8+0.5*d_t)`, invalid-action penalty 1, truncation and left-area penalties 8, and a distance normalization target 15. Inspect the pinned environment for exact scale calculation and composition of terminal penalties/first-center bonus. Do not blindly call `calculate_oracle_reward` with our 125-way action ID: upstream validates its own action enum. Either map STOP vs movement appropriately and reuse the exact calculation or implement a checked equivalent for joint actions; test parity on all 13 stock moves. Log reward components. Avoid rewarding repeated center entries. A stricter per-acquisition penalty, different distance shaping or success-first objective is an ablation, not the initial comparison.

STOP is a learned action. The benchmark requires the exact centered optimum; a generic absolute sharpness threshold is unreliable. Agent may stop based on relative trends, repeated evidence, learned expected return, budget, or model uncertainty. A pure “no expected one-step improvement” test can fail at local maxima. At budget limit do not allow an uncounted extra image, and keep explicit STOP vs truncation consistent with upstream. For real instruments a tolerance-based objective may be appropriate, but do not change official success definition in primary experiments.

Security against label leakage: keep an environment-only oracle module, an observation whitelist, and a separate evaluator. Hidden offsets, full grid contents, filenames that encode offsets, per-volume expert-tuned optical fit values, simulator private ground-truth fields, synthetic-vs-real flags that are unavailable on hardware, and held-out labels must not enter policy features, initial probe logic, action masks, normalizers or online acquisition decisions. Training-time reward and held-out terminal evaluation can use labels in their proper roles. The policy cannot call the simulator except through the action interface. Do not grant the policy free lookahead; all image requests count. Offline train-only preprocessing of existing images is allowed; at runtime feature caches may only return data for the already acquired image, not expose unvisited points.

## 9. Proposed repository structure and interfaces

Adapt names to actual workspace; this is a proposed layout, not a requirement to overwrite upstream. Maintain one documented way to run each stage.

```text
AGENT.md
README.md
pyproject.toml                 # or pinned requirements + lock file
configs/                       # splits, feature schema, reward, action range, seeds
src/sem_agent/
    features.py                # image preprocessing + quality/structural descriptors
    spectral.py                # FFT descriptors, pairwise ratio, covariance fit
    memory.py                  # complete raw records + safe normalized view
    encoders.py                # masked MLP, set/cross-attention, optional recurrent
    actions.py                 # stable move table, typed action and decoding
    env.py                     # Gym wrapper, acquisition accounting, observations
    rewards.py                 # upstream parity and optional variants
    controllers.py             # inference-only loop and classical probes
    train.py                   # SB3 PPO; optional DQN/recurrent variants
    evaluate.py                # matched scenario manifest, upstream adapters
    analysis.py                # feature landscape, split-aware metrics and plots
scripts/                       # small CLI wrappers if needed
tests/                        # unit, integration, leakage, reproducibility
outputs/                       # gitignored; results, models, plots, configs
```

Suggested interfaces (names may be adapted):

```python
FeatureExtractor.extract(image, metadata=None) -> FeatureRecord
SpectralAnalyzer.compare(current, reference) -> DifferentialRecord
EpisodeMemory.append(record) -> None
EpisodeMemory.policy_view(max_acquisitions) -> dict  # history, mask, current, budget
MemoryEncoder.forward(obs) -> Tensor               # fixed latent dimension
Policy.predict(obs, deterministic=True) -> Action
Controller.run(sim) -> EpisodeResult
```

Use dataclasses/typed records, named feature vectors, clear shape contracts, finite float32 observations, reproducible configs and a strict action decoder. Keep policy, environment and training independent. Avoid unnecessary copies of image/spectral buffers, cache FFTs and static feature results as appropriate, and version any cached artifacts by feature config/source hash. Never cache test labels in a policy-visible location. Test that a fresh episode resets all caches that influence decisions.

## 10. Implementation roadmap and deliverables

### Stage 0: establish upstream baseline and verify assumptions

- [ ] Inspect workspace and pin upstream revision, dataset version, Python/PyTorch/SB3 versions; create dependency setup instructions.
- [ ] Install/test upstream; download only if missing and authorized/space allows. Validate checksums, image counts, CSV schema, specimen groups, magnifications and physical lattice step sizes.
- [ ] Run upstream unit tests and ONNX self-check; exercise simulator reset, joint move, STOP, boundary and budget. Verify baseline wrapper calls against actual code.
- [ ] Write `docs/upstream_audit.md` with confirmed facts, any changed upstream API, and blockers. Produce reproducible paired scenario list.

### Stage 1: features and full memory

- [ ] Implement upstream descriptors, gradient/tensor/Laplacian and polar Fourier features, reliability masks; arbitrary supported H/W and configurable physical scale.
- [ ] Implement complete EpisodeMemory, observation normalization relative to first and previous frames, budget and padding mask. Add tests for signed/zero values, resets, missing channels.
- [ ] Build differential spectra and covariance fit; validate against known synthetic Gaussian blur, then inspect training real images. Add first-probe variant and optional structural bank.
- [ ] On training volumes only, map feature landscapes across settings, compare metric maxima to expert center, smoothness, directional trends, specimen dependence, near-optimum signal-to-noise and processing time. Investigate whether relative spectra/physical fit improve correction prediction. Do not require one scalar objective.

### Stage 2: environment and first runnable agent

- [ ] Implement integer joint action table with exact simulator behavior, reward parity, strict policy-safe observations and correct Gym termination/truncation.
- [ ] Implement masked padded MLP PPO with full memory. Run environment checker, small training smoke test, checkpoint/reload/inference loop. If dataset unavailable, use mock fixtures for mechanics only.
- [ ] Add official baseline controller adapter, matched-start evaluation, CSV/JSON outputs. Keep inference separate from learning reward.

### Stage 3: main proposed architecture and ablations

- [ ] Add small masked cross-attention/Deep Sets encoder, and optional RecurrentPPO comparison. Include all history, current token, budget. Compare under fixed action space and training protocol.
- [ ] Compare two baseline descriptors vs enriched absolute descriptors vs relative descriptors vs paired spectral features. Compare initial learned action vs forced focus probe. Evaluate sample-level generalization.
- [ ] Compare action spaces: upstream single-axis vs joint ±2, then larger range. Hold encoder, feature schema, reward, splits and training budget fixed for clean causal comparison.
- [ ] Compare PPO vs Double DQN if time permits; add supervised warm start and physics-only/GP controller as optional comparisons. Do not over-engineer before data establishes value.

### Stage 4: final scientific evaluation

- [ ] Freeze configurations selected on training/validation, evaluate on matched held-out scenarios and budgets 25 and 50.
- [ ] Run multiple seeds, report variability and failures, inference/acquisition times, data and training costs. Generate final comparison table, plots, representative trajectories and source attribution. Save model and config plus an inference CLI.
- [ ] Document what worked, what did not, known limitations, and next experiments. Never present hypothetical values as measured.

### Definition of done

A clean checkout can install dependencies, run unit tests, initialize simulator with real data, train a small PPO model with full history and joint integer actions, save/reload it, and compare it with a verified upstream baseline on identical starts using an explicit split. Optional encoders/features must be isolated and configurable. A failed data download or missing checkpoint must produce an informative error, not a fabricated result.

## 11. Evaluation protocol and test requirements

### 11.1 Reproducible benchmarks

Use upstream `evaluate_controller` with a simulator-controller callable for interoperability. The evaluator resets the simulator before invoking the controller and may automatically STOP if it returns without terminating; our controller should explicitly STOP, and log any unexpected auto-stop. The gym-mode helper assumes a stock environment and a stateless predict interface, so use a separate adapter or evaluator for custom memory/actions and recurrent state. Compare official metric semantics on small fixtures. Relevant public API:

```python
from sem_fastgym import evaluate_controller
summary = evaluate_controller(controller, dataset_root, fold=0,
                              max_steps=25, max_starts_per_volume=32,
                              open_world_margin=2, seed=0)
```

This is an illustrative call, not a result. For identical starts, save a manifest of `(volume_id, hidden_start, seed, budget, margin)` in the evaluator only and replay it independently for every controller. Do not initialize a second agent from the first agent's final state. Report the acquisition count including the initial image, and enforce the same termination and boundary semantics across controllers. A matched comparison does not imply access to hidden starts by the policy. Prefer direct simulator adapters over hardware emulation if the latter adds uncounted grabs or different DAC rounding; verify that the pretrained ONNX inference path uses its original feature/history normalization and action mapping. Label any deployment-path differences.

Two evaluation tracks:

1. **Official protocol:** upstream volume CV folds (check exact assignments), 25- and 50-image budgets, default synthetic boundary policy. Reproduce official baselines as closely as possible. The all-40 ONNX model can serve as an in-domain reference but is not a held-out result.
2. **Generalization protocol:** group by actual specimen/material from validated metadata, with disjoint train/validation/test groups. Consider GroupKFold or leave-one-specimen-out. With only 10 specimens, report individual held-out results and uncertainty. If metadata cannot identify groups reliably, report the limitation rather than claim cross-material generalization. Evaluate magnification shifts separately where grouping and data allow. Also compare margin=0 or clamped conditions as separate sensitivity studies; do not combine results from differing environments.

All models should see the same training groups, comparable simulator interaction budgets, matched starts and identical feature availability where doing ablations. Precompute only deterministic per-image features; fit calibration/scaling on train only. Hyperparameter tuning uses validation, never test. The upstream training budget is 3.5M timesteps for the deployment config; start with smaller runs, log actual transitions and compute cost rather than silently compare unmatched budgets. Use multiple seeds (e.g. 0,1,2). Random seed also affects sampling and possibly synthetic boundary images. Record upstream revision and dataset checksum.

### 11.2 What to report

- Exact success rate, overall and macro-average per volume/specimen; outcome fractions (`success`, `wrong_stop`, `left_area`, `truncated`).
- Official mean steps, mean acquisitions among successes, median/quantiles, and mean acquisitions over all episodes. State denominators; success-only means can be misleading if a policy fails often. Report final Manhattan distance among failures and per-axis errors; optional physical DAC error with metadata available to evaluator.
- Success-vs-acquisition-budget curves, stratified by starting distance, specimen and magnification; paired differences across identical starts. Group-based bootstrap confidence intervals or per-group variability where sample size permits; do not treat thousands of correlated starts as independent specimens.
- Processing/inference latency per decision and episode, training time and device; acquisition count is a proxy for physical cost, not measured microscope wall time. Time actual simulator/image loading separately. Log genuine frame acquisitions vs terminal attempted actions when they differ.
- Example trajectories including failures and STOP decisions, not only favorable examples. Log requested and applied action, observable positions, features, budget and timing. Keep oracle columns in evaluator-only outputs.

Recommended comparison matrix (each row is proposed, not implemented):

| ID | Features | Memory/encoder | Actions | Algorithm |
|---|---|---|---|---|
| B0 | Upstream | Upstream plain47 | Single-axis ±1/±2 | Upstream PPO |
| B1 | Upstream | Full masked MLP | Single-axis ±1/±2 | PPO |
| B2 | Upstream | Full masked MLP | Joint ±2 | PPO |
| P1 | Enriched absolute | Full masked MLP | Joint ±2 | PPO |
| P2 | Enriched + relative | Full masked MLP | Joint ±2 | PPO |
| P3 | P2 + spectral differential | Full masked MLP | Joint ±2 | PPO |
| P4 | Same as P3 | Cross-attention / set encoder | Joint ±2 | PPO |
| P5 | Same as P3 | LSTM | Joint ±2 | RecurrentPPO |
| P6 | Same as P4 | Same as P4 | Joint ±2 | Double DQN |

Add a controlled variant of each important model with forced first probe, and compare the factorized action distribution and larger step ranges only after stable joint categorical training. Prioritize a small set of matched experiments over a combinatorial sweep. Do not claim feature or memory gains from a comparison where several components changed together. Classical baselines (coordinate, hill climb, quadratic, GP/BO) can be strong; compare at least one if runtime permits. Our objective is scientific performance, not maximizing neural-network complexity.

### 11.3 Minimum automated test suite

| Test category | Cases and assertions |
|---|---|
| Image shape | Rectangular and square images, different H/W across episodes, declared minimum size; fixed schema and finite features |
| Degenerate input | Flat images, low contrast, noisy, clipped, empty band or invalid values; correct validity masks and no NaN/Inf |
| Blur response | Synthetic sharp image vs isotropic/directional Gaussian blur; check expected trends on suitable textures, not universal monotonicity on all images |
| Direction conventions | Rotated patterns, known anisotropic kernel, Fourier axial orientation and tensor eigenvalues |
| Spectral ratio | Known Gaussian covariance differences, amplitude vs power factor, gain, noise, insufficient signal, sign and residual tests |
| Material cancellation | Different textures blurred with same ideal kernel, confirm pointwise ratio property in valid frequencies; demonstrate failure cases with noise |
| Normalization | First step zeros, correct relative changes, signed features, no future information, episode resets, train-only global stats |
| Memory | Append every valid frame; current marker, budget, full history after >5 steps; padding content cannot affect masked encoder output; no stale terminal frame |
| Set/attention encoder | Variable valid lengths, no all-masked NaNs, masked padding invariance, permutation invariance where intended, gradient flow and batch shape |
| Actions | Exhaustive encode/decode round trip, 125 unique actions for L=2, STOP ignores deltas, no non-STOP zero move, correct axis signs and integer type |
| Simulator adapter | Initial image counts, joint move adds one image, STOP adds zero, correct rel_pos, bounds/clamping, budget edge, terminal behavior and no hidden lookahead |
| Reward | Stock-action parity, joint displacement, correct/incorrect STOP, first-center bonus only once, terminal penalties and invalid moves |
| Leakage | Policy inputs contain no private offset, filename, volume ID, reward/distance/labels; no held-out normalization; identical observable histories imply identical deterministic decision |
| RL training | Gym env checker, short learning run, checkpoint reload, deterministic inference, recurrent state reset and propagation if applicable |
| Benchmark | Same starts for all algorithms, correct aggregation and denominators, results persisted, no silent skipped episodes |

Synthetic tests validate algorithms and invariants only. They are not evidence of real SEM performance. Add real-data integration tests gated on dataset availability, and record skipped tests explicitly.

## 12. Future extension: continuous or finer-step control (not required for MVP)

The original data lattice fixes coarse per-volume DAC increments and the optimum is exactly on the grid. A real optimum can instead be 35 DAC from a start with nominal 20 DAC steps; the best accessible point on that coarse lattice is still 5 DAC away. The original simulator cannot query arbitrary fractional increments such as 0.3162 lattice steps. This was investigated in the discussion and deliberately set aside for the main discrete project.

If the discrete controller works, consider a separate experimental continuous simulator. Options: trilinear image interpolation (simple, potentially unrealistic), interpolated feature surfaces (fast but no raw images), or physics-based Gaussian MTF generation using the upstream beam model. The latter is mathematically defined for real coordinates, but the stock public grid simulator indexes integers. Merely removing casts will not implement valid subgrid rendering. A continuous renderer needs a well-defined base image, calibration, noise model, and a validated method that does not require deconvolution of unavailable frequencies. Avoid seams between real and synthetic frames and avoid training policies to exploit rendering artifacts. Validate against real intermediate measurements if obtainable. Use non-grid starts and a physical tolerance for success, with separate evaluation from official discrete results. Hardware DAC quantization, calibration and safe operating limits must be respected before deployment. No real microscope control is authorized by this specification alone.

## 13. Open decisions and risks

- Exact feature set and physical normalization: benchmark on training data before committing. Hand-crafted features do not guarantee generalization; feature count and scales remain configurable.
- First action: symmetry can make the direction unknowable without a probe; learned structural priors may still help in practice. Test whether a focus-only perturbation provides enough independent spectral evidence.
- Gaussian image model: an approximation, especially in real SEM with spatially variable topography, noise, contrast changes and drift. Fit quality/uncertainty must be exposed, and physics-derived correction is experimental.
- Full-history encoder: masked MLP, cross-attention, Set Transformer and recurrent networks all remain candidates. A larger network may overfit 10 specimens; full history helps only if the agent learns to use it.
- Joint actions and action range: larger moves have a theoretical path-length benefit, not guaranteed empirical superiority; compare boundary failure rates and training stability.
- Stopping: exact official success may penalize visually equivalent nearby settings. Keep official evaluation intact and optionally report visual/physical tolerances as secondary metrics.
- Synthetic boundary bias: policies can learn generator-specific signatures. Compare real-only behavior, preserve official settings for primary tests, and never leak a synthetic flag unless explicitly studying an oracle diagnostic.
- Upstream facts: source files and public Zenodo metadata were reviewed, but full dataset archive, local execution, exact installed dependency versions, actual specimen grouping and empirical baseline performance were not verified during document preparation. Recheck all with Stage 0. No implementation or trained new model is included in this file.

## 14. Immediate coding-agent task

Start with Stage 0. Then implement the minimal end-to-end pipeline using the two upstream features plus gradient/tensor/polar features, a full append-only memory, within-episode normalization, masked padded MLP PPO, joint ±2 categorical actions and the upstream-equivalent oracle reward. Add tests before training. Establish the official baseline comparison first. Next implement differential spectrum fitting and a small cross-attention encoder, with ablations to identify the actual contribution of each. Keep larger networks, other RL algorithms and continuous simulation optional until there is evidence that they address a measured limitation.

Do not treat this plan as proof that any specific architecture works. Its purpose is to make the experiment executable, falsifiable, reproducible and easy to modify.
