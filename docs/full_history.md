# Full-history PPO for SEM autofocus and autostigmation

Run the commands from the repository root using Python 3.11 or newer. The controller uses
the authors' raw-image `SEMSimulator` with its existing lookup, boundary synthesis and
episode accounting. The original paper agent, simulator and benchmark are unchanged.

## Setup

For a new PowerShell environment, run the following once. An existing project environment
can be reused by setting `$py = ".\.venv\Scripts\python.exe"`.

```powershell
py -3.11 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -e ".[agent,test]"
```

All controllers read the same extracted data directory. Creating an environment,
training, reloading, testing and evaluating never download data. When the data is
missing, use the authors' downloader once. For an existing installation elsewhere,
set `dataset_root` in the config or pass `--dataset-root PATH` to the CLIs.

```powershell
if (-not (Test-Path data/sem_fastgym_v1/volumes.csv)) {
    & $py scripts/download_dataset.py
}
& $py scripts/afas_rl_v2.py --self-check
& $py -m pytest -q -rs
```

The real-data tests look in `data/sem_fastgym_v1`. The remaining tests generate tiny
volumes and exercise the original simulator offline. Run `-m "not real_data"` with
pytest for those checks only. Feature tables, interpolation tables and a GPU are optional.

## Train and evaluate

Each command writes to a **new directory** to keep previous experiments intact.
The first command runs just the two references. The next two run a small PPO check
and compare the saved policy with both references.

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m sem_agent.evaluate --config configs/full_history.json --starts-per-volume 2 --output outputs/references
& $py -m sem_agent.train --config configs/full_history.json --timesteps 512 --output outputs/check
& $py -m sem_agent.evaluate --model outputs/check/model.zip --starts-per-volume 2 --output outputs/check/eval
```

For the configured training budget and evaluation sample, omit the two short-run overrides.
An exhaustive evaluation visits every start in each selected volume and can take much longer.

```powershell
& $py -m sem_agent.train --output outputs/primary --seed 0
& $py -m sem_agent.evaluate --model outputs/primary/model.zip --output outputs/primary/validation
& $py -m sem_agent.evaluate --model outputs/primary/model.zip --output outputs/primary/all_starts --exhaustive
```

The default is a 32,768-transition CPU experiment, with 256 transitions per rollout.
SB3 rounds requests up to whole rollouts. `training.json` records actual transitions,
elapsed learning time, device, versions, Git revision, source digest and manifest digest.
`progress.csv` includes training diagnostics, mean reward terms and rollout outcome rates.
These rates use episodes that ended during that rollout. The raw oracle terms precede SB3's
standard value bootstrap on time-limit truncation. For version details see the
[upstream audit](upstream_audit.md).

The final `model.zip` and periodic `checkpoints/ppo_*_steps.zip` embed the resolved config,
feature schema and complete action table. Each can be passed to `--model`. The run
also saves readable `config.json` and `schema.json`. Set `training.checkpoint_interval` to
zero to disable intermediate saves. Only load trusted SB3 checkpoints.

## Configure an experiment

[configs/full_history.json](../configs/full_history.json) is the default. Change the
base settings directly or add an entry to `variants` and pass its name to training.
All supplied variants start from the same base. A list replaces the corresponding list,
so removing a feature group removes its computation and its columns. Dictionaries
override one level of options. The encoder and split are replaced as complete objects.
To override `training.ppo` inside a variant, provide the full PPO options there.

| `--variant` | Change from the default |
| --- | --- |
| omitted | Registry U01 (`steer_lmin_s2`), all memory channels, masked MLP and axis ±2 |
| `upstream_axis` | Upstream descriptors alone and the authors' 13-action ordering |
| `u01_axis` | Registry U01 (`steer_lmin_s2`) alone with the 13-action ordering |
| `registry_features` | All 66 registered U/T/F descriptors with the default axis action set |
| `upstream_joint` | Upstream descriptors alone and the full joint action table |
| `absolute_only` | Remove the two within-episode difference channels |
| `relative_only` | Use only first-frame and previous-frame changes |
| `spectral` | Append paired covariance fits to the default observations |
| `attention` | Replace the shared MLP encoder with two-head cross-attention |
| `gru` | Encode the chronological acquired-image history with a GRU |

For example, compare `upstream_axis` and `upstream_joint` with the same training seed
to compare action sets, then compare the default with `registry_features` to compare
feature sets with the same axis actions. The plain47 ONNX reference has its own
architecture, training set and training budget.
`u01_axis` isolates the upstream U01 scalar through the research registry adapter.
`registry_features` passes the U/T/F blocks from `configs/features.yaml` through the
research extractor; see the feature research README for its scaling, masks and FFT noise
threshold details.

```powershell
foreach ($variant in "upstream_axis", "upstream_joint", "spectral", "attention") {
    & $py -m sem_agent.train --variant $variant --seed 0 --output "outputs/$variant"
    & $py -m sem_agent.evaluate --model "outputs/$variant/model.zip" --output "outputs/$variant/eval" --baselines
}
```

A bare `--baselines` evaluates only the loaded PPO. Use `--baselines onnx_all40`
or `--baselines hill_climb` for one reference. Keep `evaluation.seed` fixed across
training seeds. Compare `scenarios.json` across runs before interpreting paired differences.

### Example custom variant

Add this entry inside `variants` to try an extra contrast module, fewer sectors,
a different history view and smaller moves. Run with `--variant compact`.

```json
"compact": {
  "features": [
    {"name": "upstream"},
    {"name": "contrast"},
    {"name": "polar", "sectors": 4, "edges": [0.02, 0.1, 0.3]}
  ],
  "memory": {"channels": ["absolute", "first"]},
  "actions": {"mode": "joint", "limit": 1}
}
```

To add a new single-image descriptor in Python, implement a group like `Contrast`
in [features.py](../sem_agent/features.py), with ordered unique `names`, a `signed`
subset and `compute(frame)` returning values and validity. Register it in `GROUPS`.
The extractor, history layout and model dimensions follow the configured order.
Register new SB3 extractors in `ENCODERS` or benchmark adapters in `BASELINES`.
Bump the schema version in `ppo.py` when changing the meaning of an existing column.
Train a fresh model after changing its inputs, encoder, budget or action table.

### Observations and actions

- The input is a 2-D grayscale image. The selected feature groups set the minimum
  dimensions: the default registry U01 extractor requires at least 126 pixels per side.
  The simulator supplies uint8. Uint16 uses the high byte. Other numeric input must use
  finite intensities in [0, 255] and is rounded to uint8. No resizing or per-frame
  stretching is applied to our features.
- `upstream` calls the original `fft_polar_features` with its exact pixel-bin settings.
  `gradient` computes Sobel energy, Laplacian variance and mean gradient magnitude.
  `tensor` gives two eigenvalues, anisotropy and two signed axial components.
  `polar` sums windowed, mean-subtracted Fourier power over radial bands in cycles/pixel
  and axial sectors modulo π. Angle zero is the image column direction, positive toward
  increasing rows. `contrast` adds standard deviation and clipping fraction.
- Each fresh image adds one immutable raw record with the observed relative position,
  values and validity flags. The default has one scalar descriptor. With the default
  three memory channels and validity flags enabled, `history` is 25 × 9 (three position
  values plus three feature values and three flags). Set `memory.validity_flags` to
  `false` to omit validity columns; invalid values remain zero and `history` becomes
  25 × 6 for this config. `mask`, one-hot `current` and normalized remaining `budget`
  are separate float32 arrays. Padding is masked before the first learned operation.
  Current and past rows never use future observations.
- Nonnegative values use `log(max(q, 0) + epsilon)`. `memory.floors` overrides epsilon
  by feature name. Signed axial components stay linear. Differences subtract the
  transformed initial or previous values. Missing comparisons and invalid channels
  are zero; with validity flags enabled, their flags are also exposed. Only the current
  episode supplies references.
- The optional `spectral_fit` compares log FFT magnitudes at the same frequencies with
  the first and/or previous frame. It fits signed ΔΣxx, ΔΣxy, ΔΣyy and a log-gain
  intercept via robust least squares with the amplitude factor −2π². It reports RMS
  residual, reciprocal condition number and valid frequency fraction. Flat, rank-deficient
  and low-signal pairs are masked. This is an experimental Gaussian blur approximation.
- Training can reuse deterministic scalar features keyed by image shape and pixel digest
  after acquisition. Set `training.cache_size` to zero to disable the in-process cache.
  Evaluation computes features afresh. Paired spectra and history reset every episode.
- Actions use (Z, X, Y) lattice steps. ID 0 means STOP. The default axis mode uses
  increasing nonzero steps per axis and gives 13 choices at L=2. Joint moves are
  lexicographic triples from [−L, L] excluding (0, 0, 0); L=2 gives 125 choices including
  STOP.
  There is no hidden-boundary action mask. The source of all privileged reward inputs
  is isolated in [rewards.py](../sem_agent/rewards.py).

### Splits, boundaries and metrics

The default split is official fold 0 from `configs/folds_cv5.json`. Set `split.fold`
to 0 through 4, or replace `split` with disjoint explicit lists such as
`{"train":["vol_01"],"val":["vol_02"],"test":["vol_03"]}` for a small example.
Use `--split test` only after freezing a model and providing a test list.
These splits are by volume. The archive has no per-volume specimen identifier.

| `open_world_margin` | Simulator behavior |
| --- | --- |
| `2` | Permit two synthetic lattice layers per face, then end with `left_area` |
| `0` | End on the first attempt outside the recorded volume |
| `null` | Clamp each axis to the recorded boundary, charge one image and flag an invalid move if clipped |

Reset costs one image. At the budget limit the policy can still STOP. A further
move truncates without acquiring an image. Leaving the permitted area counts an
official step at the attempted target, but the simulator returns the previous frame.
Neither failure adds a memory row. STOP is successful only at the exact expert position.

Evaluation runs each controller with `sem_fastgym.evaluate_controller`, independently
resetting the original simulator. It checks every ordered start, seed, budget and margin
against the first run. Hidden starts and final offsets are confined to evaluation files.
The adapter raises if a controller returns early without terminating.

- `scenarios.json` stores the ordered comparison manifest. The seed belongs to the
  benchmark sampler. `config.json` records all resolved settings. When evaluating
  a saved model, the CLI records its path, SHA-256 and transition count in `checkpoint.json`.
- `summary.csv` and `summary.json` give exact and volume-macro success, outcome rates,
  mean official steps, failure distance, genuine acquisition counts and latencies.
  Mean steps and frame quantiles include failures. The success-only mean is null
  when there are no successes. JSON also includes per-volume results and mean absolute
  final errors in lattice units.
- Each controller has an official episode CSV and a JSON with extra counters and the
  first `trace_episodes` traces in scenario order. Decision time includes feature
  computation and model inference. Simulator time covers movement and STOP after reset.
  Neither timing measures physical instrument latency.

For inference from Python, pass the loaded controller to the benchmark or call it once
on a freshly reset simulator with the checkpoint's acquisition budget.

```python
from pathlib import Path
from sem_agent.ppo import load_controller
from sem_fastgym import SEMSimulator

cfg, controller = load_controller(Path("outputs/check/model.zip"))
sim = SEMSimulator(cfg.dataset_root, volume_ids=cfg.split["val"], max_steps=cfg.max_steps,
                   open_world_margin=cfg.open_world_margin)
sim.reset(seed=0)
print(controller(sim))
```
