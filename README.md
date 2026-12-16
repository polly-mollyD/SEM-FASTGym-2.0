# SEM-FASTGym 2.0

**Full-history PPO for scanning electron microscope autofocus and autostigmation**

Microscopy Hackathon 2026 · Active Experimenting

Our controller adjusts focus (Z) and both stigmators (X, Y) from a sequence of
micrographs. Each image costs one acquisition, whether the controller changes one
axis or all three. The goal is to **choose STOP at the expert setting** within a
limited image budget.

The experiment asks whether the way image features change after a move can help
the agent infer the direction of the next correction. The agent keeps every
measurement from the episode. It sees relative positions, image descriptors and
the remaining budget. The expert position is available only to training rewards
and evaluation.

[Experiment guide](docs/full_history.md) · [Configuration](configs/full_history.json) ·
[Implementation and measured checks](docs/upstream_audit.md) · [Original simulator and paper](docs/upstream.md)

## How the controller works

```mermaid
flowchart LR
    S[SEMSimulator] -->|One grayscale frame| F[Image features]
    F --> M[Append to episode memory]
    M --> N[Normalize against first and previous frames]
    N --> E[Masked history encoder]
    E --> P[PPO actor]
    P -->|Joint Z, X, Y move| S
    P -->|STOP| R[Score final settings]
    S -.->|Training only| O[Oracle reward]
    O -.->|Policy update| P
```

The default model uses **42 descriptors** per image. Two come from SEM-FASTGym
(`steer_lmin_s2` and `polar_total`). The others measure gradient and Laplacian
response, structure tensor eigenvalues and orientation, and polar Fourier power.

The masked MLP processes all acquired rows, a current-row indicator and the
remaining budget. PPO selects one of **125 actions**. ID 0 means STOP. Each
other action specifies one of the 124 nonzero combinations of integer steps
from −2 through +2 on each axis. A single joint move produces one new image.

We use the original [SEM-FASTGym simulator](sem_fastgym/simulator.py) for image
acquisition and its [benchmark](sem_fastgym/benchmark.py) for scoring.
Our agent, training loop and evaluation adapters live in [sem_agent/](sem_agent/).

## Quick start

Run from the root of **this repository** with Python 3.11+ and PowerShell.
If the project environment is already installed, just set
`$py = ".\.venv\Scripts\python.exe"` and continue with the dataset check.

```powershell
py -3.11 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -e ".[agent,test]"
```

The [SEM-FASTGym V1.0 dataset](https://doi.org/10.5281/zenodo.25042491) contains
25,346 micrographs in 40 volumes. Download it once into `data/sem_fastgym_v1/`.
The data directory is independent of the Python environment. If the dataset is
already elsewhere, set `dataset_root` in the config and skip the download.

```powershell
if (-not (Test-Path data/sem_fastgym_v1/volumes.csv)) {
    & $py scripts/download_dataset.py
}
& $py -m pytest -q -rs
```

### Verify training and evaluation

This short run makes two PPO updates, saves a checkpoint and evaluates it against
the authors' ONNX policy and hill climbing on the same 16 starts.

```powershell
& $py -m sem_agent.train --timesteps 512 --output outputs/check
& $py -m sem_agent.evaluate --model outputs/check/model.zip --starts-per-volume 2 --output outputs/check/eval
```

### Current status

The pipeline runs on real data. In our 512-transition check
the default agent left the permitted area on all 16 starts. The checkpoint is useful
for testing the pipeline. Longer training and matched held-out experiments are
still needed to evaluate policy quality. See the [run report](docs/upstream_audit.md).

### Run a configured experiment

```powershell
& $py -m sem_agent.train --config configs/full_history.json --seed 0 --output outputs/primary
& $py -m sem_agent.evaluate --model outputs/primary/model.zip --output outputs/primary/validation
```

Use a fresh output directory for each run. Default settings use a CPU, 32,768
training transitions, 25 images per episode and official fold 0 with 32 training
volumes and 8 validation volumes. The split holds out volumes. The released
manifest does not identify which volumes share a specimen.

| File in the run directory | What to inspect |
| --- | --- |
| `config.json`, `schema.json` | Resolved volumes, module options, feature columns and action IDs |
| `progress.csv`, `training.json` | Reward components, outcomes, optimizer diagnostics, versions and elapsed time |
| `model.zip`, `checkpoints/` | Final policy and intermediate checkpoints with embedded config and schema |
| `validation/summary.csv`, `validation/summary.json` | Exact and macro success, failure distance, acquisition counts and timing |
| `validation/scenarios.json`, `validation/ppo.json` | Matched starts, episode outcomes and example trajectories |

## Team experiment logging

Give Codex the owner, hypothesis, output directory and agreed primary evaluation.
For example, “Log outputs/run17 for Alex. We tested whether axis moves reduce exits.
Use validation as the primary evaluation.” Share the run folder if another teammate
is handling publication. Codex needs access to the files in the current session.

```powershell
& $py -m sem_agent.train --variant upstream_axis --owner Alex --hypothesis "Axis moves reduce exits" --output outputs/run17
& $py -m sem_agent.evaluate --model outputs/run17/model.zip --split val --primary --output outputs/run17/validation
```

Training saves a local `tracker.json` with a fresh UUID, resolved model details,
UTC timestamps and measured PPO counters. Keep it with the artifacts. A new
seed or retraining needs a new directory. Completed means training finished.
Only one successful `--primary` attachment is allowed per UUID. Omit the flag for
extra evaluations. The original benchmark output is in `ppo.benchmark.json`.

The [source workbook](https://docs.google.com/spreadsheets/d/17un68RP21mOVSMKM_-4gZlXDsiZCTwmc/edit)
still needs one team conversion to native Google Sheets, formula and validation
checks, and an authenticated designated writer. Share that single link with Codex.
Training and evaluation work offline. Publication is a separate Codex operation.
Until the writer confirms a row and UUID, treat the record as local only.
The [tracker schema](sem_agent/tracker_schema.py) maps each field to its workbook header.

## Seven-feature PPO with cross-attention

Run the `attention17` variant with a fresh output directory for each experiment.

```powershell
& $py -m sem_agent.train --variant attention17 --timesteps 8192 --seed 0 --output outputs/attention17-seed0
& $py -m sem_agent.evaluate --model outputs/attention17-seed0/model.zip --primary --output outputs/attention17-seed0/validation
```

The upstream group supplies `steer_lmin_s2` and `polar_total`. The tensor group
adds `lambda_min`, `lambda_max`, `anisotropy`, `axial_cos` and `axial_sin`.
Each row contains relative Z/X/Y, the seven transformed measurements, changes
from the first and previous images, and validity flags. The current row queries
all earlier acquisitions. The MLP receives the 64-value attention result
(zeros on reset), the current 45-value row and the remaining budget.

PPO samples four categorical heads. Each of Z, X and Y chooses a delta from
−2 through +2. The fourth head chooses acquire or STOP. STOP ignores all
deltas. Acquiring with three zero deltas spends one image at the same position.
Evaluation selects each head's most likely value.

In [the configuration](configs/full_history.json), edit `training.head` for the
actor and critic hidden layers, `training.ppo.learning_rate` for the optimizer,
`reward` for the baseline oracle coefficients and `training.total_timesteps` for
the training budget. The CLI flag `--timesteps` overrides that budget. PPO
finishes whole rollouts. Use `tracker.json` for actual counters, `progress.csv`
for training curves and `validation/summary.csv` for matched comparisons.
Keep the same split, seed, scenario manifest and budget across evaluations.

## Change an experiment

Edit [configs/full_history.json](configs/full_history.json) or select a named
variant. For example, this command trains the same controller with only the
two original descriptors.

```powershell
& $py -m sem_agent.train --variant upstream_joint --output outputs/upstream_joint
& $py -m sem_agent.evaluate --model outputs/upstream_joint/model.zip --output outputs/upstream_joint/validation
```

| To investigate | Compare |
| --- | --- |
| Joint moves versus one axis at a time | `upstream_joint` and `upstream_axis` |
| Added gradient, tensor and Fourier features | Default and `upstream_joint` |
| Within-episode changes | Default, `absolute_only` and `relative_only` |
| Paired Gaussian blur estimates | Default and `spectral` |
| Cross-attention over previous measurements | Default and `attention` |

The `features` list controls descriptor groups and their order. Adding or removing
a group automatically changes the observation layout and network input width.
The [experiment guide](docs/full_history.md) shows how to define a variant,
register a feature group, supply your own split, load a model and run inference.

## Episode rules

The initial frame costs one image. STOP costs none and is still available at the
last frame. Another move after the budget produces `truncated`. Reaching the
optimum alone does not end an episode.

| `open_world_margin` | What happens at a recorded boundary |
| --- | --- |
| `2` (default) | The simulator synthesizes two extra layers. A move beyond them ends the episode with `left_area`. |
| `0` | The first move outside the recorded volume ends the episode. |
| `null` | Coordinates are clamped to the recorded range. The image counts even if the position stays unchanged. |

An out-of-area attempt increases the official step count and returns the previous
image. Our history skips that stale frame. Reports include both official steps
and genuine acquisitions.

## Attribution

This project builds on [SEM-FASTGym by Zhang et al.](https://github.com/zzy-kevin/SEM-FASTGym).
The simulator, dataset tooling, original baselines and all-40 ONNX model come
from the authors. That model saw every released volume during training and serves
as an in-domain reference. The [original documentation](docs/upstream.md) contains
the paper reproduction workflow.

Code is covered by the [MIT license](LICENSE). The dataset is distributed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See [CITATION.cff](CITATION.cff)
and the [dataset DOI](https://doi.org/10.5281/zenodo.25042491) for attribution.
