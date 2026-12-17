# SEM-FASTGym 2.0

Train and evaluate controllers for scanning electron microscope autofocus and autostigmation. The controller adjusts focus (`Z`) and two stigmators (`X`, `Y`) from image measurements. The simulator scores a success only when the controller explicitly chooses **STOP at the expert setting**.

| Start here | Model input | What you get |
| --- | --- | --- |
| [Train your own agent](#train-and-evaluate-your-own-agent) | JSON configuration | A Stable-Baselines3 `model.zip`, periodic checkpoints, and training logs |
| [Evaluate the pretrained Paper agent](#evaluate-the-pretrained-paper-agent) | Downloaded `policy.onnx` and `deploy_meta.json` | Matched results for the original actor, the actor with Reserve, and optional baselines |
| [Inspect decisions and learning curves](#inspect-decisions-and-learning-curves) | Evaluation traces or saved checkpoints | Per-step actions, terminal outcomes, success rate, and mean acquisitions |

## Setup

Run from the repository root with Python 3.11 or later. These examples use PowerShell. On Linux or macOS, use `python3 -m venv .venv` and `.venv/bin/python`.

```powershell
py -3.11 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -e ".[agent,deploy,test]"
if (-not (Test-Path data/sem_fastgym_v1/volumes.csv)) {
    & $py scripts/download_dataset.py
}
```

[SEM-FASTGym V1.0](https://doi.org/10.5281/zenodo.25042491) contains 25,346 micrographs in 40 volumes. The downloader checks the archive and keeps data outside the Python environment. If the dataset is already stored elsewhere, set `dataset_root` in your JSON or pass `--dataset-root` to training and single-model evaluation. Use `scripts/download_dataset.py --local-zip <path>` if you already have the archive.

## Train and evaluate your own agent

Start with [configs/full_history.json](configs/full_history.json). Its default configuration trains PPO on CPU with one unsigned image descriptor, all acquired measurements in episode history, a masked MLP, and 13 actions. Fold 0 contains 32 training volumes and eight validation volumes. Use a fresh directory for each run and evaluation.

```powershell
& $py -m sem_agent.train --config configs/full_history.json --seed 0 --output outputs/my_run
& $py -m sem_agent.evaluate --model outputs/my_run/model.zip --reserve --baselines hill_climb --output outputs/my_run/eval
```

`--model` selects the saved weights. `--output` selects where to write the report. The evaluation above runs the original `ppo`, `ppo_reserve`, and `hill_climb` on identical starts. Set `"reserve": true` in the JSON's `evaluation` object to enable this comparison by default for checkpoints trained from that config. For an existing checkpoint, use `--reserve` or pass a config with the desired evaluation settings through `--config`. Use `--no-reserve` to turn off a saved setting. Training always updates the PPO policy itself.

**Reserve** runs at evaluation time. It checks nearby coordinates when the policy proposes STOP and returns to the best measured setting when another move would leave too little budget for the return. Its moves count against the same budget. For `sem_agent` PPO it requires axis actions with limit 2 and unsigned image features. Its ranking uses the sum of their log values.

| Change | JSON field or command |
| --- | --- |
| Training budget and checkpoint spacing | `training.total_timesteps`, `training.checkpoint_interval` or the training CLI's `--timesteps` |
| Observations, encoder and movements | `features`, `memory`, `encoder`, `actions`, or a named `--variant` |
| PPO hyperparameters and training reward | `training.ppo`, `training.head`, `reward` |
| Held-out split, repeatable starts and traces | `evaluation.split`, `evaluation.seed`, `evaluation.starts_per_volume`, `evaluation.trace_episodes` |
| Classical comparisons | `--baselines hill_climb coordinate_sweep` or `evaluation.baselines` |

For a quick pipeline check, add `--timesteps 512` to training and `--starts-per-volume 2` to evaluation. Read the [configuration reference](docs/full_history_config_reference.md) for all fields and [the experiment guide](docs/full_history.md) for variants such as `baseline_config` (`plain47`), `attention17`, and `upstream_joint`. The paper-style trainer is documented in [the upstream workflow](docs/upstream.md) and uses [scripts/train_agent.py](scripts/train_agent.py) with its own JSON schema.

## Evaluate the pretrained Paper agent

Download `paper_s0_fold0_1300k.zip` from the [original Paper release](https://github.com/polly-mollyD/SEM-FASTGym-2.0/releases/tag/paper-s0-fold0-1300k) and save it under `outputs/`. Alternatively, the [Paper + Reserve release](https://github.com/polly-mollyD/SEM-FASTGym-2.0/releases/tag/paper-s0-fold0-1300k-reserve) includes the ONNX actor, evaluation code, and instructions for running from an extracted archive.

```powershell
Expand-Archive outputs/paper_s0_fold0_1300k.zip -DestinationPath outputs/paper_bundle
$paper = "outputs/paper_bundle/pretrained/paper_s0_fold0"
& $py -m sem_agent.evaluate --paper-onnx $paper --reserve --baselines hill_climb coordinate_sweep --output outputs/paper_eval
```

The evaluator loads these pretrained weights through `--paper-onnx`, then uses the same simulator and reporting as `--model`. The summary contains `paper_onnx`, `paper_onnx_reserve`, and the selected baselines. Omit `--reserve` for the original actor alone, or use `--baselines` with no names to evaluate only the Paper controllers. With no config override, Paper uses fold 0, seed 17, 64 starts per validation volume, a 50-frame budget, and a two-step synthetic margin.

The checkpoint was exported after 1.3 million training timesteps. It uses two image features, a 47-value trajectory representation, hidden layers `[64, 64, 32]` with tanh, and the 13 axis actions. Reserve uses the same ONNX weights. [Paper training configuration](configs/cv5_fold0_paper.json) · [Original checkpoint release](https://github.com/polly-mollyD/SEM-FASTGym-2.0/releases/tag/paper-s0-fold0-1300k)

| Controller | Exact STOP on 512 matched starts | Mean acquisitions on those starts | Exact STOP on all 4,288 starts on those volumes |
| --- | ---: | ---: | ---: |
| Paper ONNX | 435/512 (84.96%) | 22.92 | 3,682/4,288 (85.87%) |
| Paper ONNX + Reserve | 504/512 (98.44%) | 26.18 | 4,134/4,288 (96.41%) |

At a 25-frame budget (`--max-steps 25`), the same 512 starts give 333/512 (65.0%) for Paper ONNX and 453/512 (88.5%) with Reserve. The 1.3M export is also committed in [pretrained/paper_s0_fold0](pretrained/paper_s0_fold0/README.md), so a clone needs no release download.

The 512-start evaluation was reproduced through `sem_agent.evaluate`. The exhaustive column comes from the companion evaluation report. The original checkpoint was selected from seven runs on these validation volumes. Reserve was designed after reviewing the 512 scenarios. The exhaustive evaluation tests additional starting coordinates on the same volumes. These measurements establish simulator performance on fold 0. Generalization to new specimens and live microscope performance remain unverified.

## Inspect decisions and learning curves

Open `summary.csv` for exact and macro success and mean acquisition counts. Open `scenarios.json` for the ordered start manifest, and `<controller>.csv` for each episode's start, final position, and outcome. `<controller>.json` also contains the configured example traces with requested actions, applied moves and budget. For example, after running the Paper evaluation above:

```powershell
$result = Get-Content outputs/paper_eval/paper_onnx_reserve.json -Raw | ConvertFrom-Json
$result.episodes[0] | Select-Object volume_id, start_offset, final_offset, outcome, steps
$result.traces[0] | ConvertTo-Json -Depth 6
```

Trace positions are relative to the episode's starting coordinate. Episode starts and final positions are expressed relative to the expert setting. The initial image costs one acquisition. STOP costs none. A move beyond the synthetic margin yields `left_area`, an exhausted acquisition budget yields `truncated`, and an explicit STOP away from the expert position yields `wrong_stop`.

Use the checkpoint script to plot success and mean steps against training timesteps. PPO mode reads `checkpoints/ppo_<timesteps>_steps.zip` from the run directory and normally evaluates both train and validation. This example matches the default training configuration's checkpoint interval:

```powershell
& $py scripts/evaluate_checkpoints.py --run-dir outputs/my_run --max-timestep 32768 --interval 8192 --starts-per-volume 8 --reserve
& $py scripts/evaluate_checkpoints.py --run-dir outputs/paper_curve --max-timestep 1300000 --interval 50000 --split val --reserve --paper-onnx "1300000=$paper"
```

The script saves `checkpoint_evaluation.csv`, PNG and PDF charts, and individual benchmark artifacts. Repeat `--paper-onnx TIMESTEP=DIR` for every ONNX checkpoint you have. The Paper release provides the 1.3M export. Earlier points, including step 0, are marked missing until you supply their corresponding bundles. Comparing controllers requires identical starts, simulator margin, and acquisition budget. The upstream `onnx_all40` policy was trained on all 40 volumes and serves as an in-domain reference.

## Experiment records and development

```powershell
& $py -m sem_agent.train --config configs/full_history.json --owner Alex --hypothesis "A masked history policy improves exact STOP" --output outputs/team_run
& $py -m sem_agent.evaluate --model outputs/team_run/model.zip --primary --reserve --output outputs/team_run/validation
& $py -m pytest -q
```

Training records the resolved config, schema, run UUID, provenance, PPO counters and progress. `--primary` attaches the agreed evaluation of a completed run once and uses the base `ppo` metrics in the tracker. The Reserve results remain available in the same report. Follow [experiment recording](record_experiment_data.md) when adding a shared JSON to [experiments/](experiments/).

[sem_agent/](sem_agent/) contains the configurable policy and controller adapters. The [simulator](sem_fastgym/simulator.py) and [benchmark](sem_fastgym/benchmark.py) implement acquisition and scoring. This project builds on [SEM-FASTGym by Zhang et al.](https://github.com/zzy-kevin/SEM-FASTGym). See [CITATION.cff](CITATION.cff), [the MIT license](LICENSE), and the [CC BY 4.0 dataset](https://doi.org/10.5281/zenodo.25042491).
