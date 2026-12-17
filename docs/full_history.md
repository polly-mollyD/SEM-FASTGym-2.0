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

[`configs/full_history.json`](../configs/full_history.json) is the default.
Edit it directly or select a named preset with `--variant NAME`. The detailed
field reference, including inline per-group `absolute`/`first`/`previous`
selection, memory defaults, variants, actions and evaluation settings, is in the
[full-history configuration reference](full_history_config_reference.md).

## Evaluation outputs

Each evaluation saves its ordered scenario manifest, resolved config, controller
summaries, episode records, and configured sample traces under the output directory.
The [configuration reference](full_history_config_reference.md) documents evaluation
options; compare manifests before interpreting results across runs.
                   open_world_margin=cfg.open_world_margin)
sim.reset(seed=0)
print(controller(sim))
```
