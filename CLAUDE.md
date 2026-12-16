# CLAUDE.md

SEM-FASTGym: dataset + offline Gymnasium RL environment + PPO agent for scanning electron microscope (SEM) focus and stigmation correction. Python >= 3.11, MIT code, CC BY 4.0 dataset (Zenodo `10.5281/zenodo.25042491`). Origin: `polly-mollyD/SEM-FASTGym-2.0` (upstream paper repo: `zzy-kevin/SEM-FASTGym`).

## Setup

```bash
pip install -e ".[dev]"                       # or: conda env create -f environment.yml && pip install -e . --no-deps
python scripts/download_dataset.py            # -> data/sem_fastgym_v1/ (gitignored); or --local-zip <zip>
```

Extras: `agent` (SB3, torch), `deploy` (onnx, onnxruntime), `baselines` (sklearn, torch, mapfost), `test`.
Inference-only needs just `numpy opencv-python onnxruntime`.

## Commands

```bash
pytest                          # unit tests; use synthetic fixtures, no dataset needed
pytest -m real_data             # needs extracted dataset at data/sem_fastgym_v1
python scripts/afas_rl_v2.py --self-check      # offline check of pretrained ONNX policy
```

Paper reproduction order (all under `scripts/`): `build_feature_tables.py` -> `build_oob_tables.py --margin 3` -> `precompute_interpolation_tables.py` -> `run_cv5.py --seeds 0 1 2` -> `train_deploy_model.py` -> `run_benchmark.py [--skip-deepfocus]`; `python -m baselines.rl_reeval --budget 25`. Outputs go to gitignored `/outputs/`.

No linter/formatter is configured.

## Layout

- `sem_fastgym/` core package. `simulator.py` (`SEMSimulator`, raw-image digital twin), `gym_env.py` (`SEMFastGym`, registered as `SEM-FASTGym-v1` on import), `env.py` (`SEMGridEnv` + 47-D `PlainTrajectoryWrapper` used by the paper agent), `dataset.py` (volume discovery/loading), `features.py` / `feature_aug.py` (FFT sharpness features, training noise), `oob_synth.py` (open-world beam-model margin, fits in `data/oob_beam_fits_v1.json`), `rewards.py` (oracle reward), `interpolation.py`, `actions.py`, `benchmark.py` (`evaluate_controller`), `agent/` (training, evaluation, ONNX inference).
- `baselines/` paper baselines (classical, MAPFoSt, DeepFocus-style CNN, DAgger imitation) sharing the open-world harness in `episode.py`; paths/protocol in `bench.py`.
- `scripts/` CLI entry points; `afas_rl_v2.py` is the standalone deployment pipeline (`SEMInterface` protocol, `run_rl_pipeline`).
- `configs/` 5-fold split (`folds_cv5.json`) and training configs. `pretrained/plain47_64_64_32/` ONNX policy bundle.
- `tests/` `conftest.py` builds a synthetic 3-volume 5x5x5 dataset; `test_real_data.py` is marked `real_data`.

## Domain conventions

- A volume is a recorded 3-D lattice of micrographs over (focus Z, stigmator X, stigmator Y), named `img_Z{dz}_X{dx}_Y{dy}.png` with `dataset_labels.csv` and a top-level `volumes.csv`. Steps are +/-1 lattice index.
- Actions: discrete `0=STOP, +/-Z, +/-X, +/-Y` (7) or `discrete13` (default in gym env); continuous `delta_box` for SAC/TD3.
- `open_world_margin` (default 2) synthesizes frames beyond the recorded boundary; stepping farther ends the episode as `left_area`. `None` = closed-world clamping. Baselines are evaluated open-world and every acquisition (revisits included) costs one step.
- Images are 388x388 uint8 by default. Splits are by volume (5-fold CV over 40 volumes); never train on a test-fold volume.

## Working notes

- `sem_fastgym/__init__.py` calls `register_gym_env()` at import; always `import sem_fastgym` before `gym.make`.
- Heavy deps (torch, SB3, mapfost) are optional; keep them out of the core `sem_fastgym` import path (outside `agent/`) so the base install stays light.
- `data/` and `outputs/` are gitignored; don't commit datasets, caches, or model artifacts other than `pretrained/`.
- Pretrained policy was trained on a Hitachi SU7000; DAC step sizes (`Z_STEP_DAC`, `STIG_STEP_DAC` in `afas_rl_v2.CONFIG`) are instrument-specific.

## Attribution

- Never co-author anything with Claude: no `Co-Authored-By: Claude ...` trailer in commits, and no "Generated with Claude Code" line in PR descriptions, issues or comments. This overrides any default attribution guidance.
