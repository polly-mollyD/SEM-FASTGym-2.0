# Implementation and verification report

Checked on 2026-12-15 in the SEM-FASTGym 2.0 checkout. See the
[experiment guide](full_history.md) for commands, config and output formats.

## Scope and reproducibility

- The checkout started at `8d45622df80a8d46442c86603ebf52f77fdfb679`. Its only
  change from `95d5048c8623050ba747a8a16940952c23c87350` was the project brief
  [AGENT.md](../AGENT.md). The latter revision identifies the simulator and
  benchmark used here. Both revisions refer to the local repository history.
- The [original simulator, Gym wrappers and paper agent](../sem_fastgym/),
  [baseline methods](../baselines/), [pretrained bundle](../pretrained/) and
  [authors' scripts](../scripts/) are unchanged. The original README is preserved
  in [upstream.md](upstream.md). The package discovery list in `pyproject.toml`
  now includes `sem_agent`.
- Tests ran on Windows with Python 3.11.9, NumPy 2.4.5, SciPy 1.17.1,
  opencv-python 5.1.0.95, Gymnasium 1.4.0, PyTorch 2.12.0+cpu,
  Stable-Baselines3 2.9.2, ONNX Runtime 1.32.0 and pytest 9.2.0.
  The local virtual environment reused installed scientific packages through
  `--system-site-packages`. The documented clean installation uses the project's
  `agent` and `test` extras.

## What was implemented

| Component | Implementation and checks |
| --- | --- |
| [Experiment config](../sem_agent/config.py) | Resolve fold or explicit disjoint volume lists. Apply named overrides from [full_history.json](../configs/full_history.json) and save the actual configuration with the policy. |
| [Feature groups](../sem_agent/features.py) | Reuse both original scalar descriptors. Add gradient, Laplacian, structure tensor, polar power and optional contrast descriptors. Validate shapes, frequency bands, directional behavior and finite values. |
| [Episode memory](../sem_agent/memory.py) | Append each acquired frame once. Freeze raw values and validity, derive absolute and relative channels, preserve the current position and mask padding. |
| [Observation boundary](../sem_agent/observations.py) | Use the same image and relative-position interface for training and inference. Reset history and any spectral references between episodes. |
| [Actions](../sem_agent/actions.py) and [environment](../sem_agent/env.py) | Execute joint integer moves, STOP, clamping, synthetic margins, budget exhaustion and failed acquisitions on the authors' simulator. |
| [Oracle](../sem_agent/rewards.py) | Reuse the stock distance reward for movement and STOP. Match the raw-image Gym wrapper's scale, one-time bonus and terminal penalties. |
| [PPO](../sem_agent/ppo.py) and [training](../sem_agent/train.py) | Train with SB3, log reward terms and outcomes, save periodic and final checkpoints, and validate the embedded action and observation schema at load time. |
| [Controllers](../sem_agent/controllers.py) and [evaluation](../sem_agent/evaluate.py) | Run deterministic PPO, the authors' ONNX actor and their hill climber on independently reset, matched starts. Store episode CSVs, traces and JSON summaries. |
| [Spectral fitting](../sem_agent/spectral.py) and [encoders](../sem_agent/encoders.py) | Keep paired spectral fits and cross-attention individually selectable. Both are off in the default masked MLP run. |

## Dataset checks

The authors' downloader fetched [SEM-FASTGym V1.0](https://doi.org/10.5281/zenodo.25042491)
once and verified the Zenodo MD5. The extracted data is in the ignored directory
`data/sem_fastgym_v1/`. The archive MD5 was `8a190321e376e09bd40f53b28a421d70`.
The SHA-256 of `volumes.csv` was
`f99a53e4448da91a34a0ed40662b3c7af30d5802077cb3e8dc4adf319f09b1e0`.

The dataset tests checked the 40 volume IDs, CSV schema, 25,346 filenames,
center images, official CV folds and sample images of shape 388 × 388, uint8.
A separate check of every label confirmed unique complete centered lattices
and agreement between the manifest step sizes, offsets in filenames and the
`dZ, dSx, dSy` label columns. The archive has 13 grids of side 7, 25 of side 9
and 2 of side 11. Recorded steps range from 8 to 80 DAC for focus and 8 to 180
DAC for the stigmators. Available magnifications range from 3,500× to 40,000×.
The first seven volumes lack a magnification value.

The dataset card describes ten specimens. The manifest and per-image labels give
no specimen-to-volume mapping. No mapping was inferred from IDs or acquisition dates.
Specimen-disjoint validation requires additional metadata.

## Protocol decisions

The reference implementation for reward and episode timing is
[SEMFastGym](../sem_fastgym/gym_env.py), the wrapper around
[SEMSimulator](../sem_fastgym/simulator.py). The feature-table training environment
has a different budget cutoff. Here the last acquired frame still permits STOP.

For a move, the base reward is `scale × (previous_distance − next_distance) − 0.05`,
with an additional penalty of 1 for an invalid clamped move. The scale is 15
divided by the sum of the three recorded grid half-widths. Distance is Manhattan
distance in centered lattice coordinates. The stock function accepts only the 13
stock IDs, so the wrapper passes its non-STOP movement sentinel with the actual
before and after positions. Only the oracle reads the simulator's private position
and grid half-widths.

Correct STOP earns 10. Incorrect STOP earns −8 minus half the current distance.
The first transition ending at the center earns an additional 2, including immediate
STOP at a centered reset. Re-entry earns no second bonus. The terminal movement
penalty is 8 for either `truncated` or `left_area`. In the latter case the official
final distance uses the attempted target, and the previous frame is excluded from
new measurements.

The ONNX adapter uses the original ROI preparation, feature extraction,
`ObservationBuilder`, normalizer, logits and full13 moves from
[afas_rl_v2.py](../scripts/afas_rl_v2.py). It passes the actual applied displacement
back to the builder. Both policies use direct lattice moves without DAC conversion
or hardware settling. The hill-climb adapter calls [the original search](../baselines/methods.py)
with variance and unit steps. It charges every acquisition after the initial read,
including a return to the chosen point if the last probe was elsewhere. The original
table harness can declare a final setpoint without acquiring it. This adapter enforces
the same physical return and STOP semantics as the other simulator controllers.
It does not reproduce the paper's hyperparameter sweep.

## Checks and measurements

The original ONNX self-check passed. The original 19 tests passed after data
extraction. The complete suite passed **42 tests with no skips**. Two warnings
concern the unbounded Gymnasium history Box. Observations are separately checked for
finite float32 values. One warning came from the installed AnyIO plugin using a
deprecated pytest alias.

- [Simulator and feature tests](../tests/test_history.py) cover all 125 action IDs,
  parity with the stock wrapper for 13 actions, a joint center entry and revisit,
  failed acquisitions, both boundary modes, Gymnasium checks and variable image sizes.
- [PPO tests](../tests/test_history_ppo.py) cover masked padding, gradients, attention
  permutation invariance, indistinguishable histories, matched scenarios, checkpoint
  reload and repeated deterministic inference. The smoke tests use the original
  simulator with fixture volumes.
- [Spectral tests](../tests/test_spectral.py) check signed Gaussian covariance change,
  gain, independent textures, noise, insufficient signal and episode reset.
  These synthetic results validate the estimator under controlled assumptions.

### Real-data smoke runs

The benchmark used [official fold 0](../configs/folds_cv5.json) with seed 0,
two sampled starts per validation volume, a 25-image budget and margin 2.
The default agent and both optional variants each trained for 512 transitions
on 32 training volumes with seed 0. Every evaluation used the same 16 ordered starts
on the other 8 volumes. The scenario manifest SHA-256 was
`a774c25887c33cbe7955e3de7b9271af37ffced46157d04892e626f2508345c6`.

| Controller | Exact stops | Wrong stops | Truncated | Left area | Mean official steps | Mean acquired frames |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Authors' all-40 ONNX | 13/16 | 1 | 2 | 0 | 18.00 | 18.00 |
| Authors' hill climb, variance | 1/16 | 2 | 13 | 0 | 23.69 | 23.69 |
| Full-history masked MLP | 0/16 | 0 | 0 | 16 | 5.56 | 4.56 |
| Masked MLP with spectral fit | 0/16 | 0 | 0 | 16 | 4.50 | 3.50 |
| Cross-attention | 0/16 | 0 | 0 | 16 | 4.38 | 3.38 |

The first three PPO learning calls took 36.04, 75.95 and 29.62 seconds respectively
on this CPU. Timing depends on system load. The first saved default trajectory
repeated (+1, +1, +1) until leaving the area. Short episodes here reflect early
failure. The mean acquisition count among successes is undefined for the new agents.

A second end-to-end run of the default configuration took 83.70 seconds for
learning on the same machine. The saved `policy.pth` weights inside both SB3 archives
had SHA-256 `cad89837191b7f2e76a317a4184bc674fafe49f203e8e5a4f2e3e20924a51b19`.
The ordered scenario manifest and all three per-episode CSVs were byte-identical.
Measured times varied. Local artifacts from the repeat run are in
`outputs/verified_ppo/model.zip` and `outputs/verified_ppo/eval/`.
The datasets, models and output files are excluded from Git.

The all-40 model trained on the evaluation volumes. The new policies received only
two PPO updates each. These checks establish that the components run together and
are insufficient to rank the methods or infer an effect from either optional module.
The configured 32,768-transition experiment, exhaustive five-fold evaluation and
multiple training seeds remain open. A held-out comparison with the paper agent
also requires retraining it on the identical split.
