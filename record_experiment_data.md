# Recording SEM-FASTGym experiments in JSON

The shared experiment registry is the Git directory [experiments/](experiments/).
Keep one UTF-8 JSON object per training run. Follow the structure of
[attention17-seed0.json](experiments/attention17-seed0.json). Its numbers,
UUID, owner and paths belong to that specific run.

## Run lifecycle

1. Before an authorized training run, record the owner, hypothesis, variant,
   seed, data split, intended budget and agreed primary evaluation. Choose a
   fresh directory under `outputs/`. For a logging-only request, use the existing
   artifacts. Never start or repeat training to fill missing fields.
2. Use `python -m sem_agent.train` with `--output`, `--owner` and `--hypothesis`
   plus the requested configuration. Training creates `tracker.json` before
   learning. Keep its UUID through retries, evaluation and publication. A new
   seed or retraining gets a new UUID. For other trainers persist a UUID once
   before starting. Use null and explain missing metadata when unavailable.
3. During training keep local snapshots and logs. Record actual transitions,
   completed collect-and-train cycles and optimizer step calls independently.
   Measure elapsed seconds with a monotonic clock and timestamps in UTC ending
   in Z. Preserve the resolved configuration, code revision, source digest,
   dataset manifest digest, software and hardware. Document local code changes.
4. Record the terminal training status even on failure or cancellation.
   Completed describes training. For an authorized primary evaluation use
   `python -m sem_agent.evaluate --model outputs/RUN/model.zip --primary --output outputs/RUN/validation`.
   Keep the benchmark JSON and individual outcomes. Store additional protocols
   separately and reference them in `tracker.artifacts`. Preserve the agreed primary.
5. Assemble the shared JSON from the files below. The training and evaluation
   commands produce local artifacts. The agent assembles and verifies the Git
   record as a separate step. Include failed and cancelled experiments with
   their available artifacts and a short error description. Exclude fixture
   runs, tests and fictional examples unless specifically requested.

## Version 1 record

| JSON path | Source and type |
| --- | --- |
| `format_version` | Integer 1 |
| `run_id` | UUID copied from `tracker.run_id` |
| `variant` | Resolved variant name or null for the default |
| `notes` | Context, limitations, deviations, missing data and artifact locations |
| `tracker` | Object from `tracker.json`, using the field dictionary below |
| `config` | Resolved training `config.json`, including volumes, rewards and model settings |
| `schema` | `schema.json` with ordered features, memory layout and action encoding |
| `training` | `training.json` with provenance, device, timing and measured transitions |
| `progress` | Ordered array from `progress.csv`, preserving metric names, numeric types and nulls for missing metrics |
| `validation.config` | Resolved primary evaluation configuration, including CLI overrides |
| `validation.checkpoint` | `checkpoint.json` with UUID, SHA-256, revision and transitions |
| `validation.scenarios` | Ordered `scenarios.json` array with starts, seed, budget and margin |
| `validation.controllers.<name>.summary` | Entry for that controller from `summary.json` |
| `validation.controllers.<name>.episodes` | All episode records from `<name>.json` |
| `validation.controllers.<name>.traces` | Saved traces from the same file, preserving the configured sample size |
| `validation.controllers.<name>.counts_and_means` | Output of `sem_agent.tracker.evaluation_fields(summary, episodes, expected)` |

Include every evaluated controller under its actual name. Only the trained
agent's primary metrics populate `tracker`. Use `validation: null` for pending
or incomplete evaluation and explain failures in notes. Preserve partial
artifacts locally. Use null for unavailable sections. Represent measured zeros
as numbers and unknown or undefined metrics as null or omitted keys.
Keep JSON finite and reject duplicate keys. Exclude credentials and private
tokens. Keep model binaries, dataset files and raw working directories local.

## Validate before publishing

- Check UUID consistency across the record, tracker, training metadata and
  checkpoint. Verify checkpoint SHA-256 and actual transition counts when available.
- Derive the expected episode count independently from the split, volume sizes
  and starts per volume. Match every controller's ordered volume IDs and starts
  to the scenario manifest. Verify the pinned evaluator in
  [benchmark.py](sem_fastgym/benchmark.py) and [simulator.py](sem_fastgym/simulator.py).
- Count the four terminal outcomes directly. Only a terminal exit counts as
  `left_area`. Entering the synthetic margin alone is allowed. Require a positive
  integer total equal to the sum of all four nonnegative integer counts.
  Compare fractions with official rates within 1e-6. Unknown outcomes, missing
  episodes or disagreements make evaluation incomplete. Keep final metrics unset.
- Use official `mean_steps` across all episodes, `macro_success` across volumes
  and `failure_distance` across failures. Omit failure distance when every
  episode succeeds and success-only mean when none succeed. Compare like protocols.
- The six derived fields below are computed on read. Store their source values
  in `tracker`. Preserve official rates in controller summaries.
- Check [reward code](sem_agent/rewards.py) against the resolved configuration.
  Record costs as positive magnitudes, signed bonuses and exact terminal precedence.

## Git workflow

Search existing JSON files by top-level UUID first. Update the same file on
retry or when attaching the primary evaluation. For a new run use
`experiments/<variant>-seed<seed>-<uuid>.json`. Keep existing filenames.
Reject duplicate UUIDs and conflicting primary results. Write through a temporary
file, parse it back, verify the checks above and replace the target atomically.
Review the diff and stage only the intended record for publication. Commit and
push to the agreed branch when authorized. Verify the remote commit and report
the file link, UUID, status, counts and missing fields. If publication is pending,
report the local path. Resolve concurrent changes by UUID before retrying.

## Tracker field dictionary

| JSON key | Label | Meaning | Source |
|---|---|---|---|
| `run_id` | Run ID | Unique immutable ID for one training run. New seed or retraining requires a new ID. | UUID generated by tracker |
| `owner` | Owner | Person responsible for training the model. | User / launch config |
| `experiment` | Experiment / hypothesis | Short human-readable title and what is being tested. | Experiment config |
| `status` | Status | Planned, Training, Completed, Failed, Cancelled. Completed means training finished. | Training lifecycle |
| `success_rate` | Exact success rate | Successful STOP exactly at labeled optimum / all completed evaluation episodes. Calculated only when outcome counts are valid. | Derived from successful / evaluated |
| `mean_acquisitions` | Mean counted acquisitions | Mean official counted acquisitions across ALL evaluated episodes, including failures. Use upstream mean_steps. Do not substitute policy calls or success-only average. Verify counter conventions for the pinned simulator. | benchmark.mean_steps |
| `failure_distance` | Mean failure distance | Mean Manhattan distance in lattice steps from final position to optimum over failed episodes only. Use benchmark definition, including its out-of-bounds handling. Omit if no failures. | benchmark.failure_distance |
| `left_area_rate` | Out-of-bounds failure rate | Fraction of episodes with terminal outcome left_area, excluding visits to synthetic images outside the recorded grid. | Derived from left_area episodes / evaluated |
| `wrong_stop_rate` | Wrong STOP rate | Fraction ending with STOP at an incorrect position. | Derived from wrong_stop episodes / evaluated |
| `truncated_rate` | Budget exhausted rate | Fraction ending because acquisition budget was exhausted (truncated). | Derived from truncated episodes / evaluated |
| `results_check` | Results check | Checks that all four outcome counts are nonnegative integers and sum to the positive episode total. Missing values are not zero. | Derived from terminal counts |
| `training_hours` | Training time (hours) | Elapsed training wall-clock seconds divided by 3600. Excludes evaluation. See timing definition. | Derived from training seconds / 3600 |
| `preprocessing` | Image preprocessing | Actual grayscale conversion, intensity normalization, filtering, resizing or no resize, and pixel-scale policy. | Training config / feature code |
| `quality_features` | Image quality metrics | Exact names and parameters of sharpness / astigmatism metrics, including scales, frequency bands, units. | Feature config / code |
| `structural_features` | Image content descriptors | Structural features such as HOG, Gabor, edge width, spectrum shape, with parameters. Explicit None if not used. | Feature config / code |
| `differential_features` | Between-image features | Features comparing images, references used, alignment, regularization and frequency masks. None if disabled. | Feature config / code |
| `normalization` | Feature normalization | How metrics are normalized: absolute, within-episode ratios, differences, clipping and training-only scaling. No test leakage. | Feature config / code |
| `feature_dims` | Feature / observation dimensions | Per-image feature count. Per-history-row width. Actual policy input shape or embedding width. Distinguish all three. | Actual tensor shapes |
| `memory` | Memory type & configuration | Encoder family and full settings: depth, hidden sizes, embedding, heads, dropout, pooling/masking, padding length if used. | Model config / actual module |
| `history` | History stored & length | Which data are stored. Full episode or last K. Whether actual position, action, flags, metrics, and remaining budget are included. What encoder sees. | Observation wrapper / config |
| `rl_model` | RL Model Architecture | Actual network architecture including shared layers, actor/critic or Q layers with every hidden size, activation, output sizes. Include optimizer and optimizer options in this field per team convention. | Actual model / config |
| `rl_training_algorithm` | RL Training Algorithm | Learning method, e.g. PPO, Recurrent PPO, A2C, Double DQN. Not network architecture. | Training config |
| `action_space` | Action space & output heads | Exact output logits/heads and mapping to actions. Joint vs single-axis. For MultiDiscrete([5,5,5,2]), 17 actor logits (5+5+5+2). | Actual action space / model |
| `delta_stop` | Delta ranges & STOP rule | Integer grid-step ranges for Z/X/Y. STOP precedence and zero move handling. Include any mask and inference selection. | Action decoder / wrapper |
| `learning_rate` | Learning rate | Initial or constant optimizer learning rate. Full schedule goes in Training settings. | Actual training config |
| `gamma` | Discount factor (gamma) | Reward discount per environment transition. | Actual training config |
| `training_settings` | Training settings | Remaining relevant algorithm hyperparameters: GAE lambda, entropy/value coefficients, clipping, max grad norm, LR schedule, advantage norm. DQN replay/exploration if applicable. Include exact values. | Actual training config |
| `n_envs` | Parallel environments | Number of environment instances used during training. | Actual training config |
| `rollout_steps` | Rollout steps / environment | PPO n_steps per environment before policy update. N/A for unrelated algorithms. | Actual training config |
| `batch_size` | Minibatch size | Training minibatch size. | Actual training config |
| `epochs` | Epochs / rollout | Number of passes over a PPO rollout. Omit if not applicable. | Actual training config |
| `target_timesteps` | Target timesteps | Requested total environment transitions across all environments. | Launch config |
| `actual_timesteps` | Actual timesteps | Actual total environment transitions. May exceed target due to complete rollouts. Never copy target as actual. | Training counter |
| `actual_rollouts` | Actual rollout iterations | Actual PPO collect-and-train cycles. Read logs. | Training logs / counter |
| `optimizer_updates` | Actual optimizer updates | Actual optimizer.step calls. Read instrumentation, do not infer if early stopping/skips unknown. | Training logs / counter |
| `seed` | Training seed | Random seed for training run. Record additional RNG seeds in config artifact. | Launch config |
| `split` | Train / validation / test split | Exact specimen/volume IDs or manifest path for splits. Note held-out specimens vs volumes. No test tuning. | Split manifest |
| `train_env` | Training simulator & budget | Pinned simulator version, open_world_margin, acquisition budget, start distribution and boundary rules. | Training env config |
| `shaping` | Distance metric & shaping | Exact distance metric and coefficient/normalization, including potential discount if used. | Reward config / code |
| `step_cost` | Step cost | Nonnegative magnitude subtracted per move/acquisition. Specify event timing in formula. | Reward config |
| `center_bonus` | First center bonus | Signed reward for first reaching optimum. Specify start/STOP behavior in full formula. | Reward config |
| `correct_stop` | Correct STOP reward | Reward added for STOP at exact optimum. | Reward config |
| `wrong_stop_cost` | Wrong STOP cost | Nonnegative fixed cost subtracted for STOP outside optimum. | Reward config |
| `wrong_stop_distance` | Wrong STOP distance cost | Nonnegative distance multiplier for wrong STOP. Distance definition in formula. | Reward config |
| `left_area_cost` | Out-of-bounds cost | Nonnegative cost for terminal left_area, not simply entering synthetic margin. | Reward config |
| `truncation_cost` | Budget exhaustion cost | Nonnegative cost for truncated terminal episode. | Reward config |
| `invalid_action_cost` | Invalid action cost | Nonnegative cost for invalid action event if configured. Define event. Zero only if explicitly disabled. | Reward config |
| `other_rewards` | Other rewards / penalties | Every remaining term and coefficient, including repeat visits, zero moves, synthetic image penalties. Write None if no extra terms. | Reward config / code |
| `reward_formula` | Full reward formula / rules | Exact piecewise reward, sign convention, event precedence, additive vs replacement terms, one-time bonus and terminal cases. Include code path if lengthy. | Reward code / resolved config |
| `eval_protocol` | Evaluation protocol / scenario set | Primary test protocol ID, scenario manifest/fold, held-out split, eval seed, deterministic/stochastic policy, benchmark version. Compare only identical protocols. | Evaluation config / manifest |
| `eval_env` | Evaluation simulator & budget | Simulator version, margin, max_steps/acquisition budget, boundary mode. Record original vs modified environment. | Evaluation config |
| `n_episodes` | Evaluated episodes | Number of completed evaluation episodes. Denominator for all four outcomes. Aborted evaluation is incomplete. | benchmark.n_episodes / episode logs |
| `n_success` | Successful episodes | Count of terminal outcome success (exact optimal STOP). | Count episode outcomes success |
| `n_wrong_stop` | Wrong STOP episodes | Count of terminal outcome wrong_stop. | Count episode outcomes wrong_stop |
| `n_left_area` | Out-of-bounds episodes | Count of terminal outcome left_area. For a 7^3 measured grid with margin=2, reaching coordinate +6 relative to hidden optimum ends episode. Synthetic margin entry alone does not count. | Count episode outcomes left_area |
| `n_truncated` | Budget exhausted episodes | Count of terminal outcome truncated (budget exhausted). | Count episode outcomes truncated |
| `macro_success` | Macro success rate | Mean of per-volume success rates with equal weight per volume. Omit if unavailable. | benchmark.macro_success |
| `mean_success_acq` | Mean acquisitions (successes) | Mean counted acquisitions for successful episodes only. Omit if no successful episodes. | Episode logs |
| `eval_seconds` | Evaluation time (seconds) | Total wall-clock duration of this primary evaluation, not training time. | Evaluation timer |
| `started` | Training start (UTC) | ISO 8601 UTC timestamp at training start. Include Z suffix. | Runtime clock |
| `finished` | Training finish (UTC) | ISO 8601 UTC timestamp at training end, including failure if applicable. | Runtime clock |
| `training_seconds` | Training time (seconds) | Measured elapsed wall-clock seconds from training start to finish, including training overhead, excluding separate evaluation. Prefer monotonic timer. | Runtime timer |
| `hardware` | Hardware & software | CPU/GPU, device, framework/version and relevant worker settings. | Runtime environment |
| `git_config` | Git commit & config | Commit SHA and path/URI to resolved configuration. Include dataset/version manifest. Exact config is authoritative. | Git + config artifact |
| `artifacts` | Checkpoint / logs / results | Paths/URLs to checkpoint, training logs, evaluation JSON, per-episode outcomes and optional other evaluations. Do not include secrets. | Run artifacts |
| `notes` | Notes / errors | Deviations, missing fields, failures, observations. Mention any nonstandard protocol or incomplete results. | Owner / tracker |
