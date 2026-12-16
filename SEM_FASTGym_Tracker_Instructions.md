# SEM-FASTGym experiment tracker: team and coding agent instructions

Use `SEM_FASTGym_Team_Tracker.xlsx` (or its converted shared Google Sheets version) as the experiment register. The main `Experiments` sheet has headers in row 5 and data from row 6. One row per training run, with one primary evaluation. Other sheets are documentation and fictional examples, never actual run data.

## 1 · Before training

Generate immutable run_id; add one row to Experiments; fill owner, hypothesis, actual architecture, actions, resolved training config, reward values, dataset split and target timesteps. Set Planned or Training. Record commit and resolved config path.

## 2 · During training

Update only your run_id. Record start timestamp UTC and actual progress from counters. Never manually estimate actual rollout or optimizer counts if instrumentation is missing.

## 3 · After training

Record actual timesteps, rollout cycles, optimizer calls, training wall seconds, UTC finish, hardware, checkpoint and status. Completed means training finished; it says nothing about evaluation success.

## 4 · After evaluation

Record primary protocol, scenario manifest, evaluation budget and margin. Count terminal outcomes from episode records and enter all five count columns in one write. Use official mean_steps/failure_distance/macro_success where available; verify pinned benchmark version. Save original evaluation JSON and episode records.

## 5 · Left area vs synthetic region

left_area = terminal exit beyond allowed simulation bounds, not entry into the synthetic margin. Example: measured [-3,3] plus margin=2 permits [-5,5]; +6 is terminal. Use returned terminal outcome, not coordinate guesses.

## 6 · Formula fields

Do not write exact success rate, out-of-bounds failure rate, wrong STOP rate, budget exhausted rate, results check or training time (hours). The workbook computes them. All four percentages remain blank until counts are valid. Status OK checks arithmetic only, not correctness of raw logs.

## 7 · Missing vs zero

Unknown/not collected = blank; explicit disabled component = None (text) or 0 only for confirmed numeric zero. Never use result.get(key, 0). All four counts must be present, integer and nonnegative; denominator must equal their sum and be positive.

## 8 · Reward convention

Costs are positive magnitudes subtracted in reward code; bonuses use actual signed values. If a cost is genuinely disabled use 0. If formula differs, document exact signs, normalization and terminal precedence in Full reward formula / rules.

## 9 · Multiple evaluations

The main row contains ONE primary evaluation, agreed by the team. Store additional folds/budgets/seeds in linked separate JSON/CSV artifacts (or a dedicated results table); do not silently replace primary results or average incompatible protocols.

## 10 · Shared Google Sheets

Upload and convert to native Google Sheets, share with team, test formulas/formatting after import. A single shared spreadsheet is authoritative. Use Sheets API and a team-approved authenticated writer. Do not edit synced .xlsx copies in parallel.

## 11 · Concurrent updates

Use a single writer or server-side lock for run registration and updates. Find immutable Run ID, reject duplicates, reserve a row, update only owned fields in one batch, never sort/insert rows while jobs are writing (use filter views). Retry with idempotent run_id; keep local logs if network fails.

## 12 · Capacity & extension

60 blank rows prepared. Add additional rows inside the Excel table or extend the sheet and copy calculated formulas and validation. In Google Sheets verify formula columns after adding rows. Do not append past prepared rows without installing the formulas.

## 13 · Official sources

https://github.com/zzy-kevin/SEM-FASTGym/blob/main/sem_fastgym/benchmark.py ; https://github.com/zzy-kevin/SEM-FASTGym/blob/main/sem_fastgym/simulator.py ; https://github.com/zzy-kevin/SEM-FASTGym/blob/main/sem_fastgym/rewards.py . Verify actual pinned version and mapping before writing.

## 14 · No secrets

Do not put API keys, credentials, private tokens, or service-account JSON in the sheet, logs, config artifacts or Git. Use access controls and environment variables.

## Agent contract

- Generate UUID once per run and persist it locally before the first write. Retries reuse it. New seed or retraining gets a new ID.
- Map stable field keys to exact headers using the dictionary below. Resolve headers by name, never fixed hardcoded column indexes. Abort on missing or duplicate required headers. Treat schema changes as migrations.
- Populate from resolved configuration and actual model (including every layer size and output head); record optimizer inside `rl_model`, not as a separate field. Do not infer settings from experiment titles.
- Store numeric values as numbers. Store text as RAW in Sheets API (not USER_ENTERED). Formula columns are managed by the workbook and must not be overwritten. Use UTC ISO 8601 strings and elapsed monotonic seconds.
- Use the exact terminal outcome from the simulator / benchmark record. If the pinned version uses different names or fields, explicitly map them after inspecting the code; log the mapping and source. Do not derive terminal outcome from distance or assume every failure is `left_area`.
- Counts must satisfy `n_episodes > 0`, `n_success + n_wrong_stop + n_left_area + n_truncated == n_episodes`, with all counts nonnegative integers. If an episode is aborted, missing, or has an unknown outcome, mark evaluation incomplete and do not publish rates as final.
- Where official aggregate rates are available, compare derived fractions to `exact_success`, `wrong_stop`, `left_area`, `truncated` within rounding tolerance. Use raw episode counts rather than rounding aggregate percentages to reconstruct counts. Fail validation on disagreement.
- `mean_steps` is the official counted acquisition metric, not optimizer updates, number of actions, or success-only average. Preserve the evaluator's counting convention. `failure_distance` is the official mean failed-episode distance; leave blank when undefined. Never default an absent metric to zero.
- Compare models only under identical primary evaluation protocol and scenario set. If training failed, do not claim evaluation completed.
- In shared Sheets, prefer one central writer/lock; API updates are not a transactional compare-and-swap. Use batch writes for all fields from one evaluation and verify after write. Avoid concurrent row reordering.
- Keep the full resolved configuration and raw results as artifacts referenced in the row. The spreadsheet is a human-readable summary, not the only copy of experimental data.

### Example evaluation adapter (pseudocode; verify actual record schema)

```python
from collections import Counter

# records: one terminal outcome per completed test episode.
# Extract these explicitly from the pinned evaluator, not guessed dict keys.
counts = Counter(terminal_outcomes)
allowed = {"success", "wrong_stop", "left_area", "truncated"}
assert set(counts) <= allowed
n = len(terminal_outcomes)
assert n > 0
assert n == expected_episode_count
assert n == summary["n_episodes"]

payload = {
    "n_episodes": n,
    "n_success": counts["success"],
    "n_wrong_stop": counts["wrong_stop"],
    "n_left_area": counts["left_area"],
    "n_truncated": counts["truncated"],
    "mean_acquisitions": summary["mean_steps"],
    "macro_success": summary["macro_success"],
    "failure_distance": summary["failure_distance"] if n > counts["success"] else None,
}
for outcome, key in {"success": "exact_success", "wrong_stop": "wrong_stop",
                     "left_area": "left_area", "truncated": "truncated"}.items():
    assert abs(counts[outcome] / n - summary[key]) <= 1e-6
# Write payload to the existing owned run_id in one batch.
# Never write the formula-derived fields.
```

`Counter` returns zero only for an absent category in a verified complete list of terminal records. This differs from defaulting a missing aggregate metric to zero.

### Field dictionary

| Field key | Exact spreadsheet header | Meaning | Source |
|---|---|---|---|
| `run_id` | Run ID | Unique immutable ID for one training run. New seed or retraining requires a new ID. | UUID generated by tracker |
| `owner` | Owner | Person responsible for training the model. | User / launch config |
| `experiment` | Experiment / hypothesis | Short human-readable title and what is being tested. | Experiment config |
| `status` | Status | Planned, Training, Completed, Failed, Cancelled. Completed means training finished, not that evaluation succeeded. | Training lifecycle |
| `success_rate` | Exact success rate | Successful STOP exactly at labeled optimum / all completed evaluation episodes. Calculated only when outcome counts are valid. | FORMULA: successful / evaluated |
| `mean_acquisitions` | Mean counted acquisitions | Mean official counted acquisitions across ALL evaluated episodes, including failures. Use upstream mean_steps; do not substitute policy calls or success-only average. Verify counter conventions for the pinned simulator. | benchmark.mean_steps |
| `failure_distance` | Mean failure distance | Mean Manhattan distance in lattice steps from final position to optimum over failed episodes only. Use benchmark definition, including its out-of-bounds handling. Blank if no failures. | benchmark.failure_distance |
| `left_area_rate` | Out-of-bounds failure rate | Fraction of episodes with terminal outcome left_area, NOT merely visiting synthetic images outside the recorded grid. | FORMULA: left_area episodes / evaluated |
| `wrong_stop_rate` | Wrong STOP rate | Fraction ending with STOP at an incorrect position. | FORMULA: wrong_stop episodes / evaluated |
| `truncated_rate` | Budget exhausted rate | Fraction ending because acquisition budget was exhausted (truncated). | FORMULA: truncated episodes / evaluated |
| `results_check` | Results check | Checks that all four outcome counts are nonnegative integers and sum to the positive episode total. Missing values are not zero. | FORMULA; do not write |
| `training_hours` | Training time (hours) | Elapsed training wall-clock seconds divided by 3600. Excludes evaluation; see timing definition. | FORMULA: training seconds / 3600 |
| `preprocessing` | Image preprocessing | Actual grayscale conversion, intensity normalization, filtering, resizing or no resize, and pixel-scale policy. | Training config / feature code |
| `quality_features` | Image quality metrics | Exact names and parameters of sharpness / astigmatism metrics, including scales, frequency bands, units. | Feature config / code |
| `structural_features` | Image content descriptors | Structural features such as HOG, Gabor, edge width, spectrum shape, with parameters. Explicit None if not used. | Feature config / code |
| `differential_features` | Between-image features | Features comparing images, references used, alignment, regularization and frequency masks. None if disabled. | Feature config / code |
| `normalization` | Feature normalization | How metrics are normalized: absolute, within-episode ratios, differences, clipping and training-only scaling. No test leakage. | Feature config / code |
| `feature_dims` | Feature / observation dimensions | Per-image feature count; per-history-row width; actual policy input shape or embedding width. Distinguish all three. | Actual tensor shapes |
| `memory` | Memory type & configuration | Encoder family and full settings: depth, hidden sizes, embedding, heads, dropout, pooling/masking, padding length if used. | Model config / actual module |
| `history` | History stored & length | Which data are stored; full episode or last K; whether actual position, action, flags, metrics, and remaining budget are included; what encoder sees. | Observation wrapper / config |
| `rl_model` | RL Model Architecture | Actual network architecture (not PPO): shared layers, actor/critic or Q layers with every hidden size, activation, output sizes; include optimizer and optimizer options in this cell per team convention. | Actual model / config |
| `rl_training_algorithm` | RL Training Algorithm | Learning method, e.g. PPO, Recurrent PPO, A2C, Double DQN. Not network architecture. | Training config |
| `action_space` | Action space & output heads | Exact output logits/heads and mapping to actions; joint vs single-axis. For MultiDiscrete([5,5,5,2]), 17 actor logits (5+5+5+2). | Actual action space / model |
| `delta_stop` | Delta ranges & STOP rule | Integer grid-step ranges for Z/X/Y; STOP precedence and zero move handling. Include any mask and inference selection. | Action decoder / wrapper |
| `learning_rate` | Learning rate | Initial or constant optimizer learning rate. Full schedule goes in Training settings. | Actual training config |
| `gamma` | Discount factor (gamma) | Reward discount per environment transition. | Actual training config |
| `training_settings` | Training settings | Remaining relevant algorithm hyperparameters: GAE lambda, entropy/value coefficients, clipping, max grad norm, LR schedule, advantage norm; DQN replay/exploration if applicable. Include exact values. | Actual training config |
| `n_envs` | Parallel environments | Number of environment instances used during training. | Actual training config |
| `rollout_steps` | Rollout steps / environment | PPO n_steps per environment before policy update; not total across envs. N/A for unrelated algorithms. | Actual training config |
| `batch_size` | Minibatch size | Training minibatch size. | Actual training config |
| `epochs` | Epochs / rollout | Number of passes over a PPO rollout. Not rollout iterations. Blank if not applicable. | Actual training config |
| `target_timesteps` | Target timesteps | Requested total environment transitions across all environments. | Launch config |
| `actual_timesteps` | Actual timesteps | Actual total environment transitions; may exceed target due to complete rollouts. Never copy target as actual. | Training counter |
| `actual_rollouts` | Actual rollout iterations | Actual PPO collect-and-train cycles; read logs. Not epochs or optimizer updates; not necessarily target/n_steps. | Training logs / counter |
| `optimizer_updates` | Actual optimizer updates | Actual optimizer.step calls; read instrumentation, do not infer if early stopping/skips unknown. | Training logs / counter |
| `seed` | Training seed | Random seed for training run. Record additional RNG seeds in config artifact. | Launch config |
| `split` | Train / validation / test split | Exact specimen/volume IDs or manifest path for splits. Note held-out specimens vs volumes; no test tuning. | Split manifest |
| `train_env` | Training simulator & budget | Pinned simulator version; open_world_margin; acquisition budget; start distribution; boundary rules; no hidden-boundary leakage. | Training env config |
| `shaping` | Distance metric & shaping | Exact distance metric and coefficient/normalization, including potential discount if used. | Reward config / code |
| `step_cost` | Step cost | Nonnegative magnitude subtracted per move/acquisition; specify event timing in formula. | Reward config |
| `center_bonus` | First center bonus | Signed reward for first reaching optimum; specify start/STOP behavior in full formula. | Reward config |
| `correct_stop` | Correct STOP reward | Reward added for STOP at exact optimum. | Reward config |
| `wrong_stop_cost` | Wrong STOP cost | Nonnegative fixed cost subtracted for STOP outside optimum. | Reward config |
| `wrong_stop_distance` | Wrong STOP distance cost | Nonnegative distance multiplier for wrong STOP; distance definition in formula. | Reward config |
| `left_area_cost` | Out-of-bounds cost | Nonnegative cost for terminal left_area, not simply entering synthetic margin. | Reward config |
| `truncation_cost` | Budget exhaustion cost | Nonnegative cost for truncated terminal episode. | Reward config |
| `invalid_action_cost` | Invalid action cost | Nonnegative cost for invalid action event if configured; define event. Zero only if explicitly disabled. | Reward config |
| `other_rewards` | Other rewards / penalties | Every remaining term and coefficient, including repeat visits, zero moves, synthetic image penalties; write None if no extra terms. | Reward config / code |
| `reward_formula` | Full reward formula / rules | Exact piecewise reward, sign convention, event precedence, additive vs replacement terms, one-time bonus and terminal cases. Include code path if lengthy. | Reward code / resolved config |
| `eval_protocol` | Evaluation protocol / scenario set | Primary test protocol ID, scenario manifest/fold, held-out split, eval seed, deterministic/stochastic policy, benchmark version. Compare only identical protocols. | Evaluation config / manifest |
| `eval_env` | Evaluation simulator & budget | Simulator version, margin, max_steps/acquisition budget, boundary mode; record original vs modified environment. | Evaluation config |
| `n_episodes` | Evaluated episodes | Number of completed evaluation episodes; denominator for all four outcomes. Aborted evaluation is incomplete. | benchmark.n_episodes / episode logs |
| `n_success` | Successful episodes | Count of terminal outcome success (exact optimal STOP). | Count episode outcomes success |
| `n_wrong_stop` | Wrong STOP episodes | Count of terminal outcome wrong_stop. | Count episode outcomes wrong_stop |
| `n_left_area` | Out-of-bounds episodes | Count of terminal outcome left_area. For a 7^3 measured grid with margin=2, e.g. reaching coordinate +6 relative to hidden optimum ends episode. Synthetic margin entry alone does not count. | Count episode outcomes left_area |
| `n_truncated` | Budget exhausted episodes | Count of terminal outcome truncated (budget exhausted). | Count episode outcomes truncated |
| `macro_success` | Macro success rate | Mean of per-volume success rates with equal weight per volume; not micro success rate. Blank if unavailable. | benchmark.macro_success |
| `mean_success_acq` | Mean acquisitions (successes) | Mean counted acquisitions for successful episodes only; blank if no successful episodes. | Episode logs |
| `eval_seconds` | Evaluation time (seconds) | Total wall-clock duration of this primary evaluation, not training time. | Evaluation timer |
| `started` | Training start (UTC) | ISO 8601 UTC timestamp at training start; include Z suffix. | Runtime clock |
| `finished` | Training finish (UTC) | ISO 8601 UTC timestamp at training end, including failure if applicable. | Runtime clock |
| `training_seconds` | Training time (seconds) | Measured elapsed wall-clock seconds from training start to finish, including training overhead, excluding separate evaluation. Prefer monotonic timer. | Runtime timer |
| `hardware` | Hardware & software | CPU/GPU, device, framework/version and relevant worker settings. | Runtime environment |
| `git_config` | Git commit & config | Commit SHA and path/URI to resolved configuration; include dataset/version manifest; exact config is authoritative. | Git + config artifact |
| `artifacts` | Checkpoint / logs / results | Paths/URLs to checkpoint, training logs, evaluation JSON, per-episode outcomes and optional other evaluations. Do not include secrets. | Run artifacts |
| `notes` | Notes / errors | Deviations, missing fields, failures, observations; mention any nonstandard protocol or incomplete results. | Owner / tracker |

All examples are fictional. No training or evaluation was run when making this template. Upstream field names follow the previously discussed SEM-FASTGym benchmark; the coding agent must verify the exact pinned revision.
