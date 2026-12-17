# SEM-FASTGym 2.0: `sem_agent` Configuration Reference

Verified against the current workspace, including the `plain47` encoder
integration. PPO kwargs were checked against Stable-Baselines3 2.9.2.

This guide covers [`configs/full_history.json`](../configs/full_history.json), the full-history PPO configuration used by `sem_agent`.
It does **not** cover `configs/deploy_all40.json` or
`configs/cv5_plain47_64_64_32.json`; those belong to other training pipelines
and use different schemas.

> **Important:** Train a new model after changing its features, memory,
> `max_steps`, encoder, or actions. A saved policy contains the configuration
> and input schema it was trained with.

## Start here: active configuration vs. available options

This guide separates three different things:

1. **Current base configuration** — the values used when training without
   `--variant`. The JSON below is the active base config; the named variants
   are deliberately omitted because they are alternatives, not active settings.
2. **Available options** — the later sections list what each field accepts.
   These are not all enabled at once.
3. **Variants** — named bundles of overrides. A variant is used only when
   explicitly selected with `--variant NAME`.

### Current base configuration

This is the effective base configuration from `configs/full_history.json`,
excluding the separate `variants` catalogue:

```json
{
  "dataset_root": "data/sem_fastgym_v1",
  "split": {
    "file": "configs/folds_cv5.json",
    "fold": 0
  },
  "max_steps": 25,
  "open_world_margin": 2,
  "features": [
    {
      "name": "registry",
      "groups": ["U01"]
    }
  ],
  "spectral_fit": null,
  "actions": {
    "mode": "axis",
    "limit": 2
  },
  "reward": {
    "step_penalty": 0.05,
    "invalid_action_penalty": 1.0,
    "correct_stop_reward": 10.0,
    "wrong_stop_penalty": 8.0,
    "wrong_stop_distance_penalty": 0.5,
    "center_entry_bonus": 2.0,
    "truncation_penalty": 8.0,
    "shaping_normalize_to": 15.0,
    "left_area_penalty": 8.0
  },
  "encoder": {
    "name": "masked_mlp",
    "width": 64
  },
  "training": {
    "seed": 0,
    "device": "cpu",
    "threads": 1,
    "cache_size": 32768,
    "total_timesteps": 32768,
    "checkpoint_interval": 8192,
    "head": [64, 32],
    "share_encoder": true,
    "ppo": {
      "learning_rate": 0.0003,
      "n_steps": 256,
      "batch_size": 64,
      "n_epochs": 10,
      "gamma": 0.99,
      "gae_lambda": 0.95,
      "clip_range": 0.2,
      "ent_coef": 0.05
    }
  },
  "evaluation": {
    "split": "val",
    "seed": 0,
    "starts_per_volume": 8,
    "baselines": ["onnx_all40", "hill_climb"],
    "trace_episodes": 2
  }
}
```

In plain language, the base run uses **one feature** (`U01`), all three memory
channels by default, validity flags, axis actions, a 25-snapshot limit, and a
masked MLP. The default memory settings are implicit; `spectral_fit` is off.
This is the current configuration—not the complete list of options.

### Run the base config or select a variant

From the repository root, install the project into the virtual environment
once (or repeat this after adding/changing local packages):

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[agent]"
```

Use the virtual environment's interpreter explicitly in PowerShell. On this
Windows setup, `py` can launch the system Python instead of the active
environment, which may not have the project packages installed.

```powershell
.\.venv\Scripts\python.exe -m sem_agent.train --config configs/full_history.json --output outputs/run

.\.venv\Scripts\python.exe -m sem_agent.train --config configs/full_history.json --variant attention17 --output outputs/attention17
```

If `--variant` is omitted, the base values above are used. Merely having a
variant listed in the JSON does not activate it.

## Table of contents

- [Top-level option map](#top-level-option-map)
- [Dataset and split](#dataset-and-split)
- [Features](#features)
- [Paired features: `spectral_fit`](#paired-features-spectral_fit)
- [Memory and validity flags](#memory-and-validity-flags)
- [Actions](#actions)
- [Reward](#reward)
- [Encoder](#encoder)
- [Training and PPO](#training-and-ppo)
- [Evaluation](#evaluation)
- [Built-in variants and merge rules](#built-in-variants-and-merge-rules)
- [Training CLI options](#training-cli-options)
- [Evaluation CLI options](#evaluation-cli-options)

## Top-level option map

The **Base value** column describes what is active without a variant. The
**Available choices / details** column points to the full option list below.

| JSON key | Base value | Available choices / details |
|---|---|---|
| `dataset_root` | `"data/sem_fastgym_v1"` | Dataset path; see [Dataset and split](#dataset-and-split). |
| `split` | Fold 0 from `configs/folds_cv5.json` | Fold-file or explicit volume lists; see [Dataset and split](#dataset-and-split). |
| `max_steps` | `25` | Integer `>= 1`; maximum episode/history length. |
| `open_world_margin` | `2` | Integer `>= 0` or `null`; see [Dataset and split](#dataset-and-split). |
| `features` | `registry` with group `U01` | One or more supported feature groups; see [Features](#features). |
| `spectral_fit` | `null` (off) | `null` or paired FFT settings; see [Paired features](#paired-features-spectral_fit). |
| `memory` | Omitted; all channels and validity flags on | Optional default channels, flags, log epsilon, and per-feature floors; see [Memory](#memory-and-validity-flags). |
| `actions` | `axis`, limit `2` | `joint`, `axis`, or `factorized`; see [Actions](#actions). |
| `reward` | Values shown in the JSON above | Nine non-negative coefficients; see [Reward](#reward). |
| `encoder` | `masked_mlp`, width `64` | `masked_mlp`, `cross_attention`, `past_attention`, `plain47`, or `baseline_config` (`plain47` alias); see [Encoder](#encoder). |
| `training` | Values shown in the JSON above | Training fields and PPO kwargs; see [Training and PPO](#training-and-ppo). |
| `evaluation` | `val`, 8 starts/volume, `onnx_all40` + `hill_climb` | Evaluation fields; see [Evaluation](#evaluation). |
| `variants` | Catalogue of named alternatives | No variant is active unless selected; see [Built-in variants](#built-in-variants-and-merge-rules). |

## Dataset and split

### `dataset_root`

String path to the extracted dataset. The default is
`data/sem_fastgym_v1`. The directory is expected to contain `volumes.csv` and
the volume directories.

### `split`

The base value is:

```json
{"file": "configs/folds_cv5.json", "fold": 0}
```

Two formats are supported:

| Format | Example | Rules |
|---|---|---|
| Fold file | `{"file":"configs/folds_cv5.json","fold":0}` | The object must contain exactly `file` and `fold`. The current fold file uses fold IDs `0` through `4`. |
| Explicit volume lists | `{"train":["vol_01"],"val":["vol_02"]}` | `train` and `val` must be non-empty lists of strings. `test` is optional. |
| Final fit on all selected volumes | `{"train":["vol_01","vol_02"]}` with `evaluation.split` set to `"train"` | A train-only split is accepted only when evaluation explicitly selects `train`. This evaluates on training data (in-domain), not a held-out split. |

Volume IDs must not repeat within a list or overlap between configured splits.
Every configured `evaluation.split` must name one of those splits.

### `max_steps`

Integer `>= 1`; base value `25`. This is the maximum number of snapshots in an
episode. The initial snapshot consumes one step. It also sets the fixed
history length used by the policy.

### `open_world_margin`

Integer `>= 0` or `null`; base value `2`.

| Value | Behavior |
|---|---|
| Positive integer | Allow that many synthetic layers beyond the recorded volume. |
| `0` | End the episode on the first attempt to leave the recorded area. |
| `null` | Closed world: clamp coordinates to the boundary; a movement clipped by the boundary is marked invalid. |

## Features

`features` is a non-empty list. Each item has a `name` and any settings
supported by that group. A feature item may specify `channels` for its
measurements. For `registry`, each `groups` entry may specify its own `channels`.
List order determines scalar order; duplicate final feature names are rejected.
Names are case-sensitive, and arbitrary unknown settings are not accepted.

### Available `features[].name` values

| Group name | Scalars produced | Group-specific options |
|---|---|---|
| `upstream` | `steer_lmin_s2`, `polar_total` | None. |
| `steer_lmin` | One `steer_lmin_s{sigma}` descriptor | `sigma`: finite number `>= 0`; default `2.0`. |
| `gradient` | `gradient_energy`, `laplacian_variance`, `total_variation` | None. |
| `tensor` | `lambda_min`, `lambda_max`, `anisotropy`, `axial_cos`, `axial_sin` | None. `axial_cos` and `axial_sin` are signed. |
| `contrast` | `intensity_std`, `clipped_fraction` | None. |
| `polar` | `(number of edges - 1) * sectors` values | See [Polar options](#polar-options). |
| `registry` | Selected scalar features from groups `U01` through `F06` | See [Registry options](#registry-options). |

Non-negative features are log-transformed when memory channels are built.
Signed features remain linear.

#### Polar options

| Option | Allowed value | Default |
|---|---|---|
| `edges` | Strictly increasing frequency boundaries in `[0, 0.5]` cycles/pixel | `[0.02, 0.06, 0.12, 0.24, 0.45]` |
| `sectors` | Positive integer | `8` |
| `window` | Boolean | `true` |

Example:

```json
{"name": "polar", "edges": [0.02, 0.10, 0.30], "sectors": 4, "window": false}
```

#### Registry options

| Option | Allowed value | Default |
|---|---|---|
| `groups` | Non-empty list of unique IDs, or objects containing `name` and optional `channels` | Required |
| `scaling` | `"fixed"` or `"robust"` | `"fixed"` |
| `bands` | Exactly five finite, strictly increasing frequency boundaries in `(0, 0.5]` | `[0.02, 0.06, 0.12, 0.24, 0.45]` |
| `noise_multiplier` | Finite number `>= 0` | `3.0` |
| `epsilon` | Finite number `> 0` | `1e-12` |

`fixed` uses intensity normalization based on the image dtype range. `robust`
stretches the 1st and 99th percentiles and clips the result to `[0, 1]`.
`bands` set Fourier frequency boundaries. `noise_multiplier` scales the
high-frequency noise estimate; `epsilon` sets a numerical lower bound.

`U01` and `U02` require images at least 126 pixels on each side. Other registry
groups use the shared minimum image side of 16 pixels.

Registry groups may be strings (use the default channels) or objects with a
group `name` and an optional `channels` list. A selection can contain any
combination of `absolute`, `first`, and `previous`. For example:

```json
{
  "name": "registry",
  "groups": [
    {"name": "U01", "channels": ["absolute"]},
    {"name": "U02", "channels": ["first", "previous"]},
    {"name": "T06", "channels": ["previous"]}
  ]
}
```

Non-registry features can set `channels` directly on the feature item, for
example `{"name": "upstream", "channels": ["absolute"]}`. Omitted selections
use all channels by default. When `memory.channels` is explicitly configured,
inline selections must be subsets of that list.

The PPO `registry` adapter calls the research feature extractor. Selected
groups produce scalars in the order listed:

| ID | Scalars | Count |
|---|---|---:|
| `U01` | `steer_lmin_s2` | 1 |
| `U02` | `polar_total` | 1 |
| `T01` | `gradient_energy` | 1 |
| `T02` | `laplacian_variance` | 1 |
| `T03` | `total_variation` | 1 |
| `T04` | `lambda_min`, `lambda_max` | 2 |
| `T05` | `coherence` | 1 |
| `T06` | `qx`, `qy` (signed) | 2 |
| `T07` | `energy_a0` … `energy_a7` | 8 |
| `F01` | `power_b0` … `power_b3` | 4 |
| `F02` | `share_a0` … `share_a7` | 8 |
| `F03` | `power_b0_a0` … `power_b3_a7` | 32 |
| `F04` | `centroid` | 1 |
| `F05` | `high_mid_ratio` | 1 |
| `F06` | `cos2`, `sin2` (signed) | 2 |
| **All groups** |  | **66** |

The signed registry scalars are `qx`, `qy`, `cos2`, and `sin2`; the others are
treated as non-negative when memory is built.

Example selecting all registry groups:

```json
{
  "name": "registry",
  "groups": [
    "U01", "U02", "T01", "T02", "T03", "T04", "T05", "T06", "T07",
    "F01", "F02", "F03", "F04", "F05", "F06"
  ],
  "scaling": "fixed",
  "bands": [0.02, 0.06, 0.12, 0.24, 0.45],
  "noise_multiplier": 3.0,
  "epsilon": 1e-12
}
```

The base config selects only `U01`, producing one scalar.
`registry_features` selects all 66 scalars. `attention17` uses `upstream` and
`tensor`, producing 7 scalars.

### Image input requirements

Input must be a grayscale image of at least 16×16 pixels. `U01`/`U02` require
at least 126×126. The simulator returns `uint8`; `uint16` is converted using
its most-significant byte. Other numeric images must be finite and in
`[0, 255]`.

The extractor returns finite values and a separate Boolean validity value
for each feature. Image caching is configured by `training.cache_size`, not
by `features`.

## Paired features: `spectral_fit`

The base value is `null`, which disables paired FFT features. Otherwise, use
an object with these fields:

| Option | Allowed value | Default |
|---|---|---|
| `references` | Non-empty list containing `"first"` and/or `"previous"`, no duplicates | `["first", "previous"]` |
| `low` | Lower frequency, cycles/pixel | `0.025` |
| `high` | Upper frequency, cycles/pixel; must satisfy `0 < low < high <= 0.5` | `0.3` |
| `noise_factor` | Number `>= 0` | `2.0` |
| `min_bins` | Integer `>= 4` | `24` |
| `max_condition` | Number `> 1` | `10000` |

`"first"` compares against the first frame in the episode. `"previous"`
compares against the most recently acquired frame.

Each reference creates seven paired values:

```text
fit_{reference}_xx
fit_{reference}_xy
fit_{reference}_yy
fit_{reference}_log_gain
fit_{reference}_rms
fit_{reference}_rcond
fit_{reference}_fraction
```

One reference produces 7 values; two produce 14. These features already
compare frames, so they do not pass through the `absolute`/`first`/`previous`
memory channels again. The first acquisition has no pair, so paired values
are invalid. `rcond` is the reciprocal condition number; `fraction` is the
proportion of frequency bins used that passed the noise threshold.

The `spectral` variant sets:

```json
{"references": ["first", "previous"], "low": 0.025, "high": 0.3}
```

Comparisons with the adjacent acquired frame are available through
`references: ["previous"]`. Registry groups `U01`–`F06` are single-frame
measurements; arbitrary user-defined pairwise groups are not configurable
in `full_history.json`.

## Memory and validity flags

### Default and per-feature channels

The `memory` section is optional. When omitted, all three channels are enabled
by default, along with validity flags, `epsilon=1e-8`, and no per-feature
floors. To select channels per feature, configure `channels` inline as described
in [Features](#features); this does not require a `memory` section.

If provided, `memory.channels` is a non-empty list with no duplicates. It sets
the default selection for feature groups without an inline override and limits
which channels inline selections may use. The default is
`["absolute", "first", "previous"]`.

| Channel | Meaning |
|---|---|
| `"absolute"` | Feature value on this snapshot. |
| `"first"` | Difference from the episode's first snapshot. |
| `"previous"` | Difference from the previous snapshot. |

List order determines the order of channel column groups.

### Other memory fields

| Field | Allowed value | Base value |
|---|---|---|
| `validity_flags` | Boolean | `true` |
| `epsilon` | Positive number; lower bound for logarithms of non-negative features | `1e-8` |
| `floors` | Object `{feature_name: positive_number}`; unknown feature names are rejected | `{}` |

Signed features remain linear. With validity flags enabled, a separate flag is
stored for every value in every channel. With flags disabled, invalid values
are still set to zero, so the model cannot distinguish some real zeros from
zero padding. `validity_flags` also controls paired spectral-feature flags.

For `absolute`, the flag is the current measurement's validity. For `first`,
both the current and first measurements must be valid. For `previous`, no
comparison exists on the first frame: the difference is 0 and its flag is
false. Later comparisons require valid current and previous measurements.

Example using absolute values only for `U01`, without a `memory` section:

```json
{"name": "registry", "groups": [{"name": "U01", "channels": ["absolute"]}]}
```

Advanced options such as disabling validity flags still use the optional
`memory` section:

```json
{"memory": {"validity_flags": false}}
```

### How memory changes the model input shape

Each history row contains 3 coordinates, plus feature values and (optionally)
validity columns:

```text
row width =
  3 coordinates
  + sum per feature group of (scalar count × selected channel count × (1 + validity flag per value))
  + paired feature count × (1 + validity flag per value)
```

Examples:

| Setup | Values per row | History shape when `max_steps=25` |
|---|---:|---|
| Base: 1 feature, 3 channels, flags on | `3 + 1 × 3 × 2 = 9` | `[25, 9]` |
| Base: 1 feature, 3 channels, flags off | `3 + 1 × 3 = 6` | `[25, 6]` |
| `attention17`: 7 features, 3 channels, flags on | `3 + 7 × 3 × 2 = 45` | `[25, 45]` |
| `attention17`: 7 features, 3 channels, flags off | `3 + 7 × 3 = 24` | `[25, 24]` |

`mask` and `current` each have shape `[max_steps]`; `budget` has shape `[1]`.
These inputs cannot be disabled through the config. `max_steps` is the number
of available history rows/snapshots, including the first frame.

## Actions

`mode` options and their action-space sizes:

| Mode | Behavior | Space size |
|---|---|---|
| `"joint"` | All simultaneous `dz/dx/dy` triples in `[-L, L]`, except zero movement, plus STOP. | `(2L + 1)^3`; 125 when `L=2`. |
| `"axis"` | Change only one axis (`Z`, `X`, or `Y`) by `±1` through `±L`, plus STOP. | `1 + 6L`; 13 when `L=2`. |
| `"factorized"` | Four heads: `dz`, `dx`, `dy`, and `stop`. The first three have `2L+1` values each; stop has 2. | `MultiDiscrete([5, 5, 5, 2])` when `L=2`. |

`limit`: positive integer `L`, base value `2`; maximum movement per axis.

For `axis`, axes are ordered `Z`, `X`, `Y`. Within each axis, deltas are
`-L` through `-1`, then `+1` through `+L`. In `joint` and `axis`, action ID
`0` is STOP. In `factorized`, STOP is value `1` of the fourth head. In
`factorized`, STOP ignores the deltas; acquire may repeat zero movement and
obtain another snapshot.

The base config is `{"mode": "axis", "limit": 2}`.

## Reward

All reward coefficients must be finite numbers `>= 0`. They are weights, not
probabilities.

| Field | Base value | Meaning |
|---|---:|---|
| `step_penalty` | `0.05` | Cost of each movement. |
| `invalid_action_penalty` | `1.0` | Additional penalty for movement clipped by the boundary. |
| `correct_stop_reward` | `10.0` | Reward for STOP at the expert target position. |
| `wrong_stop_penalty` | `8.0` | Base penalty for STOP outside the target. |
| `wrong_stop_distance_penalty` | `0.5` | Additional distance-based penalty for an incorrect STOP. |
| `center_entry_bonus` | `2.0` | One-time bonus for first reaching the center. |
| `truncation_penalty` | `8.0` | Penalty for exceeding the step limit. |
| `shaping_normalize_to` | `15.0` | Scale for normalizing reward from Manhattan-distance reduction; `0` disables target scaling and uses unit scale. |
| `left_area_penalty` | `8.0` | Penalty for leaving the permitted area. |

## Encoder

### Available encoder names

`encoder.name` accepts exactly five strings. They select four implementations:
`plain47` and `baseline_config` are two names for the same `Plain47` class.

| `encoder.name` | Behavior | Output width |
|---|---|---|
| `"masked_mlp"` | Flattens the masked history, row mask, current-row marker, and budget, then projects them through an MLP. | `width` |
| `"cross_attention"` | Uses the current-row embedding and budget to query all valid history rows, including the current row; combines that context with the current embedding and mean history embedding. | `width` |
| `"past_attention"` | Uses the current row to query only earlier valid rows, then concatenates the attended context, current row, and budget. | `width + memory row width + 1` |
| `"plain47"` or `"baseline_config"` | Builds the authors' deterministic 47-value plain-trajectory representation from absolute U01/U02 values, visited neighbors, and recent history. PPO trains its actor/critic on this representation; this encoder itself has no learnable weights. | `47` |

### Encoder-specific options and requirements

| Encoder name | Options | Requirements |
|---|---|---|
| `masked_mlp` | `width`: positive integer; default `64`. | None beyond a valid observation space. |
| `cross_attention` | `width`: default `64`; `heads`: positive integer, default `2`. | `width` must be divisible by `heads`. |
| `past_attention` | `width`: default `64`; `heads`: positive integer, default `2`. | `width` must be divisible by `heads`. |
| `plain47` / `baseline_config` | `mean`: two numbers; `std`: two positive numbers. | Features must be ordered as `steer_lmin_s2`, then `polar_total` (normally `{"name": "upstream"}`). The absolute channel must be present first. Do not set `width` or `heads`. |

For attention encoders, `width` is the embedding size and must be divisible
by `heads`. `masked_mlp` uses `width` only. The `plain47` normalization arrays
must each have length two; the standard deviations must be positive.
Incompatible plain47 features or memory channels are rejected when creating
the observation builder. Changing only `encoder.name` is therefore not enough.

The names `"plain47"` and `"baseline_config"` select the same encoder. In
`configs/full_history.json`, `baseline_config` is also the name of the
ready-to-use **variant preset**; `--variant plain47` is accepted as an alias
for that preset. A preset name and an `encoder.name` are separate config
fields, even when they share the same spelling.

Example:

```json
{"name": "past_attention", "width": 64, "heads": 2}
```

For `width=64`, `past_attention` outputs 74 values with the base memory row
width of 9, and 110 values with `attention17`'s memory row width of 45.

To use the built-in author-style setup, select its preset:

```powershell
.\.venv\Scripts\python.exe -m sem_agent.train --config configs/full_history.json --variant baseline_config --output outputs/plain47
```

The CLI also accepts `--variant plain47` as an alias for `--variant
baseline_config`. To configure the encoder directly instead of selecting that
preset, provide compatible features and normalization values together:

```json
{
  "features": [{"name": "upstream"}],
  "memory": {"channels": ["absolute"]},
  "encoder": {
    "name": "plain47",
    "mean": [3.8135947860918633, 16.52465363638723],
    "std": [1.0099089739432956, 0.5469574739807955]
  }
}
```

The example's normalization values match the authors' bundled `plain47`
policy. This config builds and trains a new PPO policy; it does **not** load
the authors' pretrained ONNX policy. The ONNX reference is evaluated
separately as the `onnx_all40` baseline.

## Training and PPO

### `training` fields

| Field | Allowed value | Base value |
|---|---|---|
| `seed` | Integer or `null`; passed to SB3 | `0` |
| `device` | PyTorch/SB3 device string, e.g. `"cpu"`, `"cuda"`, `"auto"` | `"cpu"` |
| `threads` | Positive integer; PyTorch CPU thread count | `1` |
| `cache_size` | Integer `>= 0`; maximum cached images, `0` disables caching | `32768` |
| `total_timesteps` | Integer `>= 1`; target PPO budget | `32768` |
| `checkpoint_interval` | Integer `>= 0`; `0` disables checkpoints | `8192` |
| `head` | List of actor/critic hidden-layer sizes | `[64, 32]` |
| `share_encoder` | Boolean; share the feature extractor between actor and critic | `true` |

The image cache is for feature computation, not history length. SB3 also
supports separate actor/critic (`pi`/`vf`) architectures through a dictionary,
but this project uses a list of integer sizes as the standard `head` format.
When `share_encoder` is false, actor and critic use separate extractors.

### `training.ppo` fields in the current base config

`training.ppo` is passed to `stable_baselines3.PPO`.

| Field | Meaning / allowed value | Base value |
|---|---|---:|
| `learning_rate` | Number; callable schedules are not representable in JSON. | `0.0003` |
| `n_steps` | Integer `> 0`; rollout steps per simulator environment. | `256` |
| `batch_size` | Integer; project requires `1 < batch_size <= n_steps`. | `64` |
| `n_epochs` | Number of passes over the rollout. | `10` |
| `gamma` | Discount factor, usually in `[0, 1]`. | `0.99` |
| `gae_lambda` | GAE parameter, usually in `[0, 1]`. | `0.95` |
| `clip_range` | PPO clipping parameter; numeric value in JSON. | `0.2` |
| `ent_coef` | Entropy coefficient. SB3's default when omitted is `0.0`. | `0.05` |

### Other PPO arguments accepted by the installed SB3

The following arguments can be supplied under `training.ppo`, except those
listed as unavailable below:

| Argument | Type / SB3 default |
|---|---|
| `clip_range_vf` | Number or `null`; default `null`. |
| `normalize_advantage` | Boolean; default `true`. |
| `vf_coef` | Number; default `0.5`. |
| `max_grad_norm` | Number; default `0.5`. |
| `use_sde` | Boolean; default `false`. |
| `sde_sample_freq` | Integer; default `-1`. |
| `rollout_buffer_kwargs` | JSON object; default `{}`; options depend on the selected buffer. |
| `target_kl` | Number or `null`; default `null`. |
| `stats_window_size` | Positive integer; default `100`. |
| `tensorboard_log` | Path string or `null`; default `null`. |
| `verbose` | `0`, `1`, or `2`; default `0`. |
| `_init_setup_model` | Internal Boolean; default `true`. |

The complete installed PPO argument list is:

```text
learning_rate, n_steps, batch_size, n_epochs, gamma, gae_lambda,
clip_range, clip_range_vf, normalize_advantage, ent_coef, vf_coef,
max_grad_norm, use_sde, sde_sample_freq, rollout_buffer_class,
rollout_buffer_kwargs, target_kl, stats_window_size, tensorboard_log,
policy_kwargs, verbose, seed, device, _init_setup_model, policy, env
```

`sem_agent` sets `policy`, `env`, `policy_kwargs`, `seed`, and `device`
separately; do not set these through `training.ppo`. `rollout_buffer_class`
cannot be specified in JSON because it requires a Python class. Callable
schedules for `learning_rate`, `clip_range`, and `clip_range_vf` also cannot
be represented in JSON; use numbers or `null` where supported.

Project constraints: `total_timesteps >= 1`, `threads >= 1`,
`checkpoint_interval >= 0`, and `1 < batch_size <= n_steps`. Other values are
validated by PPO/SB3. `n_steps` is the rollout length for one simulator
environment. SB3 rounds `total_timesteps` up to a complete rollout.

## Evaluation

| Field | Allowed value | Base value |
|---|---|---|
| `split` | Configured split name; `"test"`/`"train"` are available only if present in the split config. | `"val"` |
| `seed` | Integer; evaluation sampler and stochastic-baseline seed. | `0` |
| `starts_per_volume` | Positive integer or `null`; `null` evaluates all starts. | `8` |
| `baselines` | Unique names from the list below. The PPO checkpoint being evaluated is added separately as `ppo`. | `["onnx_all40", "hill_climb"]` |
| `trace_episodes` | Integer `>= 0`; number of initial episodes to save traces. `0` disables traces. | `2` |

### Available evaluation baselines

The following methods are available by adding their names to
`evaluation.baselines`. They run alongside the checkpoint on the same sampled
scenarios and share its `max_steps` acquisition budget.

| Name | Controller |
|---|---|
| `onnx_all40` | Authors' pretrained all-40-volume ONNX PPO policy; an in-domain reference, not a held-out result. |
| `stop_at_start` | Stop at the initial setpoint. |
| `random_sampling` | Authors' random-sampling sharpness search. |
| `coordinate_sweep` | Authors' fixed-step coordinate sweep. |
| `hill_climb` | Authors' greedy sharpness hill climb. |
| `quadratic_line_search` | Authors' per-axis quadratic line search. |
| `nelder_mead` | Authors' Nelder–Mead simplex search. |
| `ong1997` | Authors' FFT-sector autofocus/autostigmation rule. |
| `beacon` | Authors' BEACON Gaussian-process Bayesian optimization. |
| `gpr_exploit` | Authors' Gaussian-process exploitation search. |

These author methods use the first parameter set in each method's declared
parameter grid. No separate per-method config or train-fold parameter search is
performed. This makes them directly runnable, but their results are not the
train-tuned results produced by `scripts/run_baselines.py`. `BEACON` and
`gpr_exploit` require scikit-learn; install the `baselines` extra if needed.

`MAPFoSt` is not a direct-evaluation choice: it requires precomputed
MAPFoSt tables and fold-specific calibration. `DeepFocus` and the DAgger
variants require separately trained models. They are therefore not listed
above. `onnx_all40` is included despite being trained because its pretrained
weights are already bundled; it was trained on all 40 volumes and should be
treated as an in-domain reference.

The evaluation CLI can override split, starts-per-volume, baselines, and
exhaustive mode without editing the JSON. Its `--split` choices are `val` and
`test`.

For example, to evaluate a saved checkpoint together with the pretrained ONNX
reference and selected direct baselines, list their names in the checkpoint's
`evaluation.baselines`:

```json
{
  "evaluation": {
    "split": "val",
    "seed": 0,
    "starts_per_volume": 8,
    "baselines": ["onnx_all40", "hill_climb", "coordinate_sweep"],
    "trace_episodes": 2
  }
}
```

## Built-in variants and merge rules

The variants are **alternative presets**. None is active unless selected with
`--variant NAME`.

| Variant | Overrides |
|---|---|
| `attention17` | `upstream` + `tensor` features (7 total); factorized actions, limit 2; `past_attention`, width 64, heads 2. |
| `baseline_config` (`plain47` alias) | `upstream` U01/U02 features with the absolute channel; original normalization values; `plain47` 47-D encoding; axis actions, limit 2; PPO head `[64, 64, 32]`. |
| `u01_axis` | Registry group `U01` (`steer_lmin_s2`); axis actions, limit 2. Same setup as the base config, captured as a preset. |
| `registry_features` | All 66 `U01`/`U02`/`T01`–`T07`/`F01`–`F06` scalars; fixed scaling; base frequency bands; noise multiplier 3.0; epsilon `1e-12`. Actions inherit axis, limit 2. |
| `upstream_axis` | `upstream` features; axis actions, limit 2. |
| `upstream_joint` | `upstream` features; joint actions, limit 2. |
| `per_group_channels` | Registry groups `U01`, `U02`, `T01`, and `T06` each receive their own channel selection. |
| `absolute_only` | Registry `U01` receives only the absolute channel. |
| `relative_only` | Registry `U01` receives only first-frame and previous-frame differences. |
| `spectral` | `spectral_fit` with first/previous references and range `0.025..0.3`. |
| `attention` | `cross_attention`, width 64, heads 2; feature groups inherited from base. |

### How variant overrides are merged

- Lists (for example `features`) replace the base list entirely.
- Top-level dictionaries such as `memory`, `actions`, `training`, and `reward`
  are merged one level deep.
- `encoder` and `split` are replaced entirely.
- If a variant overrides `training.ppo`, the nested PPO dictionary is replaced;
  its missing keys are **not** inherited from the base `training.ppo`.
- `training.ppo` must still provide `n_steps` and `batch_size`, which the
  project validates. Any other omitted PPO arguments use SB3 defaults, not the
  base config's values.

For example, this variant disables validity flags while inheriting other base
memory settings:

```json
{
  "my_variant": {
    "memory": {
      "validity_flags": false
    }
  }
}
```

## Training CLI options

| Option | Meaning |
|---|---|
| `--config PATH` | JSON file; default `configs/full_history.json`. |
| `--variant NAME` | One name from the config's `variants` object. |
| `--output PATH` | Required new run directory. |
| `--dataset-root PATH` | Override `dataset_root`. |
| `--timesteps INT` | Override `training.total_timesteps`; SB3 rounds up to a complete rollout. |
| `--seed INT` | Override `training.seed`. |
| `--owner TEXT` | Experiment-record owner. |
| `--hypothesis TEXT` | Experiment hypothesis. |

## Evaluation CLI options

| Option | Meaning |
|---|---|
| `--config PATH` | Config for baseline-controller evaluation; defaults to `configs/full_history.json` when `--model` is not used. |
| `--model PATH` | Saved PPO `model.zip` with embedded configuration; mutually exclusive with `--config`. |
| `--primary` | Record this evaluation as primary in the run tracker; requires `--model <run-dir>/model.zip`. |
| `--output PATH` | Required new results directory. |
| `--dataset-root PATH` | Override `dataset_root`. |
| `--split {val,test}` | Override `evaluation.split`. |
| `--baselines [NAME ...]` | Override baselines; see [Available evaluation baselines](#available-evaluation-baselines). |
| `--starts-per-volume INT` | Evaluate this many starts per volume. Mutually exclusive with `--exhaustive`. |
| `--exhaustive` | Evaluate all available starts. Mutually exclusive with `--starts-per-volume`. |

When `--model` is provided, settings are loaded from its checkpoint. The
evaluation CLI has no variant selector: train the desired variant first with
`--variant`, then evaluate its checkpoint.

## Related configurations that use different schemas

`configs/deploy_all40.json` uses a different config parser and keys such as
`max_episode_steps` and `plain_history`. `configs/cv5_plain47_64_64_32.json`
is used by the paper-style scripts. Do not copy their keys into
`configs/full_history.json`.

In current `main`, `registry` is connected to PPO as a feature group named
`"registry"`. Groups `U01`–`F06` are available through `features[].groups` and
are single-frame measurements. Use `spectral_fit` for between-frame
computations in the current PPO config. Future pairwise feature groups would
require a separate adapter and configuration field.
