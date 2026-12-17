"""SB3 feature extractors for padded full-episode observations."""

import torch
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence


def masked_rows(obs):
    valid = obs["mask"].bool()
    rows = obs["history"].masked_fill(~valid.unsqueeze(-1), 0)
    current = obs["current"].masked_fill(~valid, 0)
    return rows, valid, current


class MaskedMLP(BaseFeaturesExtractor):
    def __init__(self, observation_space, width=64):
        super().__init__(observation_space, features_dim=width)
        length, channels = observation_space["history"].shape
        self.net = nn.Sequential(nn.Linear(length * (channels + 2) + 1, width), nn.Tanh())

    def forward(self, obs):
        rows, valid, current = masked_rows(obs)
        inputs = torch.cat((rows.flatten(1), valid.float(), current, obs["budget"]), dim=1)
        return self.net(inputs)


class CrossAttention(BaseFeaturesExtractor):
    """Optional shared row embeddings with a current-frame and budget query."""

    def __init__(self, observation_space, width=64, heads=2):
        super().__init__(observation_space, features_dim=width)
        channels = observation_space["history"].shape[1]
        self.embed = nn.Sequential(nn.Linear(channels, width), nn.Tanh())
        self.query = nn.Linear(width + 1, width)
        self.attend = nn.MultiheadAttention(width, heads, batch_first=True)
        self.combine = nn.Sequential(nn.Linear(width * 3 + 1, width), nn.Tanh())

    def forward(self, obs):
        rows, valid, marker = masked_rows(obs)
        tokens = self.embed(rows).masked_fill(~valid.unsqueeze(-1), 0)
        current = (tokens * marker.unsqueeze(-1)).sum(dim=1)
        mean = tokens.sum(dim=1) / valid.sum(dim=1, keepdim=True).clamp_min(1)
        query = self.query(torch.cat((current, obs["budget"]), dim=1))
        # Also define the empty-history case for observation-space probes.
        padding = ~valid
        padding[:, 0] &= valid.any(dim=1)
        context, _ = self.attend(query[:, None], tokens, tokens,
                                 key_padding_mask=padding, need_weights=False)
        return self.combine(torch.cat((current, context[:, 0], mean, obs["budget"]), dim=1))


class GRUHistory(BaseFeaturesExtractor):
    """Encode chronological observed rows with a GRU, excluding padded rows."""

    def __init__(self, observation_space, width=64, inputs=()):
        super().__init__(observation_space, features_dim=width)
        channels = observation_space["history"].shape[1]
        if tuple(inputs) not in ((), ("neighbour_measurements",)):
            raise ValueError("GRU inputs support only the optional neighbour_measurements block")
        self.use_neighbours = bool(inputs)
        if self.use_neighbours:
            channels += 18
        self.gru = nn.GRU(channels, width, batch_first=True)
        self.combine = nn.Sequential(nn.Linear(width + 1, width), nn.Tanh())

    def forward(self, obs):
        rows, valid, _ = masked_rows(obs)
        if self.use_neighbours:
            neighbours = neighbour_history(rows).masked_fill(~valid.unsqueeze(-1), 0)
            rows = torch.cat((rows, neighbours), dim=-1)
        lengths = valid.sum(dim=1)
        packed = pack_padded_sequence(
            rows, lengths.clamp_min(1).cpu(), batch_first=True, enforce_sorted=False
        )
        _, hidden = self.gru(packed)
        summary = hidden[-1].masked_fill((lengths == 0).unsqueeze(1), 0)
        return self.combine(torch.cat((summary, obs["budget"]), dim=1))


class TCNHistory(BaseFeaturesExtractor):
    """Encode the latest observed row with causal dilated convolutions."""

    def __init__(self, observation_space, width=64, kernel_size=3, dilations=(1, 2, 4, 8),
                 inputs=(), neighbour_columns=(), neighbour_validity_columns=()):
        super().__init__(observation_space, features_dim=width)
        if kernel_size < 1 or not dilations or any(dilation < 1 for dilation in dilations):
            raise ValueError("TCN requires a positive kernel size and positive dilations")
        if tuple(inputs) not in ((), ("neighbour_measurements",)):
            raise ValueError("TCN inputs support only the optional neighbour_measurements block")
        if bool(inputs) != bool(neighbour_columns):
            raise ValueError("TCN neighbour measurements require absolute feature columns")
        self.neighbour_columns = tuple(neighbour_columns)
        self.neighbour_validity_columns = tuple(neighbour_validity_columns)
        channels = observation_space["history"].shape[1]
        if self.neighbour_columns:
            channels += 6 * (1 + len(self.neighbour_columns))
        layers = []
        for dilation in dilations:
            layers.extend((
                nn.ConstantPad1d(((kernel_size - 1) * dilation, 0), 0),
                nn.Conv1d(channels, width, kernel_size, dilation=dilation),
                nn.ReLU(),
            ))
            channels = width
        self.temporal = nn.Sequential(*layers)
        self.combine = nn.Sequential(nn.Linear(width + 1, width), nn.Tanh())

    def forward(self, obs):
        rows, valid, _ = masked_rows(obs)
        if self.neighbour_columns:
            values = rows[..., list(self.neighbour_columns)]
            flags = rows[..., list(self.neighbour_validity_columns)].bool() if self.neighbour_validity_columns else None
            neighbours = neighbour_history(rows, values, flags).masked_fill(~valid.unsqueeze(-1), 0)
            rows = torch.cat((rows, neighbours), dim=-1)
        encoded = self.temporal(rows.transpose(1, 2)).transpose(1, 2)
        last = valid.sum(dim=1).clamp_min(1) - 1
        summary = encoded[torch.arange(rows.shape[0], device=rows.device), last]
        summary = summary.masked_fill(~valid.any(dim=1, keepdim=True), 0)
        return self.combine(torch.cat((summary, obs["budget"]), dim=1))


class PastAttention(BaseFeaturesExtractor):
    """Query earlier measurements and pass the current row directly to the MLP."""

    def __init__(self, observation_space, width=64, heads=2):
        channels = observation_space["history"].shape[1]
        super().__init__(observation_space, features_dim=width + channels + 1)
        self.embed = nn.Sequential(nn.Linear(channels, width), nn.Tanh())
        self.attend = nn.MultiheadAttention(width, heads, batch_first=True)

    def forward(self, obs):
        rows, valid, marker = masked_rows(obs)
        current = (rows * marker.unsqueeze(-1)).sum(dim=1)
        previous = valid & ~marker.bool()
        has_past = previous.any(dim=1)
        tokens = self.embed(rows).masked_fill(~previous.unsqueeze(-1), 0)
        # Allow one zero token at reset to keep the attention softmax finite.
        padding = ~previous
        padding[:, 0] &= has_past
        context, _ = self.attend(self.embed(current)[:, None], tokens, tokens,
                                 key_padding_mask=padding, need_weights=False)
        memory = context[:, 0].masked_fill(~has_past[:, None], 0)
        return torch.cat((memory, current, obs["budget"]), dim=1)


def current_measurements(now, first, mean, std):
    """Normalized current measurements and their change since reset."""
    return torch.cat(((now - mean) / std, now - first), dim=1)


def neighbour_measurements(offset, change, batch, last):
    """Read the most recent prior visit to each of the six axis neighbours."""
    times = torch.arange(offset.shape[1], device=offset.device)
    parts = []
    for direction in ((-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1)):
        match = (offset == offset.new_tensor(direction)).all(-1) & (times < last[:, None])
        latest = times.expand_as(match).masked_fill(~match, -1).max(1).values
        seen = (latest >= 0)[:, None]
        parts.extend((seen, change[batch, latest.clamp_min(0)] * seen))
    return torch.cat(parts, dim=1)


def neighbour_history(rows, values=None, flags=None):
    """Apply the baseline neighbour lookup at every time in each trajectory."""
    batch_size, steps, _ = rows.shape
    position = rows[..., :3]
    if values is None:
        values = rows[..., 3:5]
    # Axes are episode, query time, candidate visit time, feature.
    offset = position[:, None] - position[:, :, None]
    change = values[:, None] - values[:, :, None]
    if flags is not None:
        change = change.masked_fill(~(flags[:, None] & flags[:, :, None]), 0)
    query = torch.arange(steps, device=rows.device).repeat(batch_size)
    batch = torch.arange(batch_size * steps, device=rows.device)
    neighbours = neighbour_measurements(offset.flatten(0, 1), change.flatten(0, 1), batch, query)
    return neighbours.reshape(batch_size, steps, 6 * (1 + values.shape[-1]))


def recent_measurements(offset, change, batch, last):
    """Relative measurements and positions of the previous five acquisitions."""
    parts = []
    for age in range(1, 6):
        index = (last - age).clamp_min(0)
        present = (last >= age)[:, None]
        parts.extend((change[batch, index] * present, offset[batch, index] * present))
    return torch.cat(parts, dim=1)


class TrajectoryInputs(BaseFeaturesExtractor):
    sizes = {"current_measurements": 4, "neighbour_measurements": 18, "recent_measurements": 25}

    def __init__(self, observation_space, inputs, mean=None, std=None):
        if not inputs or len(set(inputs)) != len(inputs) or set(inputs) - self.sizes.keys():
            raise ValueError(f"Select distinct trajectory inputs from {list(self.sizes)}")
        super().__init__(observation_space, features_dim=sum(self.sizes[name] for name in inputs))
        self.inputs = tuple(inputs)
        if "current_measurements" in inputs:
            if mean is None or std is None or len(mean) != 2 or len(std) != 2 or min(std) <= 0:
                raise ValueError("Current measurements require two means and two positive deviations")
            self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32))
            self.register_buffer("std", torch.tensor(std, dtype=torch.float32) + 1e-8)

    def forward(self, obs):
        rows = obs["history"]
        batch = torch.arange(rows.shape[0], device=rows.device)
        last = obs["mask"].sum(1).long().clamp_min(1) - 1
        position, values = rows[:, :, :3], rows[:, :, 3:5]
        now = values[batch, last]
        offset = position - position[batch, last][:, None]
        change = values - now[:, None]
        parts = []
        for name in self.inputs:
            if name == "current_measurements":
                parts.append(current_measurements(now, values[:, 0], self.mean, self.std))
            elif name == "neighbour_measurements":
                parts.append(neighbour_measurements(offset, change, batch, last))
            else:
                parts.append(recent_measurements(offset, change, batch, last))
        return torch.cat(parts, dim=1)


class Plain47(TrajectoryInputs):
    """Compatibility with saved baseline configurations and policies."""

    def __init__(self, observation_space, mean, std):
        super().__init__(observation_space, list(self.sizes), mean, std)


ENCODERS = {"masked_mlp": MaskedMLP, "cross_attention": CrossAttention,
            "gru": GRUHistory, "tcn": TCNHistory, "past_attention": PastAttention,
            "trajectory_inputs": TrajectoryInputs, "baseline_config": Plain47, "plain47": Plain47}
