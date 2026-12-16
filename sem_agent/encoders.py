"""SB3 feature extractors for padded full-episode observations."""

import torch
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from torch import nn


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


def baseline_config(obs, mean, std):
    """Original plain trajectory layout from absolute log U01/U02 history."""
    rows = obs["history"]
    batch = torch.arange(rows.shape[0], device=rows.device)
    last = obs["mask"].sum(1).long().clamp_min(1) - 1
    position = rows[:, :, :3]
    values = rows[:, :, 3:5]
    now = values[batch, last]
    offset = position - position[batch, last][:, None]
    change = values - now[:, None]
    parts = [(now - mean) / std, now - values[:, 0]]
    times = torch.arange(rows.shape[1], device=rows.device)
    for direction in ((-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1)):
        match = (offset == offset.new_tensor(direction)).all(-1) & (times < last[:, None])
        latest = times.expand_as(match).masked_fill(~match, -1).max(1).values
        seen = (latest >= 0)[:, None]
        parts.extend((seen, change[batch, latest.clamp_min(0)] * seen))
    for age in range(1, 6):
        index = (last - age).clamp_min(0)
        present = (last >= age)[:, None]
        parts.extend((change[batch, index] * present, offset[batch, index] * present))
    return torch.cat(parts, dim=1)


class Plain47(BaseFeaturesExtractor):
    def __init__(self, observation_space, mean, std):
        super().__init__(observation_space, features_dim=47)
        if len(mean) != 2 or len(std) != 2 or min(std) <= 0:
            raise ValueError("plain47 requires two means and two positive standard deviations")
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32))
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32) + 1e-8)

    def forward(self, obs):
        return baseline_config(obs, self.mean, self.std)


ENCODERS = {"masked_mlp": MaskedMLP, "cross_attention": CrossAttention,
            "past_attention": PastAttention, "baseline_config": Plain47, "plain47": Plain47}
