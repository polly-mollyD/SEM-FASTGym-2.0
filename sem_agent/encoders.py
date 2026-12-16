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


ENCODERS = {"masked_mlp": MaskedMLP, "cross_attention": CrossAttention,
            "past_attention": PastAttention}
