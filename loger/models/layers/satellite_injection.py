"""Cross3R-inspired fusion with learned pooling for LoGeR's dynamic token grids."""

import math
import torch
from torch import nn


class SatelliteMultiScaleFusion(nn.Module):
    def __init__(self, num_stages: int = 9):
        super().__init__()
        self.layer_logits = nn.Parameter(torch.zeros(num_stages))

    def forward(self, states):
        if len(states) != self.layer_logits.numel():
            raise ValueError("Expected one satellite state from each odd Global layer")
        weights = self.layer_logits.softmax(dim=0)
        return sum(weight * state for weight, state in zip(weights, states))


class SatelliteFeatureInjection(nn.Module):
    def __init__(self, satellite_dim: int, perspective_dim: int):
        super().__init__()
        self.token_mlp = nn.Sequential(
            nn.LayerNorm(satellite_dim),
            nn.Linear(satellite_dim, satellite_dim),
            nn.GELU(),
            nn.Linear(satellite_dim, satellite_dim),
        )
        # LoGeR adaptation: a learned query reduces a variable-length satellite
        # sequence to the single context required by broadcast addition.
        self.pool_query = nn.Parameter(torch.randn(satellite_dim) * 0.02)
        self.context_projection = nn.Linear(satellite_dim, perspective_dim)

    def forward(self, perspective, context):
        """Broadcast satellite context over [batch, frames, tokens, channels]."""
        satellite_tokens = self.token_mlp(context)
        scores = (satellite_tokens.float() * self.pool_query.float()).sum(dim=-1)
        weights = (scores / math.sqrt(satellite_tokens.shape[-1])).softmax(dim=-1)
        pooled = (weights.to(satellite_tokens.dtype)[..., None] * satellite_tokens).sum(dim=1, keepdim=True)
        injected = self.context_projection(pooled).to(perspective.dtype)
        return perspective + injected[:, None]
