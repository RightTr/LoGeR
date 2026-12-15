"""Satellite-only transformer blocks which read, but never modify, UAV tokens."""

import math
import torch
from torch import nn
from torch.nn import functional as F


class SatelliteCrossBlock(nn.Module):
    """Pre-norm satellite self-attention, read-only UAV cross-attention and MLP."""
    def __init__(self, satellite_dim=512, uav_dim=1024, heads=8, mlp_ratio=4., gate_init=.1):
        super().__init__()
        if satellite_dim % heads:
            raise ValueError("satellite_dim must be divisible by heads")
        self.heads, self.head_dim = heads, satellite_dim // heads
        self.self_norm = nn.LayerNorm(satellite_dim)
        self.self_qkv = nn.Linear(satellite_dim, 3 * satellite_dim)
        self.self_out = nn.Linear(satellite_dim, satellite_dim)
        self.cross_q_norm = nn.LayerNorm(satellite_dim)
        self.uav_kv_norm = nn.LayerNorm(uav_dim)
        self.cross_q = nn.Linear(satellite_dim, satellite_dim)
        # Deliberately project frozen LoGeR 1024D K/V to the 512D satellite space.
        self.uav_kv = nn.Linear(uav_dim, 2 * satellite_dim)
        self.cross_out = nn.Linear(satellite_dim, satellite_dim)
        self.mlp_norm = nn.LayerNorm(satellite_dim)
        hidden = int(satellite_dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(satellite_dim, hidden), nn.GELU(), nn.Linear(hidden, satellite_dim))
        self.gate = nn.Parameter(torch.tensor(math.atanh(gate_init), dtype=torch.float32))

    def _heads(self, tokens):
        batch, count, _ = tokens.shape
        return tokens.reshape(batch, count, self.heads, self.head_dim).transpose(1, 2)

    def forward(self, satellite_tokens, uav_tokens):
        q, k, v = self.self_qkv(self.self_norm(satellite_tokens)).chunk(3, dim=-1)
        update = F.scaled_dot_product_attention(self._heads(q), self._heads(k), self._heads(v), dropout_p=0.)
        satellite_tokens = satellite_tokens + self.self_out(update.transpose(1, 2).reshape_as(satellite_tokens))

        q = self._heads(self.cross_q(self.cross_q_norm(satellite_tokens)))
        k, v = self.uav_kv(self.uav_kv_norm(uav_tokens)).chunk(2, dim=-1)
        update = F.scaled_dot_product_attention(q, self._heads(k), self._heads(v), dropout_p=0.)
        update = self.gate.tanh() * self.cross_out(update.transpose(1, 2).reshape_as(satellite_tokens))
        ratio = update.detach().float().norm() / satellite_tokens.detach().float().norm().clamp_min(1e-8)
        satellite_tokens = satellite_tokens + update
        return satellite_tokens + self.mlp(self.mlp_norm(satellite_tokens)), ratio
