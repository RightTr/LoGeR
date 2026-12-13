"""Read-only satellite queries over LoGeR decoder states."""
import torch
from torch import nn
from torch.nn import functional as F


class SatelliteCrossBlock(nn.Module):
    """Only S changes: S + tanh(gate) * Attention(Q=S, K=U, V=U)."""
    def __init__(self, dim=1024, heads=16, gate_init=1e-3):
        super().__init__()
        self.heads, self.head_dim = heads, dim // heads
        self.satellite_norm = nn.LayerNorm(dim)
        self.uav_norm = nn.LayerNorm(dim)
        self.query = nn.Linear(dim, dim)
        self.key_value = nn.Linear(dim, 2 * dim)
        self.output = nn.Linear(dim, dim)
        self.gate = nn.Parameter(torch.tensor(float(gate_init)))

    def forward(self, satellite_tokens, uav_tokens):
        batch, count, dim = satellite_tokens.shape
        uav = self.uav_norm(uav_tokens)
        q = self.query(self.satellite_norm(satellite_tokens))
        k, v = self.key_value(uav).chunk(2, -1)
        def split(x):
            return x.reshape(batch, -1, self.heads, self.head_dim).transpose(1, 2)
        update = F.scaled_dot_product_attention(split(q), split(k), split(v), dropout_p=0.)
        update = update.transpose(1, 2).reshape(batch, count, dim)
        return satellite_tokens + self.gate.tanh() * self.output(update)
