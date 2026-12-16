"""LoopMap-style recurrent initialization for satellite state across chunks."""

import torch
from torch import nn


class SatelliteStateFusion(nn.Module):
    """A_t = W_X S_0 + W_Z S_(t-1) + b, initialized to return S_0 exactly."""

    def __init__(self):
        super().__init__()
        dim = 1024
        self.proj = nn.Linear(2 * dim, dim)
        with torch.no_grad():
            self.proj.weight.zero_()
            self.proj.weight[:, :dim].copy_(torch.eye(dim))
            self.proj.bias.zero_()

    def forward(self, satellite0, previous_state=None):
        if previous_state is None:
            return satellite0
        return self.proj(torch.cat((satellite0, previous_state), dim=-1))
