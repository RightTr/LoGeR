"""Spatial satellite readout added to LoGeR's existing final injection."""

import torch
from torch import nn
from torch.nn import functional as F


class SatelliteSpatialInjection(nn.Module):
    def __init__(self, uav_dim=2048, satellite_dim=1024, hidden_dim=256):
        super().__init__()
        self.query = nn.Linear(uav_dim, hidden_dim)
        self.key = nn.Linear(satellite_dim, hidden_dim)
        self.value = nn.Linear(satellite_dim, hidden_dim)
        self.coords = nn.Linear(2, hidden_dim)
        self.attention = nn.MultiheadAttention(hidden_dim, 4, batch_first=True)
        self.output = nn.Linear(hidden_dim, uav_dim)
        self.gate = nn.Parameter(torch.zeros(()))

    def forward(self, uav, satellite, satellite_coords, grid_size):
        batch, frames, patches, channels = uav.shape
        height, width = grid_size
        stride = max(1, (max(height, width) + 31) // 32)
        sat = satellite.transpose(1, 2).reshape(batch, -1, height, width)
        coords = satellite_coords.transpose(1, 2).reshape(batch, 2, height, width)
        if stride > 1:
            sat = F.avg_pool2d(sat, stride, stride, ceil_mode=True)
            coords = F.avg_pool2d(coords, stride, stride, ceil_mode=True)
        sat = sat.flatten(2).transpose(1, 2).float()
        coords = coords.flatten(2).transpose(1, 2).float()
        coords = coords / coords.new_tensor((max(width - 1, 1), max(height - 1, 1)))
        query = self.query(uav.reshape(batch, frames * patches, channels).float())
        key = self.key(sat) + self.coords(coords)
        value = self.value(sat)
        read, _ = self.attention(query, key, value, need_weights=False)
        residual = self.output(read).reshape(batch, frames, patches, channels)
        return uav + self.gate * residual.to(uav.dtype)
