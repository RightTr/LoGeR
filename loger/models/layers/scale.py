"""Satellite-guided scale token and metric scale prediction."""

import torch
from torch import Tensor, nn


class SatelliteScaleHead(nn.Module):
    def __init__(self, dim: int = 1024, geometry_dim: int = 2048,
                 hidden_dim: int = 256, heads: int = 4):
        super().__init__()
        self.scale_token = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.extent_embedding = nn.Sequential(
            nn.Linear(2, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, dim)
        )
        nn.init.zeros_(self.extent_embedding[-1].weight)
        nn.init.zeros_(self.extent_embedding[-1].bias)

        self.query_norm = nn.LayerNorm(dim)
        self.geometry_norm = nn.LayerNorm(geometry_dim)
        self.query = nn.Linear(dim, hidden_dim)
        self.key_value = nn.Linear(geometry_dim, 2 * hidden_dim)
        self.attention = nn.MultiheadAttention(hidden_dim, heads, batch_first=True)
        self.readout = nn.Sequential(nn.Linear(hidden_dim, dim), nn.LayerNorm(dim))
        self.scale = nn.Sequential(
            nn.Linear(dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, 1)
        )
        nn.init.zeros_(self.scale[-1].weight)
        nn.init.zeros_(self.scale[-1].bias)

    @staticmethod
    def _region_extent(image_hw: Tensor) -> Tensor:
        height, width = image_hw.float().unbind(-1)
        return torch.stack((width / 16, height / 16), dim=-1).log()

    def region_embedding(self, image_hw: Tensor, dtype: torch.dtype) -> Tensor:
        extent = self._region_extent(image_hw)
        return self.extent_embedding(extent[:, None]).to(dtype)

    def initialize(self, image_hw: Tensor) -> Tensor:
        extent = self.region_embedding(image_hw, self.scale_token.dtype)
        return self.scale_token.expand(image_hw.shape[0], -1, -1) + extent

    def predict(self, scale_token: Tensor, geometry_tokens: Tensor,
                gsd: Tensor) -> tuple[Tensor, Tensor]:
        query = self.query(self.query_norm(scale_token))
        key, value = self.key_value(self.geometry_norm(geometry_tokens)).chunk(2, dim=-1)
        read = self.attention(query, key, value, need_weights=False)[0]
        hidden = scale_token + self.readout(read)
        log_pixel_scale = self.scale(hidden.float()).squeeze(-1).squeeze(-1)
        gsd = gsd.float()
        return log_pixel_scale, gsd * log_pixel_scale.exp()
