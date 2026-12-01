"""Causal per-chunk scale correction from UAV and satellite features."""

import torch
from torch import nn


class RecurrentRhoHead(nn.Module):
    def __init__(self, uav_dim=2048, satellite_dim=1024, hidden_dim=256):
        super().__init__()
        self.uav_projection = nn.Linear(uav_dim, hidden_dim)
        self.satellite_projection = nn.Linear(satellite_dim, hidden_dim)
        self.state_projection = nn.Linear(1, hidden_dim)
        self.attention = nn.MultiheadAttention(hidden_dim, 4, batch_first=True)
        self.delta_head = nn.Sequential(nn.LayerNorm(hidden_dim),
                                        nn.Linear(hidden_dim, hidden_dim), nn.GELU(),
                                        nn.Linear(hidden_dim, 1))
        nn.init.zeros_(self.delta_head[-1].weight)
        nn.init.zeros_(self.delta_head[-1].bias)

    def forward(self, uav_views, satellite_tokens, previous_log_rho):
        query = self.uav_projection(uav_views.float())
        query = query + self.state_projection(previous_log_rho[:, None])[:, None]
        satellite = self.satellite_projection(satellite_tokens.float())
        read, _ = self.attention(query, satellite, satellite, need_weights=False)
        delta = 0.1 * torch.tanh(self.delta_head(read.mean(dim=1)).squeeze(-1))
        return previous_log_rho + delta, delta


def correct_chunk_scale(local_points, camera_poses, factor):
    """Scale local geometry and camera baselines about the chunk's first center."""
    scale = factor[:, None, None, None, None]
    corrected_points = local_points * scale
    centers = camera_poses[..., :3, 3]
    corrected_centers = centers[:, :1] + factor[:, None, None] * (centers - centers[:, :1])
    corrected_poses = torch.cat((
        torch.cat((camera_poses[..., :3, :3], corrected_centers[..., None]), dim=-1),
        camera_poses[..., 3:4, :]), dim=-2)
    return corrected_points, corrected_poses
