"""Cross3R-inspired fusion with learned pooling for LoGeR's dynamic token grids."""

import math
import torch
from torch import nn
from torch.nn import functional as F


class SatelliteMultiScaleFusion(nn.Module):
    def __init__(self, num_stages: int = 9):
        super().__init__()
        self.layer_logits = nn.Parameter(torch.zeros(num_stages))

    def forward(self, states):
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


class SatelliteOrthographicHead(nn.Module):
    """Pixel-grid orthographic pointmap and a satellite pose in the UAV frame."""

    def __init__(self, dim: int):
        super().__init__()
        self.scale_head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 256),
                                        nn.GELU(), nn.Linear(256, 1))
        self.depth_head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 128),
                                        nn.GELU(), nn.Linear(128, 1))
        self.confidence_head = nn.Linear(dim, 1)
        self.pose_head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 256),
                                       nn.GELU(), nn.Linear(256, 9))
        nn.init.normal_(self.scale_head[-1].weight, std=1e-4)
        nn.init.constant_(self.scale_head[-1].bias, -7.0)
        nn.init.zeros_(self.pose_head[-1].weight)
        nn.init.zeros_(self.pose_head[-1].bias)

    def forward(self, tokens, grid_size):
        batch = tokens.shape[0]
        grid_h, grid_w = grid_size
        tokens = tokens.float()
        pooled = tokens.mean(1)
        rho = F.softplus(self.scale_head(pooled).squeeze(-1)) + 1e-6
        depth_patch = self.depth_head(tokens).transpose(1, 2).reshape(batch, 1, grid_h, grid_w)
        conf_patch = self.confidence_head(tokens).transpose(1, 2).reshape(batch, 1, grid_h, grid_w)
        size = (grid_h * 14, grid_w * 14)
        depth = F.softplus(F.interpolate(depth_patch, size=size, mode="bilinear", align_corners=False)) + 1e-6
        confidence = F.interpolate(conf_patch, size=size, mode="bilinear", align_corners=False)
        yy, xx = torch.meshgrid(torch.arange(size[0], device=tokens.device),
                                torch.arange(size[1], device=tokens.device), indexing="ij")
        pixels = torch.stack((xx + .5 - size[1] / 2, yy + .5 - size[0] / 2), -1).float()
        points = torch.cat((pixels[None].expand(batch, -1, -1, -1) *
                            rho[:, None, None, None], depth.permute(0, 2, 3, 1)), -1)
        pose_values = self.pose_head(pooled)
        a = F.normalize(pose_values[:, :3] + torch.tensor([1., 0., 0.], device=tokens.device), dim=-1)
        b = pose_values[:, 3:6] + torch.tensor([0., 1., 0.], device=tokens.device)
        b = F.normalize(b - (a * b).sum(-1, keepdim=True) * a, dim=-1)
        rotation = torch.stack((a, b, torch.cross(a, b, dim=-1)), -1)
        pose = torch.eye(4, device=tokens.device).expand(batch, -1, -1).clone()
        pose[:, :3, :3] = rotation
        pose[:, :3, 3] = pose_values[:, 6:9]
        return {"rho": rho, "depth": depth[:, 0], "points": points,
                "confidence_logits": confidence[:, 0], "pose": pose}
