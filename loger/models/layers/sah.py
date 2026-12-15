"""Satellite alignment head and canonical-to-DOP projection helpers."""
import math
import torch
from torch import nn
from torch.nn import functional as F


def activate_phi(raw):
    raw = raw.float()
    return torch.cat((F.normalize(raw[..., :3], dim=-1), F.normalize(raw[..., 3:5], dim=-1), raw[..., 5:]), -1)


class SatelliteSAH(nn.Module):
    """Final satellite self-attention plus a parameter-shared Refine4 readout."""
    def __init__(self, satellite_dim=512, camera_dim=1024, heads=8, hidden_dim=512, refinements=4):
        super().__init__()
        self.refinements = refinements
        self.final_norm = nn.LayerNorm(satellite_dim)
        self.final_attn = nn.MultiheadAttention(satellite_dim, heads, batch_first=True)
        self.camera_projection = nn.Sequential(nn.LayerNorm(camera_dim), nn.Linear(camera_dim, satellite_dim))
        self.context_norm = nn.LayerNorm(2 * satellite_dim)
        self.refine = nn.Sequential(nn.Linear(2 * satellite_dim + 8, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, 8))
        nn.init.normal_(self.refine[-1].weight, std=1e-4)
        nn.init.zeros_(self.refine[-1].bias)
        self.register_buffer('initial', torch.tensor((0., 0., 1., 1., 0., math.log(256.), 0., 0.)))

    def forward(self, satellite, camera_tokens, dop_size_hw):
        normalized = self.final_norm(satellite)
        satellite = satellite + self.final_attn(normalized, normalized, normalized, need_weights=False)[0]
        # Camera tokens are spatially pooled from the final camera decoder, one per frame.
        cameras = self.camera_projection(camera_tokens)
        context = self.context_norm(torch.cat((satellite[:, 0], cameras.mean(1)), dim=-1))
        hw = torch.as_tensor(dop_size_hw, device=context.device, dtype=torch.float32).reshape(-1, 2)
        raw = self.initial.expand(context.shape[0], -1).clone()
        raw[:, 6:8] = (hw.flip(-1) - 1) / 2
        for _ in range(self.refinements):
            raw = raw + self.refine(torch.cat((context, activate_phi(raw)), dim=-1)).float()
        return activate_phi(raw)


def canonicalize_geometry(points, camera_poses, grid_size=64, valid_mask=None, reference=None):
    """Differentiable Terra3R gauge, shared by every window of one sequence."""
    points, poses = points.float(), camera_poses.float()
    if reference is None:
        origin, rotation = poses[:, 0, :3, 3], poses[:, 0, :3, :3]
        height, width = points.shape[2:4]
        rows = torch.linspace(0, height - 1, min(height, grid_size), device=points.device).long()
        cols = torch.linspace(0, width - 1, min(width, grid_size), device=points.device).long()
        first_points = points[:, 0].index_select(1, rows).index_select(2, cols)
        distances = (first_points - origin[:, None, None]).norm(dim=-1).flatten(1)
        if valid_mask is not None:
            sampled_valid = valid_mask[:, 0].index_select(1, rows).index_select(2, cols).flatten(1)
            distances = distances.masked_fill(~sampled_valid, float('nan'))
        scale = distances.nanmedian(1).values
    else:
        origin, scale, rotation = reference['origin'], reference['scale'], reference['rotation']
    return {'points': (points - origin[:, None, None, None]) / scale[:, None, None, None, None],
            'cameras': (poses[:, :, :3, 3] - origin[:, None]) / scale[:, None, None],
            'origin': origin, 'rotation': rotation, 'scale': scale}


def project_to_dop_3d(points, phi):
    phi, gravity = activate_phi(phi), activate_phi(phi)[:, :3]
    ex, ey = gravity.new_tensor((1., 0., 0.)).expand_as(gravity), gravity.new_tensor((0., 1., 0.)).expand_as(gravity)
    reference = torch.where((gravity[:, :1].abs() < .9), ex, ey)
    a = F.normalize(reference - (reference * gravity).sum(-1, keepdim=True) * gravity, dim=-1)
    b = torch.cross(gravity, a, dim=-1)
    c, s = phi[:, 3:4], phi[:, 4:5]
    axes = torch.stack((c * a + s * b, s * a - c * b, gravity), -1)
    flat = points.float().reshape(points.shape[0], -1, 3)
    xyz = flat @ axes * phi[:, None, 5:6].exp()
    offset = torch.cat((phi[:, 6:8], phi.new_zeros(len(phi), 1)), -1)
    return (xyz + offset[:, None]).reshape(*points.shape[:-1], 3)


def project_to_dop(points, phi):
    return project_to_dop_3d(points, phi)[..., :2]
