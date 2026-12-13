"""Single MLP alignment readout; all pixel coordinates refer to the source DOP."""
import math

import torch
from torch import nn
from torch.nn import functional as F


def activate_phi(raw):
    raw = raw.float()
    gravity, yaw = raw[..., :3], raw[..., 3:5]
    return torch.cat((F.normalize(gravity, dim=-1), F.normalize(yaw, dim=-1), raw[..., 5:]), -1)


class SatelliteSAH(nn.Module):
    def __init__(self, dim=1024, hidden_dim=512):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(2 * dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, 8))
        nn.init.normal_(self.mlp[-1].weight, std=1e-4)
        nn.init.zeros_(self.mlp[-1].bias)
        self.register_buffer('initial', torch.tensor((0., 0., 1., 1., 0., math.log(256.), 0., 0.)))

    def forward(self, satellite, dop_size_hw):
        features = torch.cat((satellite[:, 0], satellite[:, 1:].mean(1)), -1)
        delta = self.mlp(features).float()
        hw = torch.as_tensor(dop_size_hw, device=features.device, dtype=torch.float32)
        hw = hw.reshape(-1, 2).expand(features.shape[0], -1)
        # Terra3R-style pixel-space residual, initialized at the DOP center.
        raw = delta + self.initial
        raw = torch.cat((raw[:, :6], (hw.flip(-1) - 1) / 2 + delta[:, 6:]), -1)
        return activate_phi(raw)


def canonicalize_geometry(points, camera_poses, grid_size=64, valid_mask=None, reference=None):
    """Differentiable Terra3R gauge, shared by every window of one sequence."""
    points, poses = points.float(), camera_poses.float()
    if reference is None:
        origin = poses[:, 0, :3, 3]
        rotation = poses[:, 0, :3, :3]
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
    canonical_points = (points - origin[:, None, None, None]) / scale[:, None, None, None, None]
    cameras = (poses[:, :, :3, 3] - origin[:, None]) / scale[:, None, None]
    return {'points': canonical_points, 'cameras': cameras, 'origin': origin,
            'rotation': rotation, 'scale': scale}


def project_to_dop_3d(points, phi):
    """Canonical 3D -> (u, v, relative height), all in source-DOP pixel units."""
    phi = activate_phi(phi)
    gravity = phi[:, :3]
    ex = gravity.new_tensor((1., 0., 0.)).expand_as(gravity)
    ey = gravity.new_tensor((0., 1., 0.)).expand_as(gravity)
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
    """Canonical 3D -> source DOP pixels (u right, v down)."""
    return project_to_dop_3d(points, phi)[..., :2]
