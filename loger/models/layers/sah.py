"""X-VGGT-style recurrent Satellite Alignment Head and projection helpers."""
import math
import torch
from torch import nn
from torch.nn import functional as F


DOP_PIXEL_UNIT = 512.0


def activate_phi(raw):
    raw = raw.float()
    return torch.cat((F.normalize(raw[..., :3], dim=-1), F.normalize(raw[..., 3:5], dim=-1), raw[..., 5:]), -1)


class SatelliteSAH(nn.Module):
    """Shared Transformer refinement over all camera tokens and one satellite token."""
    dim = 1024
    heads = 16

    def __init__(self, depth=2, mlp_ratio=4., refinements=4):
        super().__init__()
        self.refinements = refinements
        self.camera_projection = nn.Sequential(nn.LayerNorm(2048), nn.Linear(2048, self.dim))
        # Satellite state is already native DINOv2-L width; normalisation is
        # sufficient and deliberately does not introduce a channel projection.
        self.satellite_projection = nn.LayerNorm(self.dim)
        layer = nn.TransformerEncoderLayer(self.dim, self.heads, int(self.dim * mlp_ratio), batch_first=True,
                                           norm_first=True, activation='gelu', dropout=0.)
        self.transformer = nn.TransformerEncoder(layer, depth, norm=nn.LayerNorm(self.dim))
        self.empty_alignment = nn.Parameter(torch.zeros(1, 1, self.dim))
        self.alignment_embedding = nn.Sequential(nn.Linear(8, self.dim), nn.GELU(), nn.Linear(self.dim, self.dim))
        self.normalized_head = nn.Linear(self.dim, 8)
        nn.init.normal_(self.normalized_head.weight, std=1e-4)
        nn.init.zeros_(self.normalized_head.bias)
        self.register_buffer('initial', torch.tensor((0., 0., 1., 1., 0., math.log(256.), 0., 0.)))

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        # Legacy outputs 6:8 were pixel deltas. Rename the head in new checkpoints
        # so a second load cannot apply the conversion twice.
        for name in ('weight', 'bias'):
            old = prefix + 'alignment_head.' + name
            if old in state_dict:
                value = state_dict.pop(old).clone()
                value[6:8] /= DOP_PIXEL_UNIT
                state_dict[prefix + 'normalized_head.' + name] = value
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def forward(self, camera_tokens, satellite_view, dop_size_hw):
        cameras = self.camera_projection(camera_tokens)
        satellite = self.satellite_projection(satellite_view).unsqueeze(1)
        tokens = torch.cat((cameras, satellite), dim=1)
        hw = torch.as_tensor(dop_size_hw, device=tokens.device, dtype=torch.float32).reshape(-1, 2)
        center = (hw.flip(-1) - 1) / 2
        # XY stays center-relative in units of 512 pixels throughout refinement.
        raw = self.initial.float().expand(tokens.shape[0], -1)
        steps = []
        for step in range(self.refinements):
            if step == 0:
                condition = self.empty_alignment.expand(tokens.shape[0], -1, -1)
            else:
                condition_phi = activate_phi(raw)
                condition_phi[:, 5] -= math.log(256.)
                condition = self.alignment_embedding(condition_phi).unsqueeze(1)
            conditioned = tokens.clone()
            conditioned[:, -1:] = conditioned[:, -1:] + condition
            update = self.transformer(conditioned)[:, -1]
            raw = raw + self.normalized_head(update).float()
            xy_pixels = center + raw[:, 6:8] * DOP_PIXEL_UNIT
            steps.append(torch.cat((activate_phi(raw)[:, :6], xy_pixels), dim=-1))
        return {'phi': steps[-1], 'phi_steps': steps}


def canonicalize_geometry(points, camera_poses, grid_size=64, valid_mask=None, reference=None):
    points, poses = points.float(), camera_poses.float()
    if reference is None:
        origin, rotation = poses[:, 0, :3, 3], poses[:, 0, :3, :3]
        height, width = points.shape[2:4]
        rows = torch.linspace(0, height - 1, min(height, grid_size), device=points.device).long()
        cols = torch.linspace(0, width - 1, min(width, grid_size), device=points.device).long()
        first = points[:, 0].index_select(1, rows).index_select(2, cols)
        distances = (first - origin[:, None, None]).norm(dim=-1).flatten(1)
        if valid_mask is not None:
            valid = valid_mask[:, 0].index_select(1, rows).index_select(2, cols).flatten(1)
            distances = distances.masked_fill(~valid, float('nan'))
        scale = distances.masked_fill(~torch.isfinite(distances), float('nan')).nanmedian(1).values
    else:
        origin, scale, rotation = reference['origin'], reference['scale'], reference['rotation']
    # Preserve raw scale for rejection by JointLoss.
    divisor = torch.where(torch.isfinite(scale) & (scale > 1e-8), scale, 1.)
    return {'points': (points - origin[:, None, None, None]) / divisor[:, None, None, None, None],
            'cameras': (poses[:, :, :3, 3] - origin[:, None]) / divisor[:, None, None],
            'origin': origin, 'rotation': rotation, 'scale': scale}


def project_to_dop_3d(points, phi):
    phi = activate_phi(phi); gravity = phi[:, :3]
    ex, ey = gravity.new_tensor((1., 0., 0.)).expand_as(gravity), gravity.new_tensor((0., 1., 0.)).expand_as(gravity)
    reference = torch.where(gravity[:, :1].abs() < .9, ex, ey)
    a = F.normalize(reference - (reference * gravity).sum(-1, keepdim=True) * gravity, dim=-1)
    b = torch.cross(gravity, a, dim=-1)
    c, s = phi[:, 3:4], phi[:, 4:5]
    axes = torch.stack((c * a + s * b, s * a - c * b, gravity), -1)
    flat = points.float().reshape(points.shape[0], -1, 3)
    # Autocast would downcast even float32 matmul inputs.
    with torch.autocast(device_type=flat.device.type, enabled=False):
        xyz = flat @ axes * phi[:, None, 5:6].clamp(-80., 80.).exp()
    offset = torch.cat((phi[:, 6:8], phi.new_zeros(len(phi), 1)), -1)
    return (xyz + offset[:, None]).reshape(*points.shape[:-1], 3)


def project_to_dop(points, phi): return project_to_dop_3d(points, phi)[..., :2]
