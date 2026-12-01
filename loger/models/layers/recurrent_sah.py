"""Shared delta refinement for UAV-to-DOP alignment."""

import torch
from torch import nn
from torch.nn import functional as F

from loger.utils.geometry import homogenize_points


def decode_alignment(state):
    """Decode zero state as up gravity, zero yaw, unit scale, and zero XY."""
    gravity = F.normalize(state[..., :3] + state.new_tensor((0, 0, 1)), dim=-1)
    yaw = F.normalize(state[..., 3:5] + state.new_tensor((1, 0)), dim=-1)
    return {"gravity": gravity, "yaw": yaw, "scale": state[..., 5].exp(),
            "xy": state[..., 6:8]}


def alignment_rotation(decoded):
    """Build a proper local-to-ENU rotation from gravity and horizontal yaw."""
    up = decoded["gravity"]
    horizontal = torch.cat((decoded["yaw"], torch.zeros_like(up[..., :1])), dim=-1)
    east = F.normalize(horizontal - (horizontal * up).sum(-1, keepdim=True) * up,
                       dim=-1)
    north = torch.cross(up, east, dim=-1)
    return torch.stack((east, north, up), dim=-1)


def compose_alignment(state, delta):
    """Compose gravity and yaw on their unit manifolds; add log scale and XY."""
    old = decode_alignment(state)
    gravity = F.normalize(old["gravity"] + delta[..., :3], dim=-1)
    delta_yaw = F.normalize(delta[..., 3:5] + delta.new_tensor((1, 0)), dim=-1)
    cos = old["yaw"][..., 0] * delta_yaw[..., 0] - old["yaw"][..., 1] * delta_yaw[..., 1]
    sin = old["yaw"][..., 1] * delta_yaw[..., 0] + old["yaw"][..., 0] * delta_yaw[..., 1]
    return torch.cat((gravity - gravity.new_tensor((0, 0, 1)),
                      cos[..., None] - 1, sin[..., None],
                      state[..., 5:8] + delta[..., 5:8]), dim=-1)


def se3_chunk_transform(previous_overlap, current):
    """Rigidly align the first shared camera; also used by LoGeR's SE(3) merge."""
    previous = previous_overlap[:, 0].float()
    first = current[:, 0].float()
    rotation = previous[:, :3, :3] @ first[:, :3, :3].transpose(-1, -2)
    translation = previous[:, :3, 3] - (
        rotation @ first[:, :3, 3, None]).squeeze(-1)
    return rotation, translation


def align_chunk_geometry(current, local_points, previous_overlap=None):
    """Put cameras and sparse point anchors in the first chunk's SE(3) frame."""
    current = current.float()
    batch = current.shape[0]
    if previous_overlap is None:
        rotation = torch.eye(3, device=current.device).expand(batch, -1, -1)
        translation = current.new_zeros(batch, 3)
    else:
        rotation, translation = se3_chunk_transform(previous_overlap, current)
    aligned = current.clone()
    aligned[:, :, :3, :3] = rotation[:, None] @ current[:, :, :3, :3]
    aligned[:, :, :3, 3] = (
        rotation[:, None] @ current[:, :, :3, 3, None]).squeeze(-1) + translation[:, None]
    sparse = local_points[:, :, ::8, ::8].float()
    anchors = torch.einsum("bfij,bfhwj->bfhwi", aligned,
                           homogenize_points(sparse))[..., :3]
    return aligned, anchors, sparse[..., 2] > 0


def apply_geo_alignment(poses, points, decoded, crop_center, crop_span):
    """Apply the latest SAH once to reference geometry; Z remains relative."""
    rotation = alignment_rotation(decoded)
    scale = decoded["scale"]
    translation_xy = crop_center + decoded["xy"] * crop_span
    geo_poses = poses.float().clone()
    geo_poses[..., :3, :3] = rotation[:, None] @ geo_poses[..., :3, :3]
    centers = torch.einsum("bij,bfj->bfi", rotation, poses[..., :3, 3].float())
    centers = centers * scale[:, None, None]
    centers[..., :2] += translation_xy[:, None]
    geo_poses[..., :3, 3] = centers
    geo_points = torch.einsum("bij,bfhwj->bfhwi", rotation, points.float())
    geo_points = geo_points * scale[:, None, None, None, None]
    geo_points[..., :2] += translation_xy[:, None, None, None]
    return geo_poses, geo_points


class RecurrentSAH(nn.Module):
    """One shared readout refines the same alignment four times per chunk."""

    def __init__(self, uav_dim=2048, sat_dim=1024, hidden_dim=512,
                 heads=8, depth=2, steps=4):
        super().__init__()
        self.steps = steps
        self.uav_proj = nn.Sequential(nn.LayerNorm(uav_dim), nn.Linear(uav_dim, hidden_dim))
        self.sat_proj = nn.Sequential(nn.LayerNorm(sat_dim), nn.Linear(sat_dim, hidden_dim))
        self.state_proj = nn.Linear(8, hidden_dim)
        self.attention = nn.ModuleList([
            nn.MultiheadAttention(hidden_dim, heads, batch_first=True)
            for _ in range(depth)
        ])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(depth)])
        self.memory_update = nn.GRUCell(hidden_dim, hidden_dim)
        self.delta_head = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, 8))
        nn.init.zeros_(self.delta_head[-1].weight)
        nn.init.zeros_(self.delta_head[-1].bias)

    def forward(self, uav_tokens, satellite_tokens, state=None, memory=None, steps=None):
        batch = uav_tokens.shape[0]
        if state is None:
            state = uav_tokens.new_zeros(batch, 8, dtype=torch.float32)
        if memory is None:
            memory = uav_tokens.new_zeros(batch, self.memory_update.hidden_size,
                                          dtype=torch.float32)
        uav = self.uav_proj(uav_tokens.float())
        satellite = self.sat_proj(satellite_tokens.float())
        evidence = torch.cat((uav, satellite), dim=1)
        uav_summary = uav.mean(dim=1)
        iterations = []
        for _ in range(self.steps if steps is None else steps):
            query = (self.state_proj(state) + memory + uav_summary)[:, None]
            for attention, norm in zip(self.attention, self.norms):
                update, _ = attention(query, evidence, evidence, need_weights=False)
                query = norm(query + update)
            memory = self.memory_update(query[:, 0], memory)
            delta = self.delta_head(memory)
            state = compose_alignment(state, delta)
            iterations.append({"delta": delta, "state": state,
                               "decoded": decode_alignment(state)})
        return {"state": state, "memory": memory,
                "decoded": iterations[-1]["decoded"], "iterations": iterations}
