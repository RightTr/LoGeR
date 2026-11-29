"""Satellite alternating attention at LoGeR's existing Global layers."""

from copy import deepcopy
from functools import partial
import math

import torch
from torch import nn

from ..dinov2.layers import Mlp
from .attention import FlashAttentionRope
from .block import BlockRope


class SatelliteAlternatingAttention(nn.Module):
    def __init__(self, global_blocks, in_dim=1024, dim=1024, heads=16,
                 fourier_bands=8):
        super().__init__()
        self.projection = nn.Linear(in_dim, dim)
        self.position_projection = nn.Linear(4 * fourier_bands, dim)
        self.modality = nn.Parameter(torch.zeros(1, 1, dim))
        self.register_buffer("fourier_frequencies", 2.0 ** torch.arange(fourier_bands),
                             persistent=False)
        self.satellite_blocks = nn.ModuleList([
            BlockRope(
                dim=dim, num_heads=heads, mlp_ratio=4, qkv_bias=True,
                proj_bias=True, ffn_bias=True, drop_path=0,
                norm_layer=partial(nn.LayerNorm, eps=1e-6),
                act_layer=nn.GELU, ffn_layer=Mlp, init_values=0.01,
                qk_norm=True, attn_class=FlashAttentionRope, rope=None)
            for _ in range((len(global_blocks) + 1) // 2)])
        self.joint_blocks = nn.ModuleList([
            deepcopy(global_blocks[i]) for i in range(1, len(global_blocks), 2)])

    def initialize_joint_blocks(self, global_blocks):
        """Copy the corresponding pretrained Global Block after checkpoint loading."""
        for index, joint in enumerate(self.joint_blocks):
            joint.load_state_dict(global_blocks[2 * index + 1].state_dict())

    def initialize(self, features, coords):
        if features.ndim != 3 or features.shape[-1] != self.projection.in_features:
            raise ValueError("Expected DINOv2-L patch tokens [B,P,1024]")
        if coords is None or coords.shape != (*features.shape[:2], 2):
            raise ValueError("Expected original-DOP patch coordinates [B,P,2]")
        angles = (2 * math.pi * coords.to(device=features.device, dtype=torch.float32)[..., None]
                  * self.fourier_frequencies)
        x_angles, y_angles = angles.unbind(dim=2)
        fourier = torch.cat((x_angles.sin(), x_angles.cos(),
                             y_angles.sin(), y_angles.cos()), dim=-1)
        return self.projection(features) + self.position_projection(fourier) + self.modality

    def independent_stage(self, global_index, uav_block, uav, satellite, uav_pos):
        return (uav_block(uav, xpos=uav_pos),
                self.satellite_blocks[global_index // 2](satellite))

    def joint_stage(self, global_index, uav, satellite, uav_pos):
        combined = torch.cat((uav, satellite), dim=1)
        # LoGeR RoPE applies only to UAV Q/K; satellite position is in Fourier PE.
        updated = self.joint_blocks[global_index // 2](
            combined, xpos=uav_pos, rope_token_count=uav.shape[1])
        return updated.split((uav.shape[1], satellite.shape[1]), dim=1)
