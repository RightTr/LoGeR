"""Encode full DOP images into overlap-merged frozen DINOv2-L patch maps."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
import torch.nn.functional as F
from PIL import Image

from .dinov2.hub.backbones import dinov2_vitl14_reg


class SatelliteEncoder(nn.Module):
    """Frozen DINOv2-L/14-Reg with tiled full-map inference and feathered blending."""

    patch_size = 14
    embed_dim = 1024
    tile_size = 518
    tile_stride = 400
    output_grid = 128

    def __init__(self, pretrained: bool = True, tile_batch_size: int = 4):
        super().__init__()
        self.backbone = dinov2_vitl14_reg(pretrained=pretrained)
        del self.backbone.mask_token
        self.tile_batch_size = int(tile_batch_size)
        self.register_buffer("image_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("image_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.requires_grad_(False)
        self.eval()

    def train(self, mode: bool = True):
        super().train(False)
        self.backbone.eval()
        return self

    @staticmethod
    def _starts(length: int, tile: int, stride: int) -> list[int]:
        if length <= tile:
            return [0]
        starts = list(range(0, length - tile + 1, stride))
        final = length - tile
        if starts[-1] != final:
            starts.append(final)
        return starts

    @torch.no_grad()
    def encode_path(self, path: str | Path, device: torch.device | str) -> Tensor:
        """Return [1,1024,128,128] features merged in original DOP coordinates."""
        device = torch.device(device)
        with Image.open(path) as source:
            rgb = np.asarray(source.convert("RGB"), dtype=np.uint8).copy()
        image = torch.from_numpy(rgb).permute(2, 0, 1).float().div_(255)
        return self.encode_image(image, device)

    @torch.no_grad()
    def encode_image(self, image: Tensor, device: torch.device | str) -> Tensor:
        """Encode a prepared RGB crop [3,H,W] in its own pixel coordinate frame."""
        device = torch.device(device)
        image = image.detach().float()
        source_height, source_width = image.shape[-2:]
        _, height, width = image.shape
        tile = self.tile_size
        if height < tile or width < tile:
            pad_h, pad_w = max(0, tile - height), max(0, tile - width)
            image = F.pad(image, (0, pad_w, 0, pad_h), mode="replicate")
            height, width = image.shape[-2:]

        origins = [(y, x) for y in self._starts(height, tile, self.tile_stride)
                   for x in self._starts(width, tile, self.tile_stride)]
        feature_sum = torch.zeros(1, self.embed_dim, self.output_grid, self.output_grid,
                                  device=device, dtype=torch.float32)
        weight_sum = torch.zeros(1, 1, self.output_grid, self.output_grid,
                                 device=device, dtype=torch.float32)

        global_x = (torch.arange(self.output_grid, device=device, dtype=torch.float32) + 0.5) * (
            source_width / self.output_grid)
        global_y = (torch.arange(self.output_grid, device=device, dtype=torch.float32) + 0.5) * (
            source_height / self.output_grid)
        for start in range(0, len(origins), self.tile_batch_size):
            batch_origins = origins[start:start + self.tile_batch_size]
            crop_batch = torch.stack([image[:, y:y + tile, x:x + tile] for y, x in batch_origins])
            crop_batch = crop_batch.to(device, non_blocking=True)
            crop_batch = (crop_batch - self.image_mean) / self.image_std
            encoded = self.backbone(crop_batch, is_training=True)["x_norm_patchtokens"]
            maps = encoded.transpose(1, 2).reshape(-1, self.embed_dim, 37, 37).float()
            for offset, (y0, x0) in enumerate(batch_origins):
                x_mask = (global_x >= x0) & (global_x < x0 + tile)
                y_mask = (global_y >= y0) & (global_y < y0 + tile)
                xs = torch.where(x_mask)[0]
                ys = torch.where(y_mask)[0]
                px = global_x[xs] - x0
                py = global_y[ys] - y0
                gx = 2.0 * px / tile - 1.0
                gy = 2.0 * py / tile - 1.0
                grid_y, grid_x = torch.meshgrid(gy, gx, indexing="ij")
                sampling_grid = torch.stack((grid_x, grid_y), dim=-1)[None]
                sampled = F.grid_sample(maps[offset:offset + 1], sampling_grid,
                                        mode="bilinear", padding_mode="border",
                                        align_corners=False)
                wx = (torch.minimum(px, tile - px) / (tile * 0.5)).clamp_min(0.1)
                wy = (torch.minimum(py, tile - py) / (tile * 0.5)).clamp_min(0.1)
                blend = (wy[:, None] * wx[None, :])[None, None]
                feature_sum[:, :, ys[:, None], xs[None, :]] += sampled * blend
                weight_sum[:, :, ys[:, None], xs[None, :]] += blend

        return feature_sum / weight_sum.clamp_min(1e-6)


def satellite_position_encoding(size_hw, grid, frequencies):
    """Terra3R Fourier PE at pooled-bin pixel centers in the source DOP.

    Channels: sin(x), cos(x), sin(y), cos(y), with eight powers-of-two bands.
    """
    hw = torch.as_tensor(size_hw, device=frequencies.device, dtype=torch.float32).reshape(-1, 2)
    centers = torch.arange(grid, device=hw.device, dtype=torch.float32) + .5
    normalized = (centers[None, :, None] * hw[:, None, :] / grid - .5) / (hw[:, None, :] - 1)
    y, x = normalized.unbind(-1)
    yy = y[:, :, None].expand(-1, -1, grid)
    xx = x[:, None, :].expand(-1, grid, -1)
    xy = torch.stack((xx, yy), -1).reshape(-1, grid * grid, 2)
    angles = 2 * math.pi * xy[..., None] * frequencies.float()
    x_angles, y_angles = angles.unbind(-2)
    return torch.cat((x_angles.sin(), x_angles.cos(), y_angles.sin(), y_angles.cos()), -1)


class SatelliteTokenEmbedding(nn.Module):
    """Trainable Terra3R-style PE and projection, separate from the frozen backbone."""
    def __init__(self, in_dim=1024, dim=1024, grid=16):
        super().__init__()
        self.in_dim, self.grid = in_dim, grid
        self.position_projection = nn.Linear(32, in_dim)
        nn.init.normal_(self.position_projection.weight, std=.001)
        nn.init.zeros_(self.position_projection.bias)
        self.projection = nn.Linear(in_dim, dim)
        self.view_token = nn.Parameter(torch.zeros(dim))
        self.register_buffer('frequencies', 2. ** torch.arange(8), persistent=False)

    def forward(self, features, dop_size_hw, shuffle_spatial_tokens=False):
        pooled = F.adaptive_avg_pool2d(features, self.grid).flatten(2).transpose(1, 2)
        # Ablation: retain each pooled local descriptor while breaking its
        # geographic correspondence before positional encoding is added.
        if shuffle_spatial_tokens:
            order = torch.randperm(pooled.shape[1], device=pooled.device)
            pooled = pooled[:, order]
        fourier = satellite_position_encoding(dop_size_hw, self.grid, self.frequencies)
        position = self.position_projection(fourier.to(self.position_projection.weight.dtype))
        spatial = self.projection(pooled + position.to(pooled.dtype))
        return torch.cat((self.view_token.view(1, 1, -1).expand(features.shape[0], -1, -1), spatial), 1)
