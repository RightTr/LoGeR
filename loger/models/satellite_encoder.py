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
    # Preserve the native DINOv2-L/14 lattice: one spatial token per 14x14 px
    # patch.  Larger satellite inputs therefore produce more spatial tokens.
    token_stride = 14
    embed_dim = 1024
    tile_size = 518
    tile_stride = 28 * patch_size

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
        """Return [1,1024,ceil(H/14),ceil(W/14)] features in DOP coordinates."""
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
        patch = self.patch_size
        source_h, source_w = height, width = image.shape[-2:]
        # Only complete the last partial patch. Tile origins stay on the same lattice.
        if height % patch or width % patch:
            image = F.pad(image, (0, -width % patch, 0, -height % patch), mode="replicate")
        height, width = image.shape[-2:]
        th, tw = min(height, self.tile_size), min(width, self.tile_size)
        origins = [(y, x) for y in self._starts(height, th, self.tile_stride)
                   for x in self._starts(width, tw, self.tile_stride)]
        rows, cols = th // patch, tw // patch
        stride = self.token_stride
        shape = (math.ceil(source_h / stride), math.ceil(source_w / stride))
        feature_sum = torch.zeros(1, self.embed_dim, *shape, device=device, dtype=torch.float32)
        weight_sum = torch.zeros(1, 1, *shape, device=device, dtype=torch.float32)

        # Sample each tile directly at the global output centers, including partial cells.
        def axis(origin, extent, length):
            first = math.ceil(origin / stride)
            last = math.ceil(length / stride) if origin + extent >= length else (origin + extent) // stride
            starts = torch.arange(first, last, device=device, dtype=torch.float32) * stride
            centers = (starts + (starts + stride).clamp_max(length)) * .5
            return slice(first, last), (centers - origin) * (2 / extent) - 1

        for start in range(0, len(origins), self.tile_batch_size):
            batch_origins = origins[start:start + self.tile_batch_size]
            crops = torch.stack([image[:, y:y + th, x:x + tw] for y, x in batch_origins])
            crops = (crops.to(device, non_blocking=True) - self.image_mean) / self.image_std
            encoded = self.backbone(crops, is_training=True)["x_norm_patchtokens"]
            maps = encoded.transpose(1, 2).reshape(-1, self.embed_dim, rows, cols).float()
            for features, (y, x) in zip(maps, batch_origins):
                ys, gy = axis(y, th, source_h)
                xs, gx = axis(x, tw, source_w)
                yy, xx = torch.meshgrid(gy, gx, indexing='ij')
                grid = torch.stack((xx, yy), -1)[None]
                sampled = F.grid_sample(features[None], grid, align_corners=False, padding_mode='border')
                blend = (1 - xx.abs()).clamp_min(.1) * (1 - yy.abs()).clamp_min(.1)
                feature_sum[:, :, ys, xs] += sampled * blend
                weight_sum[:, :, ys, xs] += blend
        return feature_sum / weight_sum


def satellite_position_encoding(size_hw, grid_hw, frequencies):
    """Fourier PE at each native 14px patch center, in row-major order."""
    hw = torch.as_tensor(size_hw, device=frequencies.device, dtype=torch.float32).reshape(-1, 2)
    rows, cols = grid_hw

    def centers(count, length):
        start = torch.arange(count, device=hw.device, dtype=torch.float32) * SatelliteEncoder.token_stride
        end = torch.minimum(start + SatelliteEncoder.token_stride, length)
        return (start + end - 1) * .5 / (length - 1).clamp_min(1)

    y = centers(rows, hw[:, :1])
    x = centers(cols, hw[:, 1:])
    yy, xx = torch.broadcast_tensors(y[:, :, None], x[:, None, :])
    xy = torch.stack((xx, yy), -1).flatten(1, 2)
    angles = 2 * math.pi * xy[..., None] * frequencies.float()
    x_angles, y_angles = angles.unbind(-2)
    return torch.cat((x_angles.sin(), x_angles.cos(), y_angles.sin(), y_angles.cos()), -1)


def satellite_rope_positions(features):
    """RoPE coordinates for one View token and a native DINO /14 patch grid."""
    batch, _, rows, cols = features.shape
    y = torch.arange(1, rows + 1, device=features.device)
    x = torch.arange(1, cols + 1, device=features.device)
    spatial = torch.cartesian_prod(y, x).view(1, rows * cols, 2).expand(batch, -1, -1)
    view = torch.zeros(batch, 1, 2, dtype=spatial.dtype, device=features.device)
    return torch.cat((view, spatial), dim=1)


class SatelliteTokenEmbedding(nn.Module):
    """One View token plus one spatial token for every native DINO /14 patch."""
    dim = 1024

    def __init__(self):
        super().__init__()
        self.position_projection = nn.Linear(32, self.dim)
        nn.init.normal_(self.position_projection.weight, std=.001)
        nn.init.zeros_(self.position_projection.bias)
        # DINOv2-L patch channels enter the satellite stream unchanged.
        self.projection = nn.Identity()
        self.view_token = nn.Parameter(torch.zeros(self.dim))
        self.register_buffer('frequencies', 2. ** torch.arange(8), persistent=False)

    def forward(self, features, dop_size_hw, shuffle_spatial_tokens=False):
        tokens = features.flatten(2).transpose(1, 2)
        if shuffle_spatial_tokens:
            tokens = tokens[:, torch.randperm(tokens.shape[1], device=tokens.device)]
        fourier = satellite_position_encoding(dop_size_hw, features.shape[-2:], self.frequencies)
        position = self.position_projection(fourier.to(self.position_projection.weight.dtype))
        spatial = self.projection(tokens + position.to(tokens.dtype))
        tokens = torch.cat((self.view_token.view(1, 1, -1).expand(features.shape[0], -1, -1), spatial), 1)
        return tokens, satellite_rope_positions(features)
