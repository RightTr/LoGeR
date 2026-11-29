"""Frozen satellite encoders; DINOv2-L/14 is the default."""

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn

from .dinov2.hub.backbones import dinov2_vitl14_reg


class SatelliteEncoder(nn.Module):
    patch_size = 14

    def __init__(self, pretrained=True):
        super().__init__()
        self.backbone = dinov2_vitl14_reg(pretrained=pretrained)
        self.register_buffer("mean", torch.tensor([.485, .456, .406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([.229, .224, .225]).view(1, 3, 1, 1))
        self.requires_grad_(False)
        self.eval()

    def train(self, mode=True):
        super().train(False)
        return self

    @torch.no_grad()
    def encode_path(self, path: str | Path, device, crop_box=None):
        """Return patch tokens and positions in the original DOP coordinate system.

        crop_box is (left, top, right, bottom) in original image pixels.
        Positions are normalized by the full DOP width and height, never by
        the crop size, so overlapping crops share the same Fourier phase.
        """
        with Image.open(path) as source:
            full_width, full_height = source.size
            if crop_box is None:
                left, top = 0, 0
                selected = source
            else:
                left, top, right, bottom = map(int, crop_box)
                if not (0 <= left < right <= full_width and
                        0 <= top < bottom <= full_height):
                    raise ValueError("crop_box must lie inside the original DOP")
                selected = source.crop((left, top, right, bottom))
            rgb = np.asarray(selected.convert("RGB"), dtype=np.uint8).copy()
        image = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).float().div_(255)
        height = image.shape[-2] // self.patch_size * self.patch_size
        width = image.shape[-1] // self.patch_size * self.patch_size
        if not height or not width:
            raise ValueError("Satellite image must be at least 14 x 14 pixels")
        image = image[:, :, :height, :width].to(device)
        features = self.backbone((image - self.mean) / self.std, is_training=True)
        patch_y = top + (torch.arange(height // self.patch_size, device=device) + .5) * self.patch_size
        patch_x = left + (torch.arange(width // self.patch_size, device=device) + .5) * self.patch_size
        yy, xx = torch.meshgrid(patch_y / full_height, patch_x / full_width, indexing="ij")
        coords = torch.stack((xx, yy), dim=-1).reshape(1, -1, 2)
        return {"features": features["x_norm_patchtokens"], "coords": coords}
