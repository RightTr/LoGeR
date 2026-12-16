"""Chronological recurrent samples and Terra3R-style georeferenced map crops."""
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from .movingdrone import MovingDroneDataset
from .georeferencing import transform_xy


def prepare_satellite(sample, dop, options, generator):
    """Select one map for the whole rollout, updating its pixel-center affine.

    `footprint` is a GT-guided ROI protocol, as in local Terra3R. `full` uses no
    GT for map selection and is the full-tile localization evaluation protocol.
    """
    matrix = dop['world_to_dop'].clone()
    height, width = dop['dop_size_hw'].tolist()
    mode = options.get('mode', 'full')
    box = (0, 0, width, height)
    if mode == 'footprint':
        depth = sample['depth'][:, ::8, ::8]
        yy, xx = torch.meshgrid(torch.arange(0, sample['depth'].shape[-2], 8),
                                torch.arange(0, sample['depth'].shape[-1], 8), indexing='ij')
        pixels = torch.stack((xx, yy, torch.ones_like(xx)), -1).float()
        rays = torch.einsum('nij,hwj->nhwi', torch.linalg.inv(sample['K']), pixels)
        local = rays * depth[..., None]
        poses = sample['absolute_poses']
        world = torch.einsum('nij,nhwj->nhwi', poses[:, :3, :3], local) + poses[:, None, None, :3, 3]
        valid = torch.isfinite(world).all(-1) & torch.isfinite(depth) & (depth > 0)
        xy = world[..., :2][valid]
        coords = transform_xy(xy[None], matrix[None])[0] if len(xy) else torch.empty(0, 2)
        cameras = transform_xy(poses[None, :, :2, 3], matrix[None])[0]
        if len(coords):
            low, high = torch.quantile(coords, .02, dim=0), torch.quantile(coords, .98, dim=0)
            low, high = torch.minimum(low, cameras.amin(0)), torch.maximum(high, cameras.amax(0))
        else:
            low, high = cameras.amin(0), cameras.amax(0)
        center = (low + high) / 2
        # DINO patch embedding requires /14-aligned crops. Clamp the requested
        # upper bound downward so the final crop never exceeds it.
        max_side = max(14, int(options.get('max_side', 1022)) // 14 * 14)
        min_side = max(14, int(options.get('min_side', 252)) // 14 * 14)
        min_side = min(min_side, max_side)
        jitter = int(options.get('jitter_patches', 0))
        sizes = ((high - low) * 1.2).ceil().long()
        sizes = ((sizes + 13) // 14 * 14).clamp(min=min_side, max=max_side)
        if jitter:
            sizes += torch.randint(jitter + 1, (2,), generator=generator) * 14
        sizes = torch.minimum(sizes.clamp(max=max_side), torch.tensor([width, height]))
        origin = ((center - sizes / 2) / 14).round().long() * 14
        if jitter:
            origin += torch.randint(-jitter, jitter + 1, (2,), generator=generator) * 14
        # Keep the robust footprint inside when it fits; otherwise retain the center crop.
        for axis, full in enumerate((width, height)):
            minimum = max(0, int(torch.ceil(high[axis] - sizes[axis] + 1)))
            maximum = min(full - int(sizes[axis]), int(torch.floor(low[axis])))
            if minimum <= maximum:
                origin[axis] = origin[axis].clamp(minimum, maximum)
            origin[axis] = origin[axis].clamp(0, full - sizes[axis])
        # Terra3R prioritizes camera coverage after the depth-footprint jitter.
        camera_low, camera_high = cameras.amin(0), cameras.amax(0)
        for axis, full in enumerate((width, height)):
            minimum = max(0, int(torch.ceil(camera_high[axis] - sizes[axis] + 1)))
            maximum = min(full - int(sizes[axis]), int(torch.floor(camera_low[axis])))
            if minimum <= maximum:
                origin[axis] = origin[axis].clamp(minimum, maximum)
            else:
                middle = (camera_low[axis] + camera_high[axis]) / 2
                origin[axis] = ((middle - sizes[axis] / 2) / 14).round().long() * 14
                origin[axis] = origin[axis].clamp(0, full - sizes[axis])
        left, top = origin.tolist()
        box = (left, top, left + int(sizes[0]), top + int(sizes[1]))
    with Image.open(dop['dop_path']) as source:
        image = torch.from_numpy(np.array(source.crop(box).convert('RGB'), copy=True)).permute(2, 0, 1).float() / 255
    source_h, source_w = image.shape[-2:]
    low, high = options.get('resize_range', [1., 1.])
    factor = low + (high - low) * torch.rand((), generator=generator).item()
    # Preserve aspect ratio and update the affine for the actual integer output size.
    out_h, out_w = max(14, int(source_h * factor) // 14 * 14), max(14, int(source_w * factor) // 14 * 14)
    if factor == 1:
        out_h, out_w = source_h, source_w
    image = F.interpolate(image[None], size=(out_h, out_w), mode='bilinear', align_corners=False)[0]
    sx, sy = out_w / source_w, out_h / source_h
    crop_to_output = matrix.new_tensor([[sx, 0, (.5 - box[0]) * sx - .5],
                                        [0, sy, (.5 - box[1]) * sy - .5], [0, 0, 1]])
    sample['satellite_rgb'] = image
    sample['world_to_dop'] = crop_to_output @ matrix
    sample['dop_size_hw'] = torch.tensor([out_h, out_w])
    inverse = torch.linalg.inv(sample['world_to_dop'])
    sample['dop_gsd_xy'] = inverse[:2, :2].norm(dim=0)
    sample['satellite_crop_box'] = torch.tensor(box)
    sample['satellite_resize_factor'] = torch.tensor(factor)
    sample['satellite_protocol'] = mode
    sample['mask_outside_dop'] = torch.tensor(mode == 'footprint')
    return sample


class RecurrentSatelliteDataset(MovingDroneDataset):
    def __init__(self, paths, config, training=False):
        self.training_samples = training
        self.seed, self.epoch = int(config['seed']), 0
        self.crop_options = dict(config.get('satellite_augmentation', {}))
        if not training:
            self.crop_options.update(jitter_patches=0, resize_range=[1., 1.])
            self.crop_options['mode'] = config.get('validation_satellite_mode', self.crop_options.get('mode', 'full'))
        self.sequence_length = int(config.get('sequence_length', config['window_size']))
        self.min_sequence_length = int(config.get('min_sequence_length', self.sequence_length))
        self.source_sequence_length = int(config.get('source_sequence_length', self.sequence_length))
        if not 1 <= self.min_sequence_length <= self.sequence_length <= self.source_sequence_length:
            raise ValueError('expected 1 <= min_sequence_length <= sequence_length <= source_sequence_length')
        sampling = dict(config.get('temporal_sampling', {}))
        self.temporal_stride_range = tuple(int(x) for x in sampling.get('stride_range', [1, 1]))
        if len(self.temporal_stride_range) != 2 or self.temporal_stride_range[0] < 1:
            raise ValueError('temporal_sampling.stride_range must be [positive_min, max]')
        self.validation_temporal_stride = int(sampling.get('validation_stride', 1))
        super().__init__(paths, output='training', mode='window', window_size=self.source_sequence_length,
                         stride=int(config['sample_stride'] if training else config.get('val_stride', config['sample_stride'])),
                         frame_step=int(config.get('source_frame_step', config['frame_step'])), image_size=tuple(config['image_size']),
                         dop_year=config.get('dop_year'))
        for sequence in self.paths:
            self.load_intrinsics(sequence)
            self.load_dop(sequence)

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def __getitem__(self, index):
        sequence, base_ids = self.index[index]
        generator = torch.Generator().manual_seed(self.seed + self.epoch * 1000003 + index)
        source_ids = list(base_ids)
        # Select a temporally downsampled rollout from one longer continuous
        # source window.  Chunks are formed later by Pi3 from this selected
        # sequence, so every chunk sees the same temporal sampling policy.
        if self.training_samples:
            count = int(torch.randint(self.min_sequence_length, self.sequence_length + 1, (), generator=generator))
            requested_stride = int(torch.randint(self.temporal_stride_range[0], self.temporal_stride_range[1] + 1,
                                                 (), generator=generator))
        else:
            count, requested_stride = self.sequence_length, self.validation_temporal_stride
        max_stride = max(1, (len(source_ids) - 1) // max(count - 1, 1))
        temporal_stride = min(requested_stride, max_stride)
        span = (count - 1) * temporal_stride + 1
        offset_limit = len(source_ids) - span
        offset = int(torch.randint(offset_limit + 1, (), generator=generator)) if self.training_samples and offset_limit else 0
        ids = source_ids[offset:offset + span:temporal_stride]
        fps = self.sequence_fps[sequence]
        sample = dict(sequence=str(sequence), scene=sequence.parent.name, variant=sequence.name,
                      frame_ids=torch.tensor(ids), timestamps=torch.tensor(ids, dtype=torch.float64) / fps,
                      frame_sampling=f'stride_{temporal_stride}', temporal_span=torch.tensor(ids[-1] - ids[0]),
                      source_frame_ids=torch.tensor(source_ids), temporal_stride=torch.tensor(temporal_stride))
        sample['rgb'] = self.load_images(sequence, ids)
        sample.update(self.load_requested_fields(sequence, ids))
        return prepare_satellite(sample, self.load_dop(sequence), self.crop_options, generator)
