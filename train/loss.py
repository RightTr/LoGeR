"""Canonical geometry and geographic supervision, plus native LoGeR monitoring."""

import math
import torch
import torch.nn.functional as F
from loger.datasets.georeferencing import transform_xy
from loger.models.layers.sah import canonicalize_geometry, project_to_dop, project_to_dop_3d


def depth_to_pointmap(depth, intrinsics):
    batch, frames, height, width = depth.shape
    y, x = torch.meshgrid(
        torch.arange(height, device=depth.device, dtype=depth.dtype),
        torch.arange(width, device=depth.device, dtype=depth.dtype),
        indexing="ij",
    )
    pixels = torch.stack((x, y, torch.ones_like(x)), dim=-1)
    rays = torch.linalg.solve(intrinsics, pixels.reshape(-1, 3).T.expand(batch, frames, 3, -1))
    points = rays.transpose(-1, -2).reshape(batch, frames, height, width, 3) * depth[..., None]
    valid = torch.isfinite(depth) & (depth > 0) & torch.isfinite(points).all(-1)
    return points, valid


def rotation_geodesic(predicted, target):
    relative = predicted.transpose(-1, -2) @ target
    skew = torch.stack(
        (relative[..., 2, 1] - relative[..., 1, 2],
         relative[..., 0, 2] - relative[..., 2, 0],
         relative[..., 1, 0] - relative[..., 0, 1]), dim=-1)
    sine = torch.linalg.vector_norm(skew, dim=-1) * 0.5
    cosine = (relative.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) * 0.5
    return torch.atan2(sine, cosine)


def estimate_scale(predicted, target, valid):
    """Detached positive weighted-L1 scale, one value per input sequence."""
    depth = target[..., 2]
    count = valid.sum((1, 2, 3)).clamp_min(1)
    mean_depth = (depth * valid).sum((1, 2, 3)) / count
    point_weight = valid / torch.maximum(depth, 0.1 * mean_depth[:, None, None, None]).clamp_min(1e-6)
    x, y = predicted.flatten(1), target.flatten(1)
    weights = point_weight[..., None].expand_as(predicted).flatten(1)
    usable = (weights > 0) & (x.abs() > 1e-8) & torch.isfinite(x) & torch.isfinite(y)
    ratios = (y / torch.where(x.abs() > 1e-8, x, torch.ones_like(x))).clamp_min(0)
    ratios = ratios.masked_fill(~usable, float("inf"))
    order = ratios.argsort(dim=1)
    ratios = ratios.gather(1, order)
    masses = torch.where(usable, weights * x.abs(), 0).gather(1, order)
    index = (masses.cumsum(1) >= masses.sum(1, keepdim=True) * 0.5).to(torch.int64).argmax(1, keepdim=True)
    scale = ratios.gather(1, index).squeeze(1)
    scale = torch.where(torch.isfinite(scale), scale.clamp_min(1e-6), torch.ones_like(scale))
    return scale.detach()


def _depth_weights(target, valid):
    depth = target[..., 2]
    mean_depth = (depth * valid).sum((1, 2, 3)) / valid.sum((1, 2, 3)).clamp_min(1)
    return valid / torch.maximum(depth, 0.1 * mean_depth[:, None, None, None]).clamp_min(1e-6)


def local_pointmap_loss(predicted, target, valid, scale):
    error = (predicted * scale[:, None, None, None, None] - target).abs().mean(-1)
    weights = _depth_weights(target, valid)
    per_sample = (error * weights).flatten(1).sum(1) / valid.flatten(1).sum(1).clamp_min(1)
    return per_sample.mean()


def relative_pose_loss(predicted, target, scale, valid_frames, lambda_rotation, lambda_translation):
    frames = valid_frames.shape[1]
    indices = torch.triu_indices(frames, frames, offset=1, device=predicted.device)
    first, second = indices
    pair_valid = valid_frames[:, first] & valid_frames[:, second]
    pred_rel = torch.linalg.inv(predicted[:, first]) @ predicted[:, second]
    target_rel = torch.linalg.inv(target[:, first]) @ target[:, second]
    rotation = rotation_geodesic(pred_rel[..., :3, :3], target_rel[..., :3, :3])
    translation = F.huber_loss(
        pred_rel[..., :3, 3] * scale[:, None, None], target_rel[..., :3, 3],
        reduction="none", delta=0.1).mean(-1)
    denominator = pair_valid.sum(1).clamp_min(1)
    rotation = (rotation * pair_valid).sum(1) / denominator
    translation = (translation * pair_valid).sum(1) / denominator
    sample_valid = pair_valid.any(1)
    if sample_valid.any():
        rotation = rotation[sample_valid].mean()
        translation = translation[sample_valid].mean()
    else:
        rotation = predicted.sum() * 0
        translation = predicted.sum() * 0
    return lambda_rotation * rotation + lambda_translation * translation, rotation, translation


def global_pointmap_loss(predicted, predicted_poses, target, target_poses, valid, scale):
    pred_rel = torch.linalg.inv(predicted_poses[:, :1]) @ predicted_poses
    gt_rel = torch.linalg.inv(target_poses[:, :1]) @ target_poses
    pred_rel = pred_rel.clone()
    pred_rel[..., :3, 3] *= scale[:, None, None]
    pred_world = torch.einsum("bnij,bnhwj->bnhwi", pred_rel[..., :3, :3], predicted)
    pred_world = pred_world * scale[:, None, None, None, None] + pred_rel[:, :, None, None, :3, 3]
    gt_world = torch.einsum("bnij,bnhwj->bnhwi", gt_rel[..., :3, :3], target)
    gt_world = gt_world + gt_rel[:, :, None, None, :3, 3]
    error = (pred_world - gt_world).abs().mean(-1)
    weights = _depth_weights(target, valid)
    per_sample = (error * weights).flatten(1).sum(1) / valid.flatten(1).sum(1).clamp_min(1)
    return per_sample.mean()


class LoGeRLoss(torch.nn.Module):
    def __init__(self, lambda_global=1.0, lambda_rotation=0.1, lambda_translation=10.0):
        super().__init__()
        self.lambda_global = lambda_global
        self.lambda_rotation = lambda_rotation
        self.lambda_translation = lambda_translation

    def forward(self, predictions, targets):
        predicted = predictions["local_points"]
        target, valid = depth_to_pointmap(targets["depth"], targets["intrinsics"])

        poses, gt_poses = predictions["camera_poses"], targets["poses"]
        valid_frames = torch.isfinite(poses).all((-1, -2)) & torch.isfinite(gt_poses).all((-1, -2))
        valid &= valid_frames[..., None, None] & torch.isfinite(predicted).all(-1)
        sample_valid = valid.flatten(1).any(1)
        predicted, target, valid = predicted[sample_valid], target[sample_valid], valid[sample_valid]
        poses, gt_poses = poses[sample_valid], gt_poses[sample_valid]
        valid_frames = valid_frames[sample_valid]
        identity = torch.eye(4, device=poses.device, dtype=poses.dtype)
        poses = torch.where(valid_frames[..., None, None], poses, identity)
        gt_poses = torch.where(valid_frames[..., None, None], gt_poses, identity)
        target = torch.where(valid[..., None], target, 0)
        predicted = torch.where(valid[..., None], predicted, 0)
        scale = estimate_scale(predicted, target, valid)
        local = local_pointmap_loss(predicted, target, valid, scale)
        pose, rotation, translation = relative_pose_loss(
            poses, gt_poses, scale, valid_frames, self.lambda_rotation, self.lambda_translation)
        global_loss = global_pointmap_loss(predicted, poses, target, gt_poses, valid, scale)
        total = local + pose + self.lambda_global * global_loss
        return {"total": total, "local": local, "pose": pose, "rotation": rotation,
                "translation": translation, "global": global_loss, "sequence_scale": scale}


class SatelliteGeographicLoss(torch.nn.Module):
    def __init__(self, lambda_camera=1., lambda_point=1., lambda_point_3d=1., supervision='all', refine_decay=.6):
        super().__init__()
        self.lambda_camera = lambda_camera
        self.lambda_point = lambda_point
        self.lambda_point_3d = lambda_point_3d
        if supervision not in ('all', 'final'):
            raise ValueError("sah_supervision must be 'all' or 'final'")
        self.supervision, self.refine_decay = supervision, float(refine_decay)

    def forward(self, prediction, target):
        """Evaluate one batch with a cache scoped to this top-level call.

        Prefix/refinement evaluation recursively reprojects the same targets many
        times.  The cache is intentionally attached only while this call is on
        the stack: it is shared by recursive calls, then removed before the
        dataloader can hand us the next (different) sample.
        """
        cache_key = '_alignment_target_cache'
        owns_cache = cache_key not in target
        if owns_cache:
            target[cache_key] = None
        try:
            return self._forward(prediction, target)
        finally:
            if owns_cache:
                target.pop(cache_key, None)

    def _forward(self, prediction, target):
        windows = prediction['satellite_windows']
        # True prefix supervision: phi_t must align all de-duplicated geometry
        # accumulated through chunk t, rather than only its current chunk.
        if self.supervision == 'all' and windows and 'phi_steps' in windows[0]:
            final_loss = SatelliteGeographicLoss(self.lambda_camera, self.lambda_point,
                                                  self.lambda_point_3d, 'final', self.refine_decay)
            prefix_results = []
            for end in range(len(windows)):
                refinement_results = []
                for step, phi in enumerate(windows[end]['phi_steps']):
                    prefix = []
                    for window in windows[:end + 1]:
                        copied = dict(window)
                        copied.pop('phi_steps', None)
                        # One current-prefix alignment is applied to all past geometry.
                        copied['phi'] = phi
                        prefix.append(copied)
                    # Stay inside the outer cache scope; do not create a cache
                    # per prefix/refinement invocation.
                    refinement_results.append(final_loss._forward({'satellite_windows': prefix}, target))
                weights = [self.refine_decay ** (len(refinement_results) - 1 - r)
                           for r in range(len(refinement_results))]
                denominator = sum(weights)
                prefix_results.append({key: sum(weight * value[key] for weight, value in zip(weights, refinement_results)) / denominator
                                       for key in refinement_results[0]})
                # RMSE/count are diagnostics for the final refinement of this prefix.
                for key in ('camera_xy_rmse_m', 'point_xy_rmse_m', 'point_3d_rmse_m', 'camera_count', 'point_count'):
                    prefix_results[-1][key] = refinement_results[-1][key]
            result = {key: sum(item[key] for item in prefix_results) / len(prefix_results)
                      for key in prefix_results[0]}
            result['prefix_count'] = result['total'].new_tensor(len(prefix_results))
            return result
        # Supervise all four X-VGGT refinement projections separately.  This is
        # deliberately independent from the number of recurrent chunks.
        if windows and 'phi_steps' in windows[0]:
            steps = len(windows[0]['phi_steps'])
            weights = [self.refine_decay ** (steps - 1 - k) for k in range(steps)]
            denominator = sum(weights)
            step_results = []
            for k in range(steps):
                step_windows = []
                for window in windows:
                    copied = dict(window)
                    copied.pop('phi_steps', None)
                    copied['phi'] = window['phi_steps'][k]
                    step_windows.append(copied)
                step_results.append(self._forward({'satellite_windows': step_windows}, target))
            result = {key: sum(weight * values[key] for weight, values in zip(weights, step_results)) / denominator
                      for key in step_results[0]}
            # Report physical metrics for the final refinement only.
            for key in ('camera_xy_rmse_m', 'point_xy_rmse_m', 'point_3d_rmse_m', 'camera_count', 'point_count'):
                result[key] = step_results[-1][key]
            return result
        losses, camera_errors, point_errors, point_3d_errors = [], [], [], []
        camera_counts, point_counts = [], []
        device = prediction['satellite_windows'][0]['phi'].device
        required = ('absolute_poses', 'depth', 'K', 'world_to_dop')
        t = {key: target[key].to(device).float() for key in required}
        matrix = t['world_to_dop']
        inverse = torch.linalg.inv(matrix)
        # Terra3R uses a fixed pixel unit, independent of source image dimensions.
        norm = 512.
        # Square-area-equivalent GSD: equals the ordinary GSD for square DOP pixels.
        height_gsd = torch.linalg.det(inverse[:, :2, :2]).abs().sqrt()
        valid_mask = target['valid_mask'].to(device) if 'valid_mask' in target else None
        crop_mask = target.get('mask_outside_dop')
        crop_hw = target['dop_size_hw'].to(device) if crop_mask is not None and bool(crop_mask.any()) else None
        # All target geometry is independent of prefix/refinement prediction.
        # Cache it on the batch so recursive Prefix calls compute it once.
        cache = target.get('_alignment_target_cache')
        if cache is None:
            local_all, valid_all = depth_to_pointmap(t['depth'], t['K'])
            if valid_mask is not None:
                valid_all = valid_all & valid_mask
            poses_all = t['absolute_poses']
            world_all = torch.einsum('bnij,bnhwj->bnhwi', poses_all[..., :3, :3], local_all) + poses_all[:, :, None, None, :3, 3]
            point_gt_all = transform_xy(world_all[..., :2], matrix)
            if crop_hw is not None:
                wh = crop_hw.flip(-1)[:, None, None, None]
                valid_all &= ((point_gt_all >= 0) & (point_gt_all < wh)).all(-1) | ~crop_mask.to(device).reshape(-1, 1, 1, 1)
            height_all = world_all[..., 2] - poses_all[:, :1, None, None, 2, 3]
            cache = dict(world=world_all, valid=valid_all, point_gt=point_gt_all,
                         height=height_all, camera_gt=transform_xy(poses_all[..., :2, 3], matrix))
            target['_alignment_target_cache'] = cache
        # ``final`` reprojects every historical chunk with the latest global
        # alignment; ``all`` supervises each chunk's online prefix alignment.
        selected = windows
        weights = [1.] * len(selected)
        for index, (window, weight) in enumerate(zip(selected, weights)):
            start = window['start']
            end = selected[index + 1]['start'] if index + 1 < len(selected) else window['end']
            count = end - start
            poses = t['absolute_poses'][:, start:end]
            camera_gt = cache['camera_gt'][:, start:end]
            phi = windows[-1]['phi'] if self.supervision == 'final' else window['phi']
            camera = project_to_dop(window['canonical_cameras'][:, :count], phi).float()
            camera_valid = torch.ones(camera.shape[:-1], device=device, dtype=torch.bool)
            if crop_hw is not None:
                wh = crop_hw.flip(-1)[:, None]
                inside = ((camera_gt >= 0) & (camera_gt < wh)).all(-1)
                camera_valid &= inside | ~crop_mask.to(device).reshape(-1, 1)
            camera_loss = F.smooth_l1_loss(camera[camera_valid] / norm, camera_gt[camera_valid] / norm, beta=.01, reduction='sum')
            valid = cache['valid'][:, start:end]
            world = cache['world'][:, start:end]
            point_gt = cache['point_gt'][:, start:end]
            height_gt_m = cache['height'][:, start:end]
            height_gt_px = height_gt_m / height_gsd[:, None, None, None]
            point_gt_xyz = torch.cat((point_gt, height_gt_px[..., None]), -1)
            point_xyz = project_to_dop_3d(window['canonical_points'][:, :count], phi).float()
            point = point_xyz[..., :2]
            valid = valid & torch.isfinite(point_gt_xyz).all(-1) & torch.isfinite(point_xyz).all(-1)
            point_loss = F.smooth_l1_loss(point[valid] / norm, point_gt[valid] / norm, beta=.01, reduction='sum')
            point_3d_loss = F.smooth_l1_loss(point_xyz[valid] / norm, point_gt_xyz[valid] / norm, beta=.01, reduction='sum')
            losses.append(weight * torch.stack((camera_loss, point_loss, point_3d_loss)))
            camera_counts.append(camera_valid.sum() * weight)
            point_counts.append(valid.sum() * weight)
            # Metric errors use georeferencing directly; there is no fitted SE3/Sim3.
            camera_errors.append((transform_xy(camera, inverse) - poses[..., :2, 3]).norm(dim=-1)[camera_valid])
            point_delta = transform_xy(point, inverse) - world[..., :2]
            height_delta = point_xyz[..., 2] * height_gsd[:, None, None, None] - height_gt_m
            point_errors.append(point_delta.norm(dim=-1)[valid])
            xyz_delta = torch.cat((point_delta, height_delta[..., None]), -1)
            point_3d_errors.append(xyz_delta.norm(dim=-1)[valid])
        losses = torch.stack(losses)
        camera_counts, point_counts = torch.stack(camera_counts), torch.stack(point_counts)
        camera_loss = losses[:, 0].sum() / (camera_counts.sum() * 2)
        point_loss = losses[:, 1].sum() / (point_counts.sum() * 2)
        point_3d_loss = losses[:, 2].sum() / (point_counts.sum() * 3)
        camera_errors = torch.cat(camera_errors)
        point_errors = torch.cat(point_errors)
        point_3d_errors = torch.cat(point_3d_errors)
        total = (self.lambda_camera * camera_loss + self.lambda_point * point_loss
                 + self.lambda_point_3d * point_3d_loss)
        return dict(total=total, camera_xy=camera_loss, point_xy=point_loss, point_3d=point_3d_loss,
                    camera_xy_rmse_m=camera_errors.square().mean().sqrt().detach(),
                    point_xy_rmse_m=point_errors.square().mean().sqrt().detach(),
                    point_3d_rmse_m=point_3d_errors.square().mean().sqrt().detach(),
                    camera_count=camera_errors.new_tensor(camera_errors.numel()),
                    point_count=point_errors.new_tensor(point_errors.numel()))


def log_norm(points):
    length = points.norm(dim=-1, keepdim=True)
    return F.normalize(points, dim=-1) * torch.log1p(length)


def canonical_point_error(predicted, target, valid):
    """Terra3R log-norm distance, trimming the largest 5% per view."""
    errors = (log_norm(predicted) - log_norm(target)).norm(dim=-1)
    selected = [view[mask] for sample, masks in zip(errors, valid) for view, mask in zip(sample, masks)]
    kept = [view.topk(math.ceil(.95 * view.numel()), largest=False).values for view in selected]
    return torch.cat(kept).mean()


class CanonicalGeometryLoss(torch.nn.Module):
    def forward(self, prediction, target):
        device = prediction['satellite_windows'][0]['phi'].device
        targets = {key: target[key].to(device).float() for key in ('depth', 'K', 'poses')}
        first_pose = targets['poses'][:, :1]
        first_local, first_valid = depth_to_pointmap(targets['depth'][:, :1], targets['K'][:, :1])
        first_valid &= target['valid_mask'][:, :1].to(device)
        first_world = torch.einsum('bnij,bnhwj->bnhwi', first_pose[..., :3, :3], first_local) + first_pose[:, :, None, None, :3, 3]
        gt_reference = canonicalize_geometry(first_world, first_pose, valid_mask=first_valid)
        terms = []
        for window in prediction['satellite_windows']:
            start, end = window['start'], window['end']
            depth = targets['depth'][:, start:end]
            gt_pose = targets['poses'][:, start:end]
            local, valid = depth_to_pointmap(depth, targets['K'][:, start:end])
            valid &= target['valid_mask'][:, start:end].to(device)
            gt_world = torch.einsum('bnij,bnhwj->bnhwi', gt_pose[..., :3, :3], local) + gt_pose[:, :, None, None, :3, 3]
            gt = canonicalize_geometry(gt_world, gt_pose, reference=gt_reference)
            pred_pose = window['camera_poses'].float()
            pred_rotation, gt_rotation = window['canonical_rotation'], gt_reference['rotation']
            pred_points = torch.einsum('bnhwi,bij->bnhwj', window['canonical_points'], pred_rotation)
            gt_points = torch.einsum('bnhwi,bij->bnhwj', gt['points'], gt_rotation)
            point = canonical_point_error(pred_points, gt_points, valid)
            pred_cameras = window['canonical_cameras'] @ pred_rotation
            gt_cameras = gt['cameras'] @ gt_rotation
            camera = (log_norm(pred_cameras) - log_norm(gt_cameras)).norm(dim=-1).mean()
            pred_depth = window['local_points'][..., 2].float()
            # Index before log: zero/invalid GT depth pixels are excluded by the target mask.
            depth_loss = ((pred_depth / window['canonical_scale'][:, None, None, None])[valid].log() -
                          (depth / gt['scale'][:, None, None, None])[valid].log()).abs().mean()
            indices = torch.triu_indices(end - start, end - start, offset=1, device=device)
            first, second = indices
            pred_relative = pred_pose[:, first, :3, :3].transpose(-1, -2) @ pred_pose[:, second, :3, :3]
            gt_relative = gt_pose[:, first, :3, :3].transpose(-1, -2) @ gt_pose[:, second, :3, :3]
            rotation = rotation_geodesic(pred_relative, gt_relative).mean()
            terms.append(torch.stack((point, camera, depth_loss, rotation)))
        point, camera, depth_loss, rotation = torch.stack(terms).mean(0)
        total = point + camera + depth_loss + rotation
        return dict(geometry_total=total, canonical_point=point, canonical_camera=camera,
                    canonical_depth=depth_loss, relative_rotation=rotation)


class JointLoss(torch.nn.Module):
    def __init__(self, lambda_camera=1., lambda_point=1., lambda_point_3d=1., lambda_geometry=0., lambda_alignment=1.,
                 sah_supervision='all', sah_refine_decay=.6, monitor_geometry=True,
                 prefix_supervision=True, final_supervision=True):
        super().__init__()
        self.alignment = SatelliteGeographicLoss(lambda_camera, lambda_point, lambda_point_3d,
                                                 sah_supervision, sah_refine_decay)
        self.final_alignment = SatelliteGeographicLoss(lambda_camera, lambda_point, lambda_point_3d,
                                                       'final', sah_refine_decay)
        self.geometry = CanonicalGeometryLoss()
        self.lambda_geometry, self.lambda_alignment = lambda_geometry, lambda_alignment
        self.monitor_geometry = monitor_geometry
        self.prefix_supervision, self.final_supervision = prefix_supervision, final_supervision

    def forward(self, prediction, target):
        prefix = self.alignment(prediction, target) if self.prefix_supervision else None
        final = self.final_alignment(prediction, target) if self.final_supervision else None
        if prefix is None and final is None:
            raise ValueError('at least one of prefix_supervision/final_supervision must be enabled')
        alignment = final or prefix
        if prefix is not None and final is not None:
            alignment = {key: (prefix[key] + final[key]) / 2 for key in prefix}
        if self.monitor_geometry and self.lambda_geometry > 0:
            geometry = self.geometry(prediction, target)
        elif self.monitor_geometry:
            # LoGeR is frozen and satellite never writes to it: geometry is a
            # diagnostic only and must not create a second training objective.
            with torch.no_grad():
                geometry = self.geometry(prediction, target)
        else:
            geometry = {'geometry_total': alignment['total'].detach() * 0}
        total = self.lambda_alignment * alignment['total'] + self.lambda_geometry * geometry['geometry_total']
        result = {**alignment, **geometry, 'alignment_total': alignment['total'], 'total': total}
        if prefix is not None:
            result['prefix_alignment_total'] = prefix['total']
        if final is not None:
            result['final_alignment_total'] = final['total']
        return result
