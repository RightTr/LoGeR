"""Native LoGeR geometry and satellite geographic supervision."""

import math
import torch
import torch.nn.functional as F
from loger.datasets.georeferencing import transform_xy
from loger.models.layers.sah import DOP_PIXEL_UNIT, canonicalize_geometry, project_to_dop, project_to_dop_3d


def depth_to_pointmap(depth, intrinsics, grid=(slice(None), slice(None))):
    batch, frames, height, width = depth.shape
    y, x = torch.meshgrid(
        torch.arange(height, device=depth.device, dtype=depth.dtype)[grid[0]],
        torch.arange(width, device=depth.device, dtype=depth.dtype)[grid[1]],
        indexing="ij",
    )
    depth = depth[:, :, grid[0], grid[1]]
    height, width = depth.shape[-2:]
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


@torch.no_grad()
def estimate_scale(predicted, target, valid):
    """Detached positive weighted-L1 scale, one value per input sequence."""
    point_weight = _depth_weights(target, valid)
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
    def __init__(self, lambda_global=1.0, lambda_rotation=0.1, lambda_translation=10.0, scale_stride=1):
        super().__init__()
        self.scale_stride = scale_stride
        self.lambda_global = lambda_global
        self.lambda_rotation = lambda_rotation
        self.lambda_translation = lambda_translation

    def forward(self, predictions, targets):
        predicted = predictions["local_points"].float()
        device = predicted.device
        intrinsics = targets["K"] if "K" in targets else targets["intrinsics"]
        target, valid = depth_to_pointmap(targets["depth"].to(device).float(), intrinsics.to(device).float())
        if "valid_mask" in targets:
            valid &= targets["valid_mask"].to(device).bool()

        poses, gt_poses = predictions["camera_poses"].float(), targets["poses"].to(device).float()
        valid_frames = torch.isfinite(poses).all((-1, -2)) & torch.isfinite(gt_poses).all((-1, -2))
        valid &= valid_frames[..., None, None] & torch.isfinite(predicted).all(-1)
        sample_valid = valid.flatten(1).any(1)
        if not sample_valid.any():
            # Keep the graph connected for DDP reduction before skipping.
            zero = predicted.sum() * 0 + poses.sum() * 0
            return dict(total=zero, geometry_valid=zero.detach())
        predicted, target, valid = predicted[sample_valid], target[sample_valid], valid[sample_valid]
        poses, gt_poses = poses[sample_valid], gt_poses[sample_valid]
        valid_frames = valid_frames[sample_valid]
        identity = torch.eye(4, device=poses.device, dtype=poses.dtype)
        poses = torch.where(valid_frames[..., None, None], poses, identity)
        gt_poses = torch.where(valid_frames[..., None, None], gt_poses, identity)
        target = torch.where(valid[..., None], target, 0)
        predicted = torch.where(valid[..., None], predicted, 0)
        stride = self.scale_stride if self.training else 1
        sampled = valid[:, :, ::stride, ::stride]
        if stride > 1 and sampled.flatten(1).any(1).all():
            scale = estimate_scale(predicted[:, :, ::stride, ::stride], target[:, :, ::stride, ::stride], sampled)
        else:
            scale = estimate_scale(predicted, target, valid)
        local = local_pointmap_loss(predicted, target, valid, scale)
        pose, rotation, translation = relative_pose_loss(
            poses, gt_poses, scale, valid_frames, self.lambda_rotation, self.lambda_translation)
        global_loss = global_pointmap_loss(predicted, poses, target, gt_poses, valid, scale)
        total = local + pose + self.lambda_global * global_loss
        with torch.no_grad():
            def baseline(p):
                return (p[:, :, :3, 3] - p[:, :1, :3, 3]).norm(dim=-1).amax(1)
            baseline_ratio = baseline(poses) * scale / baseline(gt_poses).clamp_min(1e-6)
            point_ratio = (predicted.norm(dim=-1).flatten(1).sum(1) * scale /
                           target.norm(dim=-1).flatten(1).sum(1).clamp_min(1e-6))
            def motion(p):
                delta = p[:, 1:, :3, 3] - p[:, :-1, :3, 3]
                return (p[:, :-1, :3, :3].transpose(-2, -1) @ delta[..., None]).squeeze(-1)
            error = (motion(poses) * scale[:, None, None] - motion(gt_poses)).norm(dim=-1)
            pairs = valid_frames[:, 1:] & valid_frames[:, :-1]
            rpe = (error * pairs).sum() / pairs.sum().clamp_min(1)
        return {"geometry_valid": total.new_ones(()), "camera_baseline_ratio": baseline_ratio.mean(), "pointmap_scale_ratio": point_ratio.mean(),
                "rpe_translation_m": rpe, "total": total, "local": local, "pose": pose, "rotation": rotation,
                "translation": translation, "global": global_loss, "sequence_scale": scale}


class SatelliteGeographicLoss(torch.nn.Module):
    def __init__(self, lambda_camera=1., lambda_point=1., lambda_point_3d=1., refine_decay=.6, point_stride=1):
        super().__init__()
        self.lambda_camera = lambda_camera
        self.lambda_point = lambda_point
        self.lambda_point_3d = lambda_point_3d
        self.refine_decay = float(refine_decay)
        self.point_stride = point_stride

    def forward(self, prediction, target, *, prefix_metrics=None):
        """Each refinement of chunk t aligns all unique frames observed through t."""
        windows = prediction['satellite_windows']
        device = windows[0]['phi'].device
        with torch.autocast(device_type=device.type, enabled=False):
            stride = self.point_stride if self.training else 1
            h, w = target['depth'].shape[-2:]
            grid = tuple(slice(torch.randint(min(stride, size), ()).item() if stride > 1 else 0,
                               None, stride) for size in (h, w))
            cache = self._targets(target, device, grid)
            prefixes, past_cameras, past_points = [], [], []
            for index, window in enumerate(windows):
                # Keep the entire newest window. Older windows give overlap to their successor.
                cameras = window['canonical_cameras'].detach()
                points = window['canonical_points'].detach()[:, :, grid[0], grid[1]]
                history_c = torch.cat([*past_cameras, cameras], dim=1)
                history_p = torch.cat([*past_points, points], dim=1)
                end = windows[index + 1]['start'] if index + 1 < len(windows) else window['end']
                count = end - window['start']
                past_cameras.append(cameras[:, :count])
                past_points.append(points[:, :count])
                steps = window['phi_steps'] if self.training else [window['phi']]
                weights = [self.refine_decay ** r for r in reversed(range(len(steps)))]
                results = [self._project(history_c, history_p, phi, cache, metrics=i == len(steps)-1)
                           for i, phi in enumerate(steps)]
                # Only loss terms are refinement-weighted. Metrics use the last refinement.
                prefix = results[-1].copy()
                for key in ('total', 'camera_xy', 'point_xy', 'point_3d'):
                    prefix[key] = sum(w * r[key] for w, r in zip(weights, results)) / sum(weights)
                prefixes.append(prefix)
                if prefix_metrics is not None:
                    # Validation only. Online metrics use the de-duplicated current segment.
                    with torch.no_grad():
                        online = self._project(cameras[:, :count], points[:, :count], steps[-1], cache,
                                               start=window['start'], metrics=True)
                    metrics = {k: v.detach() for k, v in prefix.items() if k.endswith('_rmse_m')}
                    metrics.update({'online_' + k: online[k] for k in list(metrics)})
                    prefix_metrics.append(metrics)

        result = {key: sum(item[key] for item in prefixes) / len(prefixes) for key in prefixes[0]}
        for key in ('camera_count', 'point_count'):
            result['min_' + key] = torch.stack([r[key] for r in prefixes]).amin()
        result['prefix_count'] = result['total'].new_tensor(len(prefixes))
        return result

    @staticmethod
    def _targets(target, device, grid):
        required = ('absolute_poses', 'depth', 'K', 'world_to_dop')
        t = {key: target[key].to(device).float() for key in required}
        matrix = t['world_to_dop']
        inverse = torch.linalg.inv(matrix)
        # Square-area-equivalent GSD: equals the ordinary GSD for square DOP pixels.
        height_gsd = torch.linalg.det(inverse[:, :2, :2]).abs().sqrt()
        valid_mask = target['valid_mask'].to(device) if 'valid_mask' in target else None
        crop_mask = target.get('mask_outside_dop')
        local_all, valid_all = depth_to_pointmap(t['depth'], t['K'], grid)
        if valid_mask is not None:
            valid_all = valid_all & valid_mask[:, :, grid[0], grid[1]]
        poses_all = t['absolute_poses']
        world_all = torch.einsum('bnij,bnhwj->bnhwi', poses_all[..., :3, :3], local_all) + poses_all[:, :, None, None, :3, 3]
        point_gt_all = transform_xy(world_all[..., :2], matrix)
        height_all = world_all[..., 2] - poses_all[:, :1, None, None, 2, 3]
        height_px = height_all / height_gsd[:, None, None, None]
        point_xyz = torch.cat((point_gt_all, height_px[..., None]), -1)
        valid_all &= torch.isfinite(point_xyz).all(-1)
        camera_gt = transform_xy(poses_all[..., :2, 3], matrix)
        camera_valid = torch.isfinite(camera_gt).all(-1)
        if crop_mask is not None and crop_mask.any():
            wh = target['dop_size_hw'].to(device).flip(-1)[:, None]
            full = ~crop_mask.to(device).reshape(-1, 1)
            camera_valid &= full | ((camera_gt >= 0) & (camera_gt < wh)).all(-1)
            valid_all &= full[..., None, None] | (
                (point_gt_all >= 0) & (point_gt_all < wh[:, :, None, None])).all(-1)
        return dict(world=world_all, valid=valid_all, point_xyz=point_xyz,
                    height=height_all, camera_gt=camera_gt, camera_valid=camera_valid,
                    poses=poses_all, inverse=inverse, height_gsd=height_gsd)

    def _project(self, cameras, points, phi, cache, *, start=0, metrics=False):
        span = slice(start, start + cameras.shape[1])
        camera = project_to_dop(cameras, phi)
        xyz = project_to_dop_3d(points, phi)
        camera_valid = cache['camera_valid'][:, span]
        valid = cache['valid'][:, span] & torch.isfinite(xyz).all(-1)
        nc, np = camera_valid.sum(), valid.sum()
        norm = DOP_PIXEL_UNIT
        cam_error = F.smooth_l1_loss(camera / norm, cache['camera_gt'][:, span] / norm,
                                     beta=.01, reduction='none')
        error = F.smooth_l1_loss(xyz / norm, cache['point_xyz'][:, span] / norm,
                                 beta=.01, reduction='none')
        camera_loss = cam_error.masked_fill(~camera_valid[..., None], 0).sum() / (nc.clamp_min(1) * 2)
        per_axis = error.masked_fill(~valid[..., None], 0).flatten(0, -2).sum(0) / np.clamp_min(1)
        point_loss, xyz_loss = per_axis[:2].mean(), per_axis.mean()
        total = self.lambda_camera * camera_loss + self.lambda_point * point_loss + self.lambda_point_3d * xyz_loss
        result = dict(total=total, camera_xy=camera_loss, point_xy=point_loss, point_3d=xyz_loss)
        if metrics:
            with torch.no_grad():
                camera_delta = transform_xy(camera, cache['inverse']) - cache['poses'][:, span, :2, 3]
                point_delta = transform_xy(xyz[..., :2], cache['inverse']) - cache['world'][:, span, ..., :2]
                height_delta = xyz[..., 2] * cache['height_gsd'][:, None, None, None] - cache['height'][:, span]
                cam_sq = camera_delta.square().sum(-1).masked_fill(~camera_valid, 0).sum()
                xy_sq = point_delta.square().sum(-1).masked_fill(~valid, 0).sum()
                z_sq = height_delta.square().masked_fill(~valid, 0).sum()
                result.update(camera_count=nc.float(), point_count=np.float(),
                              camera_xy_rmse_m=(cam_sq / nc.clamp_min(1)).sqrt(),
                              point_xy_rmse_m=(xy_sq / np.clamp_min(1)).sqrt(),
                              point_3d_rmse_m=((xy_sq + z_sq) / np.clamp_min(1)).sqrt())
        return result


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
        return dict(total=total, canonical_point=point, canonical_camera=camera,
                    canonical_depth=depth_loss, relative_rotation=rotation)


class JointLoss(torch.nn.Module):
    def __init__(self, lambda_camera=1., lambda_point=1., lambda_point_3d=1., lambda_geometry=1., lambda_alignment=.5,
                 sah_refine_decay=.6, monitor_geometry=True,
                 geometry_loss_mode='native_loger',
                 lambda_global=.5, lambda_rotation=.1, lambda_translation=10.,
                 alignment_point_stride=1, scale_estimation_stride=1):
        super().__init__()
        self.alignment = SatelliteGeographicLoss(lambda_camera, lambda_point, lambda_point_3d,
                                                 sah_refine_decay, alignment_point_stride)
        if geometry_loss_mode == 'native_loger':
            self.geometry = LoGeRLoss(lambda_global, lambda_rotation, lambda_translation, scale_estimation_stride)
        elif geometry_loss_mode == 'canonical':
            self.geometry = CanonicalGeometryLoss()
        else:
            raise ValueError(f'Unknown geometry_loss_mode: {geometry_loss_mode}')
        self.lambda_geometry, self.lambda_alignment = lambda_geometry, lambda_alignment
        self.monitor_geometry = monitor_geometry

    def forward(self, prediction, target, *, prefix_metrics=None):
        alignment = self.alignment(prediction, target, prefix_metrics=prefix_metrics)
        if self.lambda_geometry or self.monitor_geometry:
            train_geo = torch.is_grad_enabled() and self.lambda_geometry > 0
            with torch.set_grad_enabled(train_geo), torch.autocast(alignment['total'].device.type, enabled=False):
                geometry = self.geometry(prediction, target)
        else:
            geometry = {'total': alignment['total'].new_zeros(())}
        if 'sequence_scale' in geometry:
            geometry['sequence_scale'] = geometry['sequence_scale'].mean()
        with torch.no_grad():
            window = prediction['satellite_windows'][-1]
            canonical = window['canonical_scale'].float()
            states = torch.cat([phi.float() for w in prediction['satellite_windows']
                                for phi in w['phi_steps']])
            valid = torch.isfinite(states).all() & (states[:, 5].abs() <= 80).all()
            valid &= (torch.isfinite(canonical) & (canonical > 1e-8)).all()
            if self.lambda_alignment and self.alignment.lambda_camera:
                valid &= alignment['min_camera_count'] > 0
            if self.lambda_alignment and (self.alignment.lambda_point or self.alignment.lambda_point_3d):
                valid &= alignment['min_point_count'] > 0
            if self.lambda_geometry:
                valid &= geometry.get('geometry_valid', 1) == 1
            sah = window['phi'][:, 5].float().clamp(-80., 80.).exp()
            matrix = target['world_to_dop'].to(sah.device).float()
            gsd = torch.linalg.det(matrix[:, :2, :2]).abs().rsqrt()
            geometry.update(canonical_scale=canonical.mean(), sah_scale=sah.mean(),
                            effective_metric_scale=(gsd * sah / canonical.clamp_min(1e-8)).mean())
        geometry_total = geometry['total']
        total = self.lambda_alignment * alignment['total'] + self.lambda_geometry * geometry_total
        result = {**alignment, **geometry, 'geometry_total': geometry_total,
                  'alignment_total': alignment['total'], 'total': total}
        finite = torch.isfinite(torch.stack([v.detach() for v in result.values()])).all()
        result['batch_valid'] = (valid & finite).float()
        return result
