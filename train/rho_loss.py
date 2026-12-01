"""Metric supervision for causal satellite rho scale correction."""

import torch
import torch.nn.functional as F


def recurrent_rho_loss(prediction, batch):
    device = prediction["chunk_rhos"].device
    bounds = batch["satellite_dop_bounds"].to(device).float()
    size = batch["satellite_dop_size_hw"].to(device).float()
    gsd = .5 * ((bounds[:, 2] - bounds[:, 0]) / (size[:, 1] - 1) +
                (bounds[:, 3] - bounds[:, 1]) / (size[:, 0] - 1))
    depth_gt = batch["depth"].to(device).float()
    poses_gt = batch["poses"].to(device).float()
    rho_losses, depth_losses, translation_losses, scale_errors = [], [], [], []
    rho_targets, scale_targets, depth_rmses = [], [], []
    for chunk in prediction["rho_windows"]:
        start, end = chunk["frame_range"]
        raw_depth = chunk["raw_local_points"][..., 2].float()
        target_depth = depth_gt[:, start:end]
        valid = (target_depth > 0) & (raw_depth > 0) & torch.isfinite(raw_depth)
        ratio = torch.where(valid[:, :, ::8, ::8],
                            target_depth[:, :, ::8, ::8] /
                            raw_depth[:, :, ::8, ::8].clamp_min(1e-8), float("nan"))
        scale_gt = torch.nanmedian(ratio.flatten(1), dim=1).values.detach()
        rho_gt = gsd / scale_gt
        rho = chunk["rho"].float()
        metric_scale = gsd / rho
        rho_targets.append(rho_gt)
        scale_targets.append(scale_gt)
        rho_losses.append((rho.log() - rho_gt.log()).abs().mean())
        depth_residual = raw_depth * metric_scale[:, None, None, None] - target_depth
        depth_rmses.append(((depth_residual.square() * valid).sum() /
                            valid.sum().clamp_min(1)).sqrt().detach())
        depth_error = F.huber_loss(raw_depth * metric_scale[:, None, None, None],
                                   target_depth, delta=10.0, reduction="none")
        depth_losses.append((depth_error * valid).sum() / valid.sum().clamp_min(1) / 10.0)
        raw_pose = chunk["raw_camera_poses"].float()
        gt_pose = poses_gt[:, start:end]
        raw_relative = torch.linalg.inv(raw_pose[:, :1]) @ raw_pose
        gt_relative = torch.linalg.inv(gt_pose[:, :1]) @ gt_pose
        translation_losses.append(F.huber_loss(
            raw_relative[..., :3, 3] * metric_scale[:, None, None],
            gt_relative[..., :3, 3], delta=10.0) / 10.0)
        scale_errors.append((metric_scale / scale_gt - 1).abs().mean().detach())
    scale_targets = torch.stack(scale_targets, dim=1)
    predicted_relative = prediction["chunk_scale_factors"].float()
    target_relative = scale_targets / scale_targets[:, :1]
    relative_rho = F.smooth_l1_loss(
        predicted_relative[:, 1:].log(), target_relative[:, 1:].log(),
        beta=0.1) if predicted_relative.shape[1] > 1 else predicted_relative.sum() * 0
    deltas = prediction["chunk_log_rho_deltas"][:, 1:].float()
    return {"relative_rho": relative_rho,
            "delta_saturation": (deltas.abs() > 0.09).float().mean() if deltas.numel() else deltas.sum() * 0,
            "rho": torch.stack(rho_losses).mean(),
            "metric_depth": torch.stack(depth_losses).mean(),
            "metric_translation": torch.stack(translation_losses).mean(),
            "overlap_rho": prediction["chunk_log_rho_deltas"][:, 1:].abs().sum() /
                           max(1, prediction["chunk_log_rho_deltas"][:, 1:].numel()),
            "relative_scale_error": torch.stack(scale_errors).mean(),
            "metric_depth_rmse": torch.stack(depth_rmses).mean(),
            "rho_targets": torch.stack(rho_targets, dim=1),
            "scale_targets": scale_targets}
