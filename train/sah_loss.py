"""Training-only teacher and supervision for recurrent satellite alignment."""

import torch
import torch.nn.functional as F

from loger.models.layers.recurrent_sah import alignment_rotation
from train.loss import (depth_to_pointmap, estimate_scale, global_pointmap_loss,
                        relative_pose_loss, rotation_geodesic)


def long_sequence_geometry_loss(prediction, batch):
    """Train SE(3)-merged cameras and pointmaps over the whole sampled sequence."""
    poses = prediction["reference_camera_poses"].float()
    points = prediction["local_points"][:, :, ::8, ::8].float()
    gt_local, valid = depth_to_pointmap(
        batch["depth"].to(poses.device).float(),
        batch["K"].to(poses.device).float())
    gt_local = gt_local[:, :, ::8, ::8]
    valid = valid[:, :, ::8, ::8] & torch.isfinite(points).all(-1)
    gt_poses = batch["poses"].to(poses.device).float()
    scale = estimate_scale(points, gt_local, valid)
    pose_loss, rotation_loss, translation_loss = relative_pose_loss(
        poses, gt_poses, scale, valid.flatten(2).any(-1), .1, 10.0)
    dense_loss = global_pointmap_loss(points, poses, gt_local, gt_poses,
                                      valid, scale)

    source = poses[..., :3, 3]
    target = gt_poses[..., :3, 3]
    with torch.no_grad():
        source_mean, target_mean = source.mean(1, keepdim=True), target.mean(1, keepdim=True)
        x, y = source - source_mean, target - target_mean
        u, singular, vh = torch.linalg.svd(x.transpose(1, 2) @ y)
        sign = torch.det(u @ vh)
        diagonal = torch.diag_embed(torch.stack((torch.ones_like(sign),
                                                 torch.ones_like(sign), sign), -1))
        fit_rotation = u @ diagonal @ vh
        fit_scale = ((singular * diagonal.diagonal(dim1=-2, dim2=-1)).sum(-1) /
                     x.square().sum((1, 2)).clamp_min(1e-8))
    aligned = fit_scale[:, None, None] * (source - source_mean) @ fit_rotation + target_mean
    center_error = (aligned - target).norm(dim=-1)
    shape_loss = F.huber_loss(center_error, torch.zeros_like(center_error),
                              delta=1.0)
    return {"camera": pose_loss + shape_loss, "dense": dense_loss,
            "shape": shape_loss, "rotation": rotation_loss.detach(),
            "translation": translation_loss.detach(),
            "sim3_center_m": center_error.square().mean().sqrt().detach()}


def overlap_consistency_loss(chunks):
    losses = []
    for previous, current in zip(chunks, chunks[1:]):
        overlap = previous["frame_range"][1] - current["frame_range"][0]
        old = previous["aligned_camera_poses"][:, -overlap:]
        new = current["aligned_camera_poses"][:, :overlap]
        camera = F.smooth_l1_loss(old[..., :3, 3], new[..., :3, 3])
        rotation = F.smooth_l1_loss(old[..., :3, :3], new[..., :3, :3])
        points = F.smooth_l1_loss(
            previous["geometry_anchors"][:, -overlap:],
            current["geometry_anchors"][:, :overlap])
        losses.append(camera + rotation + .1 * points)
    return torch.stack(losses).mean() if losses else chunks[0]["state"].new_zeros(())


def crop_geometry(batch, device):
    bounds = batch["satellite_dop_bounds"].to(device).float()
    size = batch["satellite_dop_size_hw"].to(device).float()
    crop = batch["satellite_crop_box"].to(device).float()
    gsd_x = (bounds[:, 2] - bounds[:, 0]) / (size[:, 1] - 1)
    gsd_y = (bounds[:, 3] - bounds[:, 1]) / (size[:, 0] - 1)
    span = torch.stack(((crop[:, 2] - crop[:, 0]) * gsd_x,
                        (crop[:, 3] - crop[:, 1]) * gsd_y), dim=-1)
    center = torch.stack((bounds[:, 0] + (crop[:, 0] +
                                           (crop[:, 2] - crop[:, 0]) / 2) * gsd_x,
                          bounds[:, 3] - (crop[:, 1] +
                                           (crop[:, 3] - crop[:, 1]) / 2) * gsd_y), dim=-1)
    return center, span


@torch.no_grad()
def alignment_teacher(first_chunk, batch):
    """Fit a local-to-ENU teacher from the first chunk's GT poses and depth."""
    poses = first_chunk["aligned_camera_poses"].float()
    start, end = first_chunk["frame_range"]
    gt = batch["absolute_poses"][:, start:end].to(poses.device).float()
    depth = batch["depth"][:, start:end, ::8, ::8].to(poses.device).float()
    predicted_depth = first_chunk["local_depth_sample"].float()
    ratios = torch.where((depth > 0) & (predicted_depth > 0),
                         depth / predicted_depth.clamp_min(1e-8), float("nan"))
    scale = torch.nanmedian(ratios.flatten(1), dim=1).values
    pair_rotation = gt[:, :, :3, :3] @ poses[:, :, :3, :3].transpose(-1, -2)
    u, _, vh = torch.linalg.svd(pair_rotation.mean(dim=1))
    sign = torch.det(u @ vh)
    diagonal = torch.diag_embed(torch.stack((torch.ones_like(sign),
                                             torch.ones_like(sign), sign), dim=-1))
    rotation = u @ diagonal @ vh
    center, span = crop_geometry(batch, poses.device)
    first_local = poses[:, 0, :3, 3]
    first_enu = gt[:, 0, :3, 3]
    translated_xy = first_enu[:, :2] - scale[:, None] * (
        rotation @ first_local[..., None]).squeeze(-1)[:, :2]
    return {"rotation": rotation, "log_scale": scale.log(),
            "xy": (translated_xy - center) / span,
            "center": center, "span": span}


@torch.no_grad()
def gt_sparse_points(batch, start, end, device):
    """Project GT depth at the same pixels used by the LoGeR anchors."""
    depth = batch["depth"][:, start:end, ::8, ::8].to(device).float()
    intrinsics = batch["K"][:, start:end].to(device).float()
    poses = batch["absolute_poses"][:, start:end].to(device).float()
    height, width = batch["depth"].shape[-2:]
    yy, xx = torch.meshgrid(torch.arange(0, height, 8, device=device),
                            torch.arange(0, width, 8, device=device), indexing="ij")
    pixels = torch.stack((xx, yy, torch.ones_like(xx)), dim=-1).float()
    rays = torch.linalg.solve(intrinsics, pixels.reshape(-1, 3).T)
    local = rays.transpose(-1, -2).reshape(*depth.shape, 3) * depth[..., None]
    world = torch.einsum("bfij,bfhwj->bfhwi", poses[:, :, :3, :3], local)
    world += poses[:, :, None, None, :3, 3]
    return world, depth > 0


def project_xy_and_height(points, decoded, rotation, teacher):
    projected = torch.einsum("bij,b...j->b...i", rotation, points)
    projected = projected * decoded["scale"].view(-1, *([1] * (points.ndim - 2)), 1)
    translation_xy = teacher["center"] + decoded["xy"] * teacher["span"]
    projected_xy = projected[..., :2] + translation_xy.view(
        -1, *([1] * (points.ndim - 2)), 2)
    return projected_xy, projected[..., 2]


def geometry_errors(geometry, decoded, rotation, teacher):
    camera_xy, _ = project_xy_and_height(geometry["centers"], decoded, rotation, teacher)
    center_error = (camera_xy - geometry["gt_centers"]).norm(dim=-1)
    point_xy, point_height = project_xy_and_height(
        geometry["points"], decoded, rotation, teacher)
    valid = geometry["valid"]
    xy_error = (point_xy - geometry["gt_points"][..., :2]).norm(dim=-1)
    height_target = geometry["gt_points"][..., 2]
    weights = valid.float()
    count = weights.flatten(1).sum(dim=1).clamp_min(1)
    predicted_mean = (point_height * weights).flatten(1).sum(dim=1) / count
    target_mean = (height_target * weights).flatten(1).sum(dim=1) / count
    height_error = ((point_height - predicted_mean[:, None, None, None]) -
                    (height_target - target_mean[:, None, None, None])).abs()
    camera_loss = F.huber_loss(center_error, torch.zeros_like(center_error),
                               delta=10.0) / 50.0
    dense_xy_loss = (F.huber_loss(xy_error, torch.zeros_like(xy_error),
                                   delta=10.0, reduction="none") * weights).flatten(1).sum(1) / count / 50.0
    height_loss = (F.huber_loss(height_error, torch.zeros_like(height_error),
                                delta=10.0, reduction="none") * weights).flatten(1).sum(1) / count / 50.0
    return {"camera": camera_loss, "dense_xy": dense_xy_loss.mean(),
            "height": height_loss.mean(),
            "center_m": center_error.square().mean().sqrt().detach(),
            "dense_xy_m": ((xy_error.square() * weights).flatten(1).sum(1) /
                            count).sqrt().mean().detach()}


def recurrent_alignment_loss(chunks, batch, gamma=.6, teacher=None,
                             history_weight=.5, lambda_height=.25,
                             detach_geometry=False):
    """At each refinement, align and supervise every chunk observed so far."""
    if teacher is None:
        teacher = alignment_teacher(chunks[0], batch)
    gt_poses = batch["absolute_poses"].to(teacher["rotation"].device).float()
    chunk_losses = []
    details = []
    history = []
    for chunk_index, chunk in enumerate(chunks):
        start, end = chunk["frame_range"]
        if history:
            overlap = max(0, chunks[chunk_index - 1]["frame_range"][1] - start)
            for key in history[-1]:
                history[-1][key] = history[-1][key][:, :-overlap] if overlap else history[-1][key]
        gt_points, gt_valid = gt_sparse_points(batch, start, end,
                                                teacher["rotation"].device)
        centers = chunk["aligned_camera_poses"][:, :, :3, 3].float()
        points = chunk["geometry_anchors"].float()
        if detach_geometry:
            centers, points = centers.detach(), points.detach()
        history.append({"centers": centers,
                        "gt_centers": gt_poses[:, start:end, :2, 3],
                        "points": points,
                        "gt_points": gt_points,
                        "valid": chunk["geometry_valid"] & gt_valid})
        weights = torch.tensor([gamma ** (len(chunk["iterations"]) - 1 - k)
                                for k in range(len(chunk["iterations"]))],
                               device=teacher["rotation"].device)
        weights = weights / weights.sum()
        iteration_losses = []
        for iteration in chunk["iterations"]:
            decoded = iteration["decoded"]
            rotation = alignment_rotation(decoded)
            rotation_loss = rotation_geodesic(rotation, teacher["rotation"]).mean()
            scale_loss = (iteration["state"][:, 5] - teacher["log_scale"]).abs().mean()
            xy_loss = F.smooth_l1_loss(decoded["xy"], teacher["xy"])
            errors = [geometry_errors(geometry, decoded, rotation, teacher)
                      for geometry in history]
            historical = errors[:-1]
            def combine(key):
                return (errors[-1][key] if not historical else
                        (1 - history_weight) * errors[-1][key] + history_weight *
                        torch.stack([item[key] for item in historical]).mean())
            center_loss = combine("camera")
            dense_loss = combine("dense_xy")
            height_loss = combine("height")
            iteration_losses.append(rotation_loss + scale_loss + xy_loss +
                                    center_loss + dense_loss + lambda_height * height_loss)
            gravity_cos = (decoded["gravity"] * teacher["rotation"][:, :, 2]).sum(-1)
            teacher_yaw = F.normalize(teacher["rotation"][:, :2, 0], dim=-1)
            yaw_dot = (decoded["yaw"] * teacher_yaw).sum(-1)
            yaw_cross = (decoded["yaw"][:, 0] * teacher_yaw[:, 1] -
                         decoded["yaw"][:, 1] * teacher_yaw[:, 0])
            details.append({"rotation_deg": (rotation_loss * 180 / torch.pi).detach(),
                            "gravity_deg": (torch.acos(gravity_cos.clamp(-1, 1))
                                            * 180 / torch.pi).mean().detach(),
                            "yaw_deg": (torch.atan2(yaw_cross, yaw_dot).abs()
                                        * 180 / torch.pi).mean().detach(),
                            "relative_scale_pct": ((decoded["scale"] /
                                                    teacher["log_scale"].exp() - 1).abs()
                                                   * 100).mean().detach(),
                            "xy_error_m": (((decoded["xy"] - teacher["xy"])
                                            * teacher["span"]).norm(dim=-1).mean()).detach(),
                            "log_scale_error": scale_loss.detach(),
                            "log_scale": iteration["state"][:, 5].mean().detach(),
                            "xy": xy_loss.detach(),
                            "center_m": combine("center_m"),
                            "dense_xy_m": combine("dense_xy_m"),
                            "chunk1_center_m": errors[0]["center_m"],
                            "chunk1_dense_xy_m": errors[0]["dense_xy_m"],
                            "evaluated_chunks": torch.tensor(chunk_index + 1),
                            "evaluated_frames": torch.tensor(sum(
                                geometry["centers"].shape[1] for geometry in history)),
                            "delta_norm": iteration["delta"].norm(dim=-1).mean().detach(),
                            "delta_log_scale": iteration["delta"][:, 5].mean().detach()})
        chunk_weight = 1 + .1 * chunk_index
        chunk_losses.append(torch.stack(iteration_losses).dot(weights) * chunk_weight)
    total_weight = sum(1 + .1 * index for index in range(len(chunks)))
    return {"total": torch.stack(chunk_losses).sum() / total_weight,
            "chunk_losses": chunk_losses,
            "iterations": details,
            "teacher": teacher}
