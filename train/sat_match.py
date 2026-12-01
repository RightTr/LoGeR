"""GT UAV-patch positions on the fixed DOP token grid, for matching supervision."""

import torch
import torch.nn.functional as F


def uav_query_pixels(query_indices, uav_grid_size, patch_size=14):
    """Map flattened D10 patch indices to frame and image-center pixels."""
    uav_h, uav_w = uav_grid_size
    frame = query_indices // (uav_h * uav_w)
    patch_y = query_indices // uav_w % uav_h
    patch_x = query_indices % uav_w
    return (frame, (patch_x.float() + 0.5) * patch_size,
            (patch_y.float() + 0.5) * patch_size)


def satellite_patch_centers_m(dop_bounds, dop_size_hw, crop_box,
                              satellite_grid_size, patch_size=14):
    """DOP patch centers in East/North metres, matching encode_path's crop."""
    height, width = satellite_grid_size
    bounds = dop_bounds.float()
    size = dop_size_hw.float()
    crop = crop_box.float()
    gsd_x = (bounds[:, 2] - bounds[:, 0]) / (size[:, 1] - 1)
    gsd_y = (bounds[:, 3] - bounds[:, 1]) / (size[:, 0] - 1)
    yy, xx = torch.meshgrid(
        torch.arange(height, device=bounds.device),
        torch.arange(width, device=bounds.device), indexing="ij")
    east = bounds[:, None, 0] + (crop[:, None, 0] +
           (xx.flatten()[None] + 0.5) * patch_size) * gsd_x[:, None]
    north = bounds[:, None, 3] - (crop[:, None, 1] +
            (yy.flatten()[None] + 0.5) * patch_size) * gsd_y[:, None]
    return torch.stack((east, north), dim=-1)


@torch.no_grad()
def project_uav_queries_to_dop(depth, intrinsics, absolute_poses, dop_bounds,
                               dop_size_hw, crop_box, satellite_grid_size,
                               query_indices, uav_grid_size, patch_size=14):
    """Return target patch indices, fractional grid XY, and a valid mask."""
    batch = depth.shape[0]
    sat_h, sat_w = satellite_grid_size
    frame, pixel_x, pixel_y = uav_query_pixels(
        query_indices, uav_grid_size, patch_size)
    pixels = torch.stack((pixel_x, pixel_y, torch.ones_like(pixel_x)), dim=-1)
    frame_index = frame[None].expand(batch, -1)
    batch_index = torch.arange(batch, device=depth.device)[:, None]
    z = depth[batch_index, frame_index, pixel_y.long(), pixel_x.long()].float()
    cameras = intrinsics[batch_index, frame_index].float()
    rays = torch.linalg.solve(cameras, pixels[None, :, :, None].expand(batch, -1, -1, -1))
    local = rays.squeeze(-1) * z[..., None]
    poses = absolute_poses[batch_index, frame_index].float()
    world = (poses[..., :3, :3] @ local[..., None]).squeeze(-1) + poses[..., :3, 3]
    bounds = dop_bounds.float()
    size = dop_size_hw.float()
    dop_x = (world[..., 0] - bounds[:, None, 0]) * (size[:, None, 1] - 1) / (
        bounds[:, None, 2] - bounds[:, None, 0])
    dop_y = (bounds[:, None, 3] - world[..., 1]) * (size[:, None, 0] - 1) / (
        bounds[:, None, 3] - bounds[:, None, 1])
    crop_x = dop_x - crop_box[:, None, 0]
    crop_y = dop_y - crop_box[:, None, 1]
    grid_xy = torch.stack((crop_x / patch_size - 0.5,
                           crop_y / patch_size - 0.5), dim=-1)
    z_y = depth[batch_index, frame_index,
                (pixel_y.long() + 2).clamp(max=depth.shape[-2] - 1), pixel_x.long()]
    z_x = depth[batch_index, frame_index, pixel_y.long(),
                (pixel_x.long() + 2).clamp(max=depth.shape[-1] - 1)]
    continuous = ((z_y - z).abs() < 0.1 * z.abs()) & (
        (z_x - z).abs() < 0.1 * z.abs())
    has_geometry = (torch.isfinite(z) & (z > 0) & continuous
                    & torch.isfinite(world).all(-1))
    in_crop = ((crop_x >= 0) & (crop_x < sat_w * patch_size)
               & (crop_y >= 0) & (crop_y < sat_h * patch_size))
    in_dop = ((dop_x >= 0) & (dop_x < size[:, None, 1])
              & (dop_y >= 0) & (dop_y < size[:, None, 0]))
    valid = has_geometry & in_crop & in_dop
    negative = has_geometry & in_dop & ~in_crop
    gsd_xy_m = torch.stack(((bounds[:, 2] - bounds[:, 0]) / (size[:, 1] - 1),
                            (bounds[:, 3] - bounds[:, 1]) / (size[:, 0] - 1)), dim=-1)
    return {"grid_xy": grid_xy, "gt_query_xy_m": world[..., :2],
            "valid": valid, "positive_mask": valid,
            "negative_mask": negative,
            "gsd_xy_m": gsd_xy_m}


def matching_distribution_loss(logits, targets, grid_size, sigma_m=4.0,
                               patch_size=14):
    """Soft GT heatmap cross-entropy over visible UAV patches."""
    height, width = grid_size
    logits = logits.float()
    yy, xx = torch.meshgrid(
        torch.arange(height, device=logits.device),
        torch.arange(width, device=logits.device), indexing="ij")
    grid = torch.stack((xx, yy), dim=-1).float()
    target_xy = torch.where(targets["valid"][..., None], targets["grid_xy"],
                            torch.zeros_like(targets["grid_xy"]))
    offset_m = grid[None, None] - target_xy[..., None, None, :]
    offset_m = offset_m * (targets["gsd_xy_m"][:, None, None, None] * patch_size)
    target_logit = -offset_m.square().sum(-1).flatten(-2) / (2 * sigma_m**2)
    target_probability = target_logit.softmax(-1)
    log_probability = F.log_softmax(logits, dim=-1)
    match_loss = -(target_probability * log_probability[..., :height * width]).sum(-1)
    valid = targets["valid"]
    negative = targets["negative_mask"]
    total = (match_loss * valid).sum() - (log_probability[..., -1] * negative).sum()
    return total / (valid.sum() + negative.sum()).clamp_min(1)
