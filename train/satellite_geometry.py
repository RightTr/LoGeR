"""DOP-aligned orthographic targets projected from registered UAV geometry."""

import torch
import torch.nn.functional as F


@torch.no_grad()
def project_uav_to_satellite(depth, intrinsics, absolute_poses, dop_bounds,
                             dop_size_hw, crop_box, grid_size, sample_step=2):
    """Project registered UAV surfaces into a dense DOP-aligned satellite map."""
    batch, frames, image_h, image_w = depth.shape
    grid_h, grid_w = grid_size
    device = depth.device
    yy, xx = torch.meshgrid(torch.arange(0, image_h, sample_step, device=device),
                            torch.arange(0, image_w, sample_step, device=device), indexing="ij")
    pixels = torch.stack((xx, yy, torch.ones_like(xx)), -1).float().reshape(-1, 3)
    target_maps, masks, satellite_poses = [], [], []
    for b in range(batch):
        bounds = dop_bounds[b].float()
        dop_h, dop_w = dop_size_hw[b].float()
        left, top = crop_box[b, :2].long()
        z = depth[b, :, ::sample_step, ::sample_step].reshape(frames, -1).float()
        rays = torch.linalg.solve(intrinsics[b].float(), pixels.T.expand(frames, 3, -1))
        local = rays.transpose(1, 2) * z[..., None]
        poses = absolute_poses[b].float()
        world = torch.einsum("nij,nkj->nki", poses[:, :3, :3], local) + poses[:, None, :3, 3]
        pixel_x = (world[..., 0] - bounds[0]) * (dop_w - 1) / (bounds[2] - bounds[0]) - left
        pixel_y = (bounds[3] - world[..., 1]) * (dop_h - 1) / (bounds[3] - bounds[1]) - top
        ix, iy = pixel_x.floor().long(), pixel_y.floor().long()
        valid = ((z > 0) & torch.isfinite(world).all(-1) &
                 (ix >= 0) & (ix < grid_w) & (iy >= 0) & (iy < grid_h))
        heights = torch.full((grid_h * grid_w,), -torch.inf, device=device)
        flat = iy[valid] * grid_w + ix[valid]
        heights.scatter_reduce_(0, flat, world[..., 2][valid], reduce="amax", include_self=True)
        mask = torch.isfinite(heights).reshape(grid_h, grid_w)
        virtual_height = torch.maximum(world[..., 2][z > 0].max(), poses[:, 2, 3].max()) + 50.0
        py, px = torch.meshgrid(torch.arange(grid_h, device=device),
                                torch.arange(grid_w, device=device), indexing="ij")
        metres_x = (bounds[2] - bounds[0]) / (dop_w - 1)
        metres_y = (bounds[3] - bounds[1]) / (dop_h - 1)
        x = (px + .5 - grid_w / 2) * metres_x
        y = (py + .5 - grid_h / 2) * metres_y
        depth_map = torch.where(mask, virtual_height - heights.reshape(grid_h, grid_w), 0)
        target_maps.append(torch.stack((x, y, depth_map), -1))
        masks.append(mask)
        # Satellite camera x points east, y south, z down (a proper rotation).
        center_x = bounds[0] + (left + grid_w / 2) * metres_x
        center_y = bounds[3] - (top + grid_h / 2) * metres_y
        sat_pose = torch.eye(4, device=device)
        sat_pose[:3, :3] = torch.diag(torch.tensor([1., -1., -1.], device=device))
        sat_pose[:3, 3] = torch.stack((center_x, center_y, virtual_height))
        satellite_poses.append(torch.linalg.inv(poses[0]) @ sat_pose)
    return torch.stack(target_maps), torch.stack(masks), torch.stack(satellite_poses)


def satellite_geometry_loss(prediction, target, valid, scale,
                            lambda_normal, lambda_confidence):
    points = prediction["points"].float()
    target = target.float()
    scaled = points * scale[:, None, None, None]
    error = (scaled - target).abs().mean(-1)
    # The same jointly fitted scale is used for UAV and satellite geometry.
    depth_weight = target[..., 2].clamp_min(1)
    geometry = ((error / depth_weight) * valid).sum() / valid.sum().clamp_min(1)
    good = valid[:, :-1, :-1] & valid[:, 1:, :-1] & valid[:, :-1, 1:]
    pn = F.normalize(torch.cross(scaled[:, 1:, :-1]-scaled[:, :-1, :-1],
                                 scaled[:, :-1, 1:]-scaled[:, :-1, :-1], dim=-1), dim=-1)
    tn = F.normalize(torch.cross(target[:, 1:, :-1]-target[:, :-1, :-1],
                                 target[:, :-1, 1:]-target[:, :-1, :-1], dim=-1), dim=-1)
    normal = ((1 - (pn * tn).sum(-1).clamp(-1, 1)) * good).sum() / good.sum().clamp_min(1)
    with torch.no_grad():
        confident = valid & ((scaled - target).norm(dim=-1) < 0.05 * depth_weight)
    confidence = F.binary_cross_entropy_with_logits(
        prediction["confidence_logits"].float(), confident.float())
    total = geometry + lambda_normal * normal + lambda_confidence * confidence
    squared = (scaled - target).square().sum(-1)
    height_squared = (scaled[..., 2] - target[..., 2]).square()
    return {"satellite": total, "satellite_geo": geometry,
            "satellite_normal": normal, "satellite_confidence": confidence,
            "satellite_valid_fraction": valid.float().mean(), "rho": prediction["rho"].mean(),
            "satellite_point_rmse_m": ((squared * valid).sum() / valid.sum().clamp_min(1)).sqrt(),
            "satellite_depth_rmse_m": ((height_squared * valid).sum() / valid.sum().clamp_min(1)).sqrt()}
