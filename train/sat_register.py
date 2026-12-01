"""Predicted UAV geometry to DOP registration through probabilistic matches."""

import torch

from train.sat_match import satellite_patch_centers_m


def _yaw_only_pose(pose):
    """Keep the forward pose, but expose only yaw and XY translation gradients."""
    rotation = pose[..., :3, :3]
    yaw = torch.atan2(rotation[..., 1, 0], rotation[..., 0, 0])
    delta = yaw - yaw.detach()
    c, s = delta.cos(), delta.sin()
    zero, one = torch.zeros_like(c), torch.ones_like(c)
    rz = torch.stack((c, -s, zero, s, c, zero, zero, zero, one), -1)
    rz = rz.reshape(*pose.shape[:-2], 3, 3)
    result = pose.detach().clone()
    result[..., :3, :3] = rz @ rotation.detach()
    result[..., :2, 3] = pose[..., :2, 3]
    return result


def project_predicted_queries_to_dop(prediction, query_indices, uav_grid_size,
                                     dop_bounds, dop_size_hw, crop_box,
                                     satellite_grid_size, patch_size=14):
    """Project raw predicted UAV points using predicted Camera, Pose and rho."""
    uav_h, uav_w = uav_grid_size
    query_indices = query_indices[None].expand(prediction["raw_local_points"].shape[0], -1)
    frame = query_indices // (uav_h * uav_w)
    pixel_y = ((query_indices // uav_w % uav_h + 0.5) * patch_size).long()
    pixel_x = ((query_indices % uav_w + 0.5) * patch_size).long()
    batch_index = torch.arange(prediction["raw_local_points"].shape[0],
                               device=query_indices.device)[:, None]
    local = prediction["raw_local_points"][batch_index, frame, pixel_y, pixel_x].detach().float()
    valid = torch.isfinite(local).all(-1) & (local[..., 2] > 0)
    local = torch.where(valid[..., None], local, torch.zeros_like(local))
    camera = prediction["raw_camera_poses"].detach().float()
    satellite = prediction["satellite_geometry"]
    pose = _yaw_only_pose(satellite["pose"].float())
    selected_camera = camera[batch_index, frame]
    camera_world = (selected_camera[..., :3, :3] @ local[..., None]).squeeze(-1)
    camera_world = camera_world + selected_camera[..., :3, 3]
    reference = (camera[:, :1, :3, :3].transpose(-1, -2)
                 @ (camera_world - camera[:, :1, :3, 3])[..., None]).squeeze(-1)
    point = (pose[:, None, :3, :3].transpose(-1, -2)
             @ (reference - pose[:, None, :3, 3])[..., None]).squeeze(-1)
    rho = satellite["rho"].float().reshape(-1, 1, 1)
    sat_h, sat_w = satellite_grid_size
    center = point.new_tensor([sat_w * patch_size / 2 - 0.5,
                               sat_h * patch_size / 2 - 0.5])
    crop_pixel = point[..., :2] / rho + center
    bounds = dop_bounds.float()
    size = dop_size_hw.float()
    crop = crop_box.float()
    gsd_x = (bounds[:, 2] - bounds[:, 0]) / (size[:, 1] - 1)
    gsd_y = (bounds[:, 3] - bounds[:, 1]) / (size[:, 0] - 1)
    east = bounds[:, None, 0] + (crop[:, None, 0] + crop_pixel[..., 0]) * gsd_x[:, None]
    north = bounds[:, None, 3] - (crop[:, None, 1] + crop_pixel[..., 1]) * gsd_y[:, None]
    geo_xy_m = torch.stack((east, north), -1)
    rigid = (torch.linalg.det(pose[:, :3, :3]).detach() > 0.9)
    return geo_xy_m, valid & rigid[:, None] & torch.isfinite(geo_xy_m).all(-1)


def soft_registration_loss(logits, geo_query_xy_m, sat_xy_m, valid_mask,
                           sigma_m=4.0, no_match_threshold=0.5,
                           max_entropy_ratio=0.9, min_reliable_queries=8,
                           min_spread_m=5.0):
    """Density at predicted geometry; never collapse a multimodal heatmap."""
    log_probability = logits.detach().float().log_softmax(-1)
    spatial = log_probability[..., :-1]
    no_match = log_probability[..., -1].exp()
    conditional = spatial.softmax(-1)
    entropy = -(conditional * conditional.clamp_min(1e-12).log()).sum(-1)
    entropy_ratio = entropy / torch.log(torch.tensor(
        spatial.shape[-1], device=logits.device, dtype=torch.float32))
    reliable = (valid_mask & (no_match < no_match_threshold)
                & (entropy_ratio < max_entropy_ratio))
    count = reliable.sum(-1)
    geometry = torch.where(valid_mask[..., None], geo_query_xy_m,
                           torch.zeros_like(geo_query_xy_m))
    center = (geometry * reliable[..., None]).sum(1) / count.clamp_min(1)[:, None]
    spread = ((geometry - center[:, None]).square().sum(-1)
              * reliable).sum(1) / count.clamp_min(1)
    active = (count >= min_reliable_queries) & (spread.sqrt() >= min_spread_m)
    reliable = reliable & active[:, None]
    distance2 = (geometry[:, :, None] - sat_xy_m[:, None]).square().sum(-1)
    log_density = torch.logsumexp(spatial - distance2 / (2 * sigma_m**2), -1)
    log_density = torch.where(reliable, log_density, torch.zeros_like(log_density))
    loss = -log_density.sum() / reliable.sum().clamp_min(1)
    return {"loss": loss, "valid_fraction": reliable.float().mean(),
            "skip_rate": (~active).float().mean(), "reliable": reliable,
            "no_match_rate": (no_match >= no_match_threshold).float().mean()}


def registration_from_prediction(prediction, matching, dop_bounds, dop_size_hw,
                                 crop_box, sigma_m=4.0, **reliability):
    window = matching
    grid_size = matching["satellite_grid_size"]
    geo_xy, valid = project_predicted_queries_to_dop(
        prediction, window["query_indices"], window["uav_grid_size"],
        dop_bounds, dop_size_hw, crop_box, grid_size)
    centers = satellite_patch_centers_m(
        dop_bounds, dop_size_hw, crop_box, grid_size)
    result = soft_registration_loss(
        matching["logits"], geo_xy, centers, valid, sigma_m, **reliability)
    result["geometry_xy_m"] = geo_xy
    return result
