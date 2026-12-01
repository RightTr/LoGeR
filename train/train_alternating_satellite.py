"""Train one alternating UAV/satellite global attention."""

from __future__ import annotations

import json
import csv
import math
import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler
from torch.utils.tensorboard import SummaryWriter

from loger.models.pi3 import Pi3
from loger.models.satellite_encoder import SatelliteEncoder
from loger.datasets import MovingDroneDataset
from train.loss import LoGeRLoss, depth_to_pointmap, rotation_geodesic
from train.satellite_geometry import project_uav_to_satellite, satellite_geometry_loss
from train.rho_loss import recurrent_rho_loss
from train.sat_match import (
    matching_distribution_loss, project_uav_queries_to_dop,
    satellite_patch_centers_m)
from train.sat_register import registration_from_prediction


def select_validation_indices(dataset, windows_per_sequence):
    """Take evenly spaced 24-frame windows from every validation tile."""
    selected = []
    for sequence in dataset.paths:
        indices = [i for i, (path, _) in enumerate(dataset.index) if path == sequence]
        count = min(windows_per_sequence, len(indices))
        positions = np.linspace(0, len(indices) - 1, count).round().astype(int)
        selected.extend(indices[position] for position in positions)
    return selected


def scene_balanced_sampler(dataset, generator):
    """Sample scenes, then tiles, then windows with equal probability."""
    scene_sequences = {}
    sequence_windows = {}
    for sequence, _ in dataset.index:
        scene_sequences.setdefault(sequence.parent.name, set()).add(sequence)
        sequence_windows[sequence] = sequence_windows.get(sequence, 0) + 1
    weights = [1.0 / (len(scene_sequences) * len(scene_sequences[sequence.parent.name]) *
                      sequence_windows[sequence])
               for sequence, _ in dataset.index]
    return WeightedRandomSampler(weights, num_samples=len(dataset),
                                 replacement=True, generator=generator)


def make_loader(paths, stride, size, shuffle, seed, crop_max_side, dop_year,
                windows_per_sequence=None, balance_scenes=False,
                dataset_window_size=24, crop_jitter_patches=0):
    dataset = MovingDroneDataset(
        sequence_paths=paths, output="training", mode="window",
        window_size=dataset_window_size,
        stride=stride, frame_step=1, image_size=size,
        satellite_crop_max_side=crop_max_side, dop_year=dop_year,
        satellite_crop_jitter_patches=crop_jitter_patches)
    generator = torch.Generator().manual_seed(seed)
    selected = (dataset if windows_per_sequence is None else
                Subset(dataset, select_validation_indices(dataset, windows_per_sequence)))
    sampler = scene_balanced_sampler(dataset, generator) if balance_scenes else None
    loader = DataLoader(selected, batch_size=1, shuffle=shuffle and sampler is None,
                        sampler=sampler, num_workers=0,
                        pin_memory=torch.cuda.is_available(), generator=generator)
    return dataset, loader


def load_model(config, device, resumed_weights=None):
    model_config = yaml.safe_load(Path(config["model_config"]).read_text())["model"]
    model_config.pop("se3", None)
    model_config.update(
        alternating_satellite=True,
        satellite_injection=True,
        satellite_geometry=True,
        recurrent_rho=bool(config.get("recurrent_rho", False)),
        satellite_injection_mode=config.get("satellite_injection_mode", "original"),
        matching_enabled=bool(config.get("matching_enabled", False)),
        matching_hidden_dim=int(config.get("matching_hidden_dim", 256)),
        decoder_gradient_checkpointing=True,
        ttt_gradient_checkpointing=True,
    )
    model = Pi3(**model_config)
    if resumed_weights is None:
        checkpoint = torch.load(config["loger_checkpoint"], map_location="cpu", weights_only=True)
        state = checkpoint.get("model_state_dict", checkpoint.get("state_dict", checkpoint))
        model.load_state_dict(state, strict=True)
    else:
        incompatible = model.load_state_dict(resumed_weights, strict=False)
        expected = tuple(prefix for enabled, prefix in (
            (config.get("recurrent_rho", False), "recurrent_rho_head."),
            (config.get("satellite_injection_mode") == "spatial_d36", "satellite_spatial_injection."),
            (config.get("training_stage") == "matching_only", "satellite_matching_head."))
                         if enabled)
        missing = [key for key in incompatible.missing_keys
                   if not key.startswith(expected)] if expected else incompatible.missing_keys
        if missing or incompatible.unexpected_keys:
            raise RuntimeError(f"Checkpoint mismatch: missing={missing}, unexpected={incompatible.unexpected_keys}")
        if incompatible.missing_keys:
            print(f"Initialized new tensors: {incompatible.missing_keys}", flush=True)
    model.uav_encoder.requires_grad_(False)
    stage = config.get("training_stage")
    if stage in ("rho_relative", "spatial_d36", "joint_rho_spatial",
                 "matching_only", "registration_only", "joint_matching",
                 "joint_satellite_control"):
        model.requires_grad_(False)
    if stage == "matching_only":
        model.satellite_matching_head.requires_grad_(True)
        model.alternating_satellite.requires_grad_(True)
    if stage == "registration_only":
        model.satellite_geometry_head.pose_head.requires_grad_(True)
        model.satellite_geometry_head.scale_head.requires_grad_(True)
    if stage in ("joint_matching", "joint_satellite_control"):
        model.alternating_satellite.requires_grad_(True)
        model.satellite_fusion.requires_grad_(True)
        model.satellite_feature_injection.requires_grad_(True)
        model.satellite_geometry_head.requires_grad_(True)
        model.satellite_matching_head.requires_grad_(True)
    if stage == "joint_matching":
        model.requires_grad_(True)
        model.uav_encoder.requires_grad_(False)
    if stage in ("rho_relative", "joint_rho_spatial"):
        model.recurrent_rho_head.requires_grad_(True)
    if stage in ("spatial_d36", "joint_rho_spatial"):
        model.satellite_spatial_injection.requires_grad_(True)
    if stage in ("matching_only", "registration_only"):
        trainable = [name for name, parameter in model.named_parameters()
                     if parameter.requires_grad]
        allowed = (("satellite_matching_head.", "alternating_satellite.")
                   if stage == "matching_only" else
                   ("satellite_geometry_head.pose_head.",
                    "satellite_geometry_head.scale_head."))
        if not trainable or any(not name.startswith(allowed) for name in trainable):
            raise RuntimeError(f"Incorrect {stage} parameter whitelist: {trainable}")
    model.to(device).train()
    return model, [p for p in model.parameters() if p.requires_grad]


def forward(model, batch, encoder, device, config, satellite_condition="correct",
            wrong_dop_path=None):
    crop_box = tuple(int(v) for v in batch["satellite_crop_box"][0])
    encoder_device = next(encoder.parameters()).device
    with torch.autocast(device_type=encoder_device.type, dtype=torch.bfloat16,
                        enabled=encoder_device.type == "cuda"):
        dop_path = (wrong_dop_path if satellite_condition == "wrong"
                    else batch["satellite_dop_path"][0])
        encoded = encoder.encode_path(dop_path, encoder_device, crop_box)
        if satellite_condition == "shuffled":
            encoded["features"] = encoded["features"].flip(1)
    return model(
        batch["rgb"].to(device, non_blocking=True),
        satellite_features=encoded["features"].to(device, non_blocking=True),
        satellite_coords=encoded["coords"].to(device, non_blocking=True),
        satellite_grid_size=encoded["grid_size"],
        window_size=int(config["window_size"]),
        overlap_size=int(config["overlap_size"]),
        num_iterations=1,
        no_detach=True,
        se3=bool(config.get("se3", False)),
        matching_queries_per_chunk=int(config.get("matching_queries_per_chunk", 96)),
    )


def matching_stage_loss(prediction, batch, device, config):
    """Six-frame matching or registration without a GeoGT regression loss."""
    matching = prediction["matching_windows"][0]
    crop = batch["satellite_crop_box"].to(device)
    bounds = batch["satellite_dop_bounds"].to(device)
    size = batch["satellite_dop_size_hw"].to(device)
    grid = matching["satellite_grid_size"]
    with torch.autocast(device_type=device.type, enabled=False):
        targets = project_uav_queries_to_dop(
            batch["depth"].to(device), batch["K"].to(device),
            batch["absolute_poses"].to(device), bounds, size, crop, grid,
            matching["query_indices"], matching["uav_grid_size"])
        centers = satellite_patch_centers_m(bounds, size, crop, grid)
        match_loss = matching_distribution_loss(
            matching["logits"], targets, grid,
            sigma_m=float(config.get("sigma_match_m", 4.0)))
        result = {"total": match_loss, "l_match": match_loss}
        if config["training_stage"] != "matching_only":
            registration = registration_from_prediction(
                prediction, matching, bounds, size, crop,
                sigma_m=float(config.get("sigma_register_m", 4.0)),
                no_match_threshold=float(config.get("registration_no_match_threshold", 0.5)),
                max_entropy_ratio=float(config.get("registration_max_entropy_ratio", 0.9)),
                min_reliable_queries=int(config.get("registration_min_reliable_queries", 8)),
                min_spread_m=float(config.get("registration_min_spread_m", 5.0)))
            result.update(l_register=registration["loss"],
                          registration_valid_fraction=registration["valid_fraction"],
                          registration_skip_rate=registration["skip_rate"])
            result["total"] = (float(config.get("lambda_matching", 0.0)) * match_loss
                               + float(config.get("lambda_registration", 0.1))
                               * registration["loss"])
            valid = targets["positive_mask"]
            gt_xy = torch.where(valid[..., None], targets["gt_query_xy_m"],
                                registration["geometry_xy_m"].detach())
            geo_error = registration["geometry_xy_m"] - gt_xy
            result["dop_xy_rmse_m"] = ((geo_error.square().sum(-1) * valid).sum()
                                         / valid.sum().clamp_min(1)).sqrt().detach()
        probability = matching["logits"].detach().float().softmax(-1)
        best_class = probability.argmax(-1)
        matched = best_class < centers.shape[1]
        best = best_class.clamp(max=centers.shape[1] - 1)
        predicted = centers.gather(1, best[..., None].expand(-1, -1, 2))
        valid = targets["positive_mask"]
        gt_xy = torch.where(valid[..., None], targets["gt_query_xy_m"], predicted)
        error = (predicted - gt_xy).norm(dim=-1)
        result["match_recall_5m"] = ((error < 5) & valid & matched).float().sum() / valid.sum().clamp_min(1)
        result["match_recall_10m"] = ((error < 10) & valid & matched).float().sum() / valid.sum().clamp_min(1)
        result["match_epe_m"] = (error * valid * matched).sum() / (valid & matched).sum().clamp_min(1)
        result["no_match_rate"] = (probability[..., -1] > 0.5).float().mean()
        result["matching_valid_fraction"] = valid.float().mean()
        gsd = targets["gsd_xy_m"]
        crop_center = (crop[:, :2].float() + crop[:, 2:].float()) / 2
        prior = torch.stack((bounds[:, 0] + crop_center[:, 0] * gsd[:, 0],
                             bounds[:, 3] - crop_center[:, 1] * gsd[:, 1]), -1)
        prior_error = (gt_xy - prior[:, None]).norm(dim=-1)
        result["position_only_epe_m"] = (prior_error * valid).sum() / valid.sum().clamp_min(1)
    return result


def _targets(batch, device):
    return {"depth": batch["depth"].to(device, non_blocking=True),
            "intrinsics": batch["K"].to(device, non_blocking=True),
            "poses": batch["poses"].to(device, non_blocking=True)}


def batch_loss(prediction, batch, criterion, device):
    """UAV-only loss used by the original-model and ablation evaluators."""
    return criterion(prediction, _targets(batch, device))


def joint_batch_loss(prediction, batch, criterion, device, config):
    target = _targets(batch, device)
    crop = batch["satellite_crop_box"].to(device)
    grid_size = (int(crop[0, 3] - crop[0, 1]),
                 int(crop[0, 2] - crop[0, 0]))
    with torch.autocast(device_type=device.type, enabled=False):
        sat_target, sat_valid, sat_pose_target = project_uav_to_satellite(
            target["depth"], target["intrinsics"],
            batch["absolute_poses"].to(device),
            batch["satellite_dop_bounds"].to(device),
            batch["satellite_dop_size_hw"].to(device), crop, grid_size)
    satellite = prediction["satellite_geometry"]
    losses = criterion(prediction, target, (satellite["points"], sat_target, sat_valid))
    with torch.autocast(device_type=device.type, enabled=False):
        sat = satellite_geometry_loss(
            satellite, sat_target, sat_valid, losses["sequence_scale"],
            float(config["lambda_satellite_normal"]),
            float(config["lambda_satellite_confidence"]))
        pose_pred = satellite["pose"].float()
        rotation = rotation_geodesic(pose_pred[:, :3, :3], sat_pose_target[:, :3, :3]).mean()
        translation_error = (pose_pred[:, :3, 3] * losses["sequence_scale"][:, None] -
                             sat_pose_target[:, :3, 3])
        sat["satellite_pose"] = 0.1 * rotation + F.huber_loss(
            translation_error, torch.zeros_like(translation_error), delta=10.0) / 100.0
        sat["satellite_pose_translation_m"] = translation_error.norm(dim=-1).mean()
    losses.update(sat)
    losses["total"] = (losses["total"] + float(config["lambda_satellite"]) * sat["satellite"] +
                       float(config["lambda_satellite_pose"]) * sat["satellite_pose"])
    if config.get("recurrent_rho", False):
        rho = recurrent_rho_loss(prediction, batch)
        losses["recurrent_rho_loss"] = rho["rho"]
        losses["relative_rho_loss"] = rho["relative_rho"]
        losses["delta_saturation"] = rho["delta_saturation"]
        losses["metric_depth_loss"] = rho["metric_depth"]
        losses["metric_translation_loss"] = rho["metric_translation"]
        losses["overlap_rho_loss"] = rho["overlap_rho"]
        losses["relative_scale_error"] = rho["relative_scale_error"]
        losses["metric_depth_rmse"] = rho["metric_depth_rmse"]
        losses["rho_targets"] = rho["rho_targets"]
        losses["scale_targets"] = rho["scale_targets"]
        losses["total"] = (losses["total"] +
                           float(config.get("lambda_relative_rho", 0)) * rho["relative_rho"] +
                           float(config.get("lambda_absolute_rho", config.get("lambda_rho", 0))) * rho["rho"] +
                           float(config.get("lambda_metric_depth", config.get("lambda_metric", 0))) * rho["metric_depth"] +
                           float(config.get("lambda_metric_translation", config.get("lambda_metric", 0))) * rho["metric_translation"] +
                           float(config.get("lambda_overlap_rho", 0)) * rho["overlap_rho"])
    return losses


def training_loss(prediction, batch, criterion, device, config, step=None):
    stage = config.get("training_stage")
    if stage in ("matching_only", "registration_only"):
        return matching_stage_loss(prediction, batch, device, config)
    losses = joint_batch_loss(prediction, batch, criterion, device, config)
    if stage in ("joint_matching", "joint_satellite_control"):
        matching = matching_stage_loss(prediction, batch, device, config)
        warmup = int(config.get("lambda_register_warmup_steps", 0))
        register_factor = (1.0 if step is None or warmup == 0
                           else min(1.0, step / warmup))
        losses["total"] = (losses["total"]
                           + float(config.get("lambda_matching", 1.0)) * matching["l_match"]
                           + float(config.get("lambda_registration", 0.1))
                           * register_factor * matching["l_register"])
        losses.update({key: value for key, value in matching.items()
                       if key != "total"})
        losses["register_weight_factor"] = losses["total"].new_tensor(register_factor)
    return losses


def optimizer_groups(model, config):
    stage = config.get("training_stage")
    if stage not in ("matching_only", "registration_only", "joint_matching",
                     "joint_satellite_control"):
        prefixes = ("alternating_satellite.", "satellite_fusion.",
                    "satellite_feature_injection.", "satellite_geometry_head.",
                    "recurrent_rho_head.", "satellite_spatial_injection.")
        return [
            {"params": [p for name, p in model.named_parameters()
                        if p.requires_grad and not name.startswith(prefixes)],
             "lr": float(config["learning_rate"])},
            {"params": [p for name, p in model.named_parameters()
                        if p.requires_grad and name.startswith(prefixes)],
             "lr": float(config["satellite_learning_rate"])},
        ]
    if stage == "matching_only":
        rates = {"satellite_matching_head.": float(config["matching_learning_rate"]),
                 "alternating_satellite.": float(config["satellite_attention_learning_rate"])}
    elif stage in ("joint_matching", "joint_satellite_control"):
        rates = {"satellite_matching_head.": float(config["matching_learning_rate"]),
                 "alternating_satellite.": float(config["satellite_learning_rate"]),
                 "satellite_fusion.": float(config["satellite_learning_rate"]),
                 "satellite_feature_injection.": float(config["satellite_learning_rate"]),
                 "satellite_geometry_head.": float(config["satellite_learning_rate"])}
    else:
        rates = {}
    groups = {}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if rates:
            rate = next((value for prefix, value in rates.items()
                         if name.startswith(prefix)),
                        float(config.get("loger_decoder_learning_rate", 1e-6)))
        else:
            satellite = name.startswith((
                "alternating_satellite.", "satellite_fusion.",
                "satellite_feature_injection.", "satellite_geometry_head.",
                "recurrent_rho_head.", "satellite_spatial_injection."))
            rate = float(config["satellite_learning_rate" if satellite
                                else "learning_rate"])
        groups.setdefault(rate, []).append(parameter)
    return [{"params": parameters, "lr": rate} for rate, parameters in groups.items()]


def log_crop_record(path, batch, split, step):
    """Record the GT-selected DOP crop used by one 24-frame sample."""
    metrics = {key: value[0].tolist()
               for key, value in batch["satellite_crop_metrics"].items()}
    record = {
        "split": split,
        "step": step,
        "crop_source": "gt_oracle_24_frame_coverage",
        "sequence": batch["sequence"][0],
        "frame_ids": batch["frame_ids"][0].tolist(),
        "dop_year": batch["satellite_dop_year"][0],
        "dop_path": batch["satellite_dop_path"][0],
        "dop_size_hw": batch["satellite_dop_size_hw"][0].tolist(),
        "dop_bounds_xyxy": batch["satellite_dop_bounds"][0].tolist(),
        "crop_box_xyxy": batch["satellite_crop_box"][0].tolist(),
        **metrics,
    }
    with path.open("a") as file:
        file.write(json.dumps(record) + "\n")


def trajectory_ate_sim3(predicted, target):
    """Umeyama aligned camera-center RMSE in metres for one window."""
    x = predicted[..., :3, 3].float()
    y = target[..., :3, 3].float()
    valid = torch.isfinite(x).all(-1) & torch.isfinite(y).all(-1)
    x, y = x[valid], y[valid]
    if x.shape[0] < 3:
        return float("nan")
    xc, yc = x - x.mean(0), y - y.mean(0)
    denominator = xc.square().sum()
    if denominator <= 1e-12:
        return float("nan")
    u, singular, vh = torch.linalg.svd(xc.T @ yc)
    signs = torch.ones(3, device=x.device)
    signs[-1] = torch.sign(torch.det(u @ vh))
    rotation = u @ torch.diag(signs) @ vh
    scale = (singular * signs).sum() / denominator
    aligned = (xc @ rotation) * scale + y.mean(0)
    return float((aligned - y).square().sum(-1).mean().sqrt())


@torch.no_grad()
def geometry_metrics(prediction, batch, losses, device):
    """Scale-aligned depth/point errors and Sim(3)-aligned trajectory error."""
    points = prediction.get("raw_local_points", prediction["local_points"]).float()
    poses = prediction.get("raw_camera_poses", prediction["camera_poses"]).float()
    depth = batch["depth"].to(device, non_blocking=True).float()
    intrinsics = batch["K"].to(device, non_blocking=True).float()
    gt_points, valid = depth_to_pointmap(depth, intrinsics)
    valid &= torch.isfinite(points).all(-1)
    valid &= torch.isfinite(poses).all((-1, -2))[..., None, None]
    if not valid.any():
        raise ValueError(f"No valid geometry pixels in {batch['sequence'][0]}")
    scale = losses["sequence_scale"].float().view(-1, 1, 1, 1, 1)
    scaled_points = points * scale
    depth_error = (scaled_points[..., 2] - depth).masked_select(valid)
    local_error = (scaled_points - gt_points).square().sum(-1).masked_select(valid)

    gt_poses = batch["poses"].to(device, non_blocking=True).float()
    pred_relative = torch.linalg.inv(poses[:, :1]) @ poses
    gt_relative = torch.linalg.inv(gt_poses[:, :1]) @ gt_poses
    pred_world = torch.einsum("bnij,bnhwj->bnhwi", pred_relative[..., :3, :3],
                              scaled_points)
    pred_world += pred_relative[:, :, None, None, :3, 3] * scale
    gt_world = torch.einsum("bnij,bnhwj->bnhwi", gt_relative[..., :3, :3],
                            gt_points)
    gt_world += gt_relative[:, :, None, None, :3, 3]
    world_error = (pred_world - gt_world).square().sum(-1).masked_select(valid)
    metrics = {
        "depth_mae_m": float(depth_error.abs().mean()),
        "depth_rmse_m": float(depth_error.square().mean().sqrt()),
        "local_point_rmse_m": float(local_error.mean().sqrt()),
        "global_point_rmse_m": float(world_error.mean().sqrt()),
        "trajectory_ate_sim3_rmse_m": trajectory_ate_sim3(poses[0], gt_poses[0]),
        "camera_rotation_deg": float(losses["rotation"] * 180 / math.pi),
    }
    if "satellite_geometry" in prediction:
        satellite = prediction["satellite_geometry"]
        crop = batch["satellite_crop_box"][0].to(device).float()
        bounds = batch["satellite_dop_bounds"][0].to(device).float()
        dop_h, dop_w = batch["satellite_dop_size_hw"][0].to(device).float()
        uav_relative = torch.linalg.inv(poses[:, :1]) @ poses
        sat_pose = satellite["pose"].float()
        sat_rotation = sat_pose[:, :3, :3]
        relative_centers = uav_relative[..., :3, 3]
        satellite_centers = (sat_rotation.transpose(-1, -2)[:, None]
                             @ (relative_centers - sat_pose[:, None, :3, 3])[..., None]).squeeze(-1)
        rho = satellite["rho"].float()[:, None]
        predicted_u = satellite_centers[..., 0] / rho + (crop[2] - crop[0]) / 2 - .5
        predicted_v = satellite_centers[..., 1] / rho + (crop[3] - crop[1]) / 2 - .5
        gt_position = batch["absolute_poses"][0, :, :3, 3].to(device).float()
        metres_x = (bounds[2] - bounds[0]) / (dop_w - 1)
        metres_y = (bounds[3] - bounds[1]) / (dop_h - 1)
        gt_u = (gt_position[:, 0] - bounds[0]) / metres_x - crop[0]
        gt_v = (bounds[3] - gt_position[:, 1]) / metres_y - crop[1]
        error = torch.sqrt(((predicted_u[0] - gt_u) * metres_x).square() +
                           ((predicted_v[0] - gt_v) * metres_y).square())
        pose_valid = torch.linalg.det(sat_rotation).abs() > 0.9
        metrics["uav_dop_localization_rmse_m"] = (
            float(error.square().mean().sqrt()) if pose_valid.all() else float("nan"))
    return metrics


def mean_metrics(records):
    keys = records[0]["metrics"]
    result = {}
    for key in keys:
        values = [record["metrics"][key] for record in records
                  if math.isfinite(record["metrics"][key])]
        result[key] = float(np.mean(values)) if values else float("nan")
    return result


@torch.no_grad()
def evaluate(model, loader, encoder, device, config, criterion, crop_log_path, step, output):
    model.eval()
    records = []
    condition_records = {name: [] for name in ("correct", "wrong", "shuffled")}
    matching_stage = config.get("training_stage") in (
        "matching_only", "registration_only", "joint_matching", "joint_satellite_control")
    joint_stage = config.get("training_stage") in ("joint_matching", "joint_satellite_control")
    dataset = loader.dataset.dataset if isinstance(loader.dataset, Subset) else loader.dataset
    wrong_candidates = ([str(dataset.load_dop(path)["dop_path"]) for path in dataset.paths]
                        if matching_stage else [])
    for batch in loader:
        log_crop_record(crop_log_path, batch, "val", step)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                            enabled=device.type == "cuda"):
            prediction = forward(model, batch, encoder, device, config)
            losses = training_loss(prediction, batch, criterion, device, config)
        metrics = {key: float(value) for key, value in losses.items()
                   if key not in ("sequence_scale", "rho_targets", "scale_targets")
                   and value.numel() == 1}
        if not matching_stage or joint_stage:
            metrics.update(geometry_metrics(prediction, batch, losses, device))
        record = {"scene": batch["scene"][0],
                  "sequence": batch["sequence"][0],
                  "frame_ids": batch["frame_ids"][0].tolist(),
                  "metrics": metrics}
        if config.get("recurrent_rho", False):
            record["rho_chunks"] = {
                "predicted": prediction["chunk_rhos"][0].float().tolist(),
                "target": losses["rho_targets"][0].float().tolist(),
                "metric_scale_target": losses["scale_targets"][0].float().tolist(),
                "scale_factor": prediction["chunk_scale_factors"][0].float().tolist(),
            }
        records.append(record)
        if matching_stage:
            condition_records["correct"].append(record)
            for condition in ("wrong", "shuffled"):
                wrong_path = next((path for path in wrong_candidates
                                   if path != batch["satellite_dop_path"][0]), None)
                if condition == "wrong" and wrong_path is None:
                    continue
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                                    enabled=device.type == "cuda"):
                    other = forward(model, batch, encoder, device, config,
                                    condition, wrong_path)
                    other_losses = training_loss(other, batch, criterion, device, config)
                other_metrics = {key: float(value) for key, value in
                                 other_losses.items() if value.numel() == 1
                                 and key not in ("sequence_scale", "rho_targets", "scale_targets")}
                if joint_stage:
                    other_metrics.update(geometry_metrics(other, batch, other_losses, device))
                condition_records[condition].append({
                    **record, "metrics": other_metrics})
    model.train()
    scenes = sorted({record["scene"] for record in records})
    scene_metrics = {scene: mean_metrics([record for record in records
                                         if record["scene"] == scene])
                     for scene in scenes}
    summary = mean_metrics([{"metrics": metrics} for metrics in scene_metrics.values()])
    sequences = sorted({record["sequence"] for record in records})
    by_sequence = {sequence: mean_metrics([record for record in records
                                           if record["sequence"] == sequence])
                   for sequence in sequences}
    validation_dir = output / "val_monnitor"
    validation_dir.mkdir(exist_ok=True)
    by_condition = {name: mean_metrics(items) for name, items in
                    condition_records.items() if items}
    (validation_dir / f"validation_step_{step:04d}.json").write_text(json.dumps({
        "step": step,
        "aggregation": "equal_weight_per_scene",
        "summary": summary,
        "by_scene": scene_metrics,
        "by_sequence": by_sequence,
        "windows": records,
        "by_condition": by_condition,
    }, indent=2))
    if matching_stage:
        csv_path = output / "logs.csv"
        with csv_path.open("a", newline="") as file:
            fields = ["step", "condition", *summary.keys()]
            writer = csv.DictWriter(file, fieldnames=fields)
            if file.tell() == 0:
                writer.writeheader()
            for name, values in by_condition.items():
                writer.writerow({"step": step, "condition": name, **values})
    return summary


def train(config, resume=None, init_checkpoint=None, rho_checkpoint=None):
    seed = int(config["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    output = Path(config["output"])
    output.mkdir(parents=True, exist_ok=True)
    if resume is None and ((output / "best.pt").exists() or
                           (output / "latest.pt").exists()):
        raise FileExistsError(f"Refusing to overwrite existing run directory {output}")
    resume_state = None
    start_step = 0
    previous_elapsed = 0.0
    if resume is not None:
        # Keep the resume checkpoint independent of files replaced during training.
        resume_state = torch.load(resume, map_location="cpu", weights_only=False)
        start_step = int(resume_state["step"])
        if "optimizer" not in resume_state or start_step >= int(config["steps"]):
            raise ValueError("Resume checkpoint must contain optimizer state and precede target steps")
        old_config = resume_state["config"]
        changed = [key for key in old_config if key not in ("steps", "config_path", "output")
                   and old_config[key] != config.get(key)]
        if changed:
            raise ValueError(f"Training settings changed across resume: {changed}")
        previous_summary = output / "summary.json"
        if previous_summary.exists():
            previous_elapsed = float(json.loads(previous_summary.read_text()).get("elapsed_seconds", 0))
    shutil.copy2(config["config_path"], output / "config.yaml")
    shutil.copy2(config["split_file"], output / "split.json")
    split = json.loads(Path(config["split_file"]).read_text())
    train_ds, train_loader = make_loader(
        split["train"], int(config["train_sample_stride"]), tuple(config["image_size"]),
        True, seed, int(config.get("satellite_crop_max_side", 1036)),
        config.get("dop_year"), balance_scenes=True,
        dataset_window_size=int(config.get("dataset_window_size", 24)),
        crop_jitter_patches=int(config.get("train_crop_jitter_patches", 0)))
    val_ds, val_loader = make_loader(
        split["val"], int(config["sample_stride"]), tuple(config["image_size"]),
        False, seed, int(config.get("satellite_crop_max_side", 1036)),
        config.get("dop_year"), int(config["val_windows_per_sequence"]),
        dataset_window_size=int(config.get("dataset_window_size", 24)))
    if resume is None:
        (output / "validation_windows.json").write_text(json.dumps([
            {"sequence": str(val_ds.index[index][0]),
             "scene": val_ds.index[index][0].parent.name,
             "frame_ids": list(val_ds.index[index][1])}
            for index in val_loader.dataset.indices
        ], indent=2))
        (output / "train_sampling.json").write_text(json.dumps({
            "strategy": "equal_scene_then_sequence_then_24_frame_window_with_replacement",
            "window_stride": int(config["train_sample_stride"]),
            "window_count": len(train_ds),
            "sequence_window_counts": {
                str(sequence): sum(path == sequence for path, _ in train_ds.index)
                for sequence in train_ds.paths
            },
        }, indent=2))

    device = torch.device(config["device"])
    initial_state = None
    if init_checkpoint is not None or config.get("init_checkpoint"):
        initial_path = init_checkpoint or Path(config["init_checkpoint"])
        initial = torch.load(initial_path, map_location="cpu", mmap=True, weights_only=False)
        initial_state = initial["model"]
    model, parameters = load_model(
        config, device, initial_state if resume_state is None else resume_state["model"])
    del initial_state
    if rho_checkpoint is not None and resume_state is None:
        rho_state = torch.load(rho_checkpoint, map_location="cpu", mmap=True, weights_only=False)["model"]
        model.recurrent_rho_head.load_state_dict({
            key.removeprefix("recurrent_rho_head."): value
            for key, value in rho_state.items() if key.startswith("recurrent_rho_head.")}, strict=True)
    encoder_device = torch.device(config.get("satellite_encoder_device", str(device)))
    encoder = SatelliteEncoder(pretrained=True).to(encoder_device).eval()
    criterion = LoGeRLoss(
        lambda_global=float(config["lambda_global"]),
        lambda_rotation=float(config["lambda_rotation"]),
        lambda_translation=float(config["lambda_translation"]),
        lambda_uav_normal=float(config.get("lambda_uav_normal", 0.0)),
        uav_normal_sample_step=int(config.get("uav_normal_sample_step", 2)),
        uav_normal_depth_edge_threshold=float(
            config.get("uav_normal_depth_edge_threshold", 0.1)),
    )
    optimizer = torch.optim.AdamW(optimizer_groups(model, config),
                                  weight_decay=float(config["weight_decay"]), foreach=False)
    if resume_state is not None:
        optimizer.load_state_dict(resume_state["optimizer"])
        del resume_state
    writer = SummaryWriter(output / "tensorboard")
    selection_metric = config.get("selection_metric", "total")
    crop_log_path = output / "crop_records.jsonl"
    if resume is None:
        initial_val = evaluate(model, val_loader, encoder, device, config, criterion,
                               crop_log_path, 0, output)
        best = float(initial_val[selection_metric])
        initial = {"model": model.state_dict(), "step": 0,
                   "val": initial_val, "config": config}
        torch.save(initial, output / "best.pt")
        print(f"Training {config['variant']}: {len(train_loader)} train windows, "
              f"{len(val_loader)} validation windows, {config['steps']} steps; "
              f"initial_val={best:.6f}",
              flush=True)
    else:
        best_path = output / "best.pt" if (output / "best.pt").exists() else resume.parent / "best.pt"
        best_state = torch.load(best_path, map_location="cpu", mmap=True,
                                weights_only=False)
        best = float(best_state["val"][selection_metric])
        del best_state
        initial_val = (json.loads((output / "summary.json").read_text())["initial_val"]
                       if (output / "summary.json").exists() else None)
        print(f"Resumed {config['variant']} from step {start_step} to {config['steps']}; "
              f"best_val={best:.6f}", flush=True)

    iterator = iter(train_loader)
    started = time.time()
    for step in range(start_step + 1, int(config["steps"]) + 1):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(train_loader)
            batch = next(iterator)
        log_crop_record(crop_log_path, batch, "train", step)
        optimizer.zero_grad(set_to_none=True)
        with torch.autograd.graph.save_on_cpu(pin_memory=True), torch.autocast(
                device_type=device.type, dtype=torch.bfloat16,
                enabled=device.type == "cuda"):
            prediction = forward(model, batch, encoder, device, config)
            losses = training_loss(prediction, batch, criterion, device, config, step)
        if not torch.isfinite(losses["total"]):
            raise RuntimeError(f"Non-finite training loss at step {step}")
        losses["total"].backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0)
        optimizer.step()
        if config.get("training_stage") in ("matching_only", "registration_only"):
            for key, value in losses.items():
                writer.add_scalar(f"train/{key}", value.detach(), step)
        else:
            for key in ("total", "local", "pose", "global", "uav_normal"):
                writer.add_scalar(f"train/{key}", losses[key].detach(), step)
            for key in ("satellite", "satellite_geo", "satellite_normal",
                        "satellite_confidence", "satellite_valid_fraction", "rho",
                        "satellite_point_rmse_m", "satellite_depth_rmse_m",
                        "satellite_pose", "satellite_pose_translation_m"):
                writer.add_scalar(f"train/{key}", losses[key].detach(), step)
            if config.get("training_stage") in ("joint_matching", "joint_satellite_control"):
                for key in ("l_match", "l_register", "registration_valid_fraction",
                            "registration_skip_rate", "match_recall_5m", "match_recall_10m",
                            "match_epe_m", "no_match_rate", "dop_xy_rmse_m",
                            "register_weight_factor"):
                    writer.add_scalar(f"train/{key}", losses[key].detach(), step)
        if config.get("recurrent_rho", False):
            for key in ("recurrent_rho_loss", "metric_depth_loss",
                        "metric_translation_loss", "overlap_rho_loss",
                        "relative_scale_error", "metric_depth_rmse",
                        "relative_rho_loss", "delta_saturation"):
                writer.add_scalar(f"train/{key}", losses[key].detach(), step)
        writer.add_scalar("train/grad_norm", grad_norm, step)
        if (step % 10 == 0 or step == start_step + 1) and config.get("training_stage") in ("matching_only", "registration_only"):
            print(f"step={step}/{config['steps']} total={float(losses['total']):.5f} "
                  f"grad={float(grad_norm):.2f}", flush=True)
        elif step % 10 == 0 or step == start_step + 1:
            print(f"step={step}/{config['steps']} "
                  f"total={float(losses['total']):.5f} "
                  f"local={float(losses['local']):.5f} "
                  f"pose={float(losses['pose']):.5f} "
                  f"global={float(losses['global']):.5f} "
                  f"sat={float(losses['satellite']):.5f} "
                  f"sat_pose={float(losses['satellite_pose']):.5f} "
                  f"rho={float(losses['rho']):.6f} "
                  f"sat_depth_rmse_m={float(losses['satellite_depth_rmse_m']):.2f} "
                  f"grad={float(grad_norm):.2f}", flush=True)
        if device.type == "cuda":
            writer.add_scalar("train/gpu_peak_gb",
                              torch.cuda.max_memory_allocated(device) / 1024**3, step)

        if step % int(config["validate_every"]) == 0 or step == int(config["steps"]):
            val = evaluate(model, val_loader, encoder, device, config, criterion,
                           crop_log_path, step, output)
            for key, value in val.items():
                writer.add_scalar(f"val/{key}", value, step)
            state = {"model": model.state_dict(),
                     "optimizer": optimizer.state_dict(), "step": step,
                     "val": val, "config": config}
            latest_tmp = output / "latest.pt.tmp"
            torch.save(state, latest_tmp)
            latest_tmp.replace(output / "latest.pt")
            if val[selection_metric] < best:
                best = val[selection_metric]
                best_tmp = output / "best.pt.tmp"
                shutil.copy2(output / "latest.pt", best_tmp)
                best_tmp.replace(output / "best.pt")
            print(f"{config['variant']} step={step}/{config['steps']} "
                  f"train={float(losses['total']):.5f} val={val['total']:.5f} "
                  f"grad={float(grad_norm):.4g}", flush=True)
            model.train()

    summary = {"variant": config["variant"], "initial_val": initial_val,
               "selection_metric": selection_metric, "best_val_loss": best,
               "steps": int(config["steps"]),
               "elapsed_seconds": previous_elapsed + time.time() - started,
               "base_checkpoint": config["loger_checkpoint"]}
    (output / "summary.json").write_text(json.dumps(summary, indent=2))
    writer.close()
    train_ds.close()
    val_ds.close()
    print(f"Finished Alternating {config['variant']}: {summary}", flush=True)


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--resume", type=Path,
                        help="Resume model and AdamW state from a saved checkpoint")
    parser.add_argument("--init-checkpoint", type=Path,
                        help="Initialize model weights without resuming the optimizer")
    parser.add_argument("--rho-checkpoint", type=Path,
                        help="Load only Recurrent Rho Head weights for joint training")
    args = parser.parse_args()
    path = Path(args.config)
    config = yaml.safe_load(path.read_text())
    config["config_path"] = str(path)
    train(config, resume=args.resume, init_checkpoint=args.init_checkpoint,
          rho_checkpoint=args.rho_checkpoint)


if __name__ == "__main__":
    main()
