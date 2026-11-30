"""Train one alternating UAV/satellite global attention."""

from __future__ import annotations

import json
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
                windows_per_sequence=None, balance_scenes=False):
    dataset = MovingDroneDataset(
        sequence_paths=paths, output="training", mode="window", window_size=24,
        stride=stride, frame_step=1, image_size=size,
        satellite_crop_max_side=crop_max_side, dop_year=dop_year)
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
        decoder_gradient_checkpointing=True,
        ttt_gradient_checkpointing=True,
    )
    model = Pi3(**model_config)
    if resumed_weights is None:
        checkpoint = torch.load(config["loger_checkpoint"], map_location="cpu", weights_only=True)
        state = checkpoint.get("model_state_dict", checkpoint.get("state_dict", checkpoint))
        model.load_state_dict(state, strict=True)
    else:
        model.load_state_dict(resumed_weights, strict=True)
    model.uav_encoder.requires_grad_(False)
    model.to(device).train()
    return model, [p for p in model.parameters() if p.requires_grad]


def forward(model, batch, encoder, device, config):
    crop_box = tuple(int(v) for v in batch["satellite_crop_box"][0])
    encoder_device = next(encoder.parameters()).device
    with torch.autocast(device_type=encoder_device.type, dtype=torch.bfloat16,
                        enabled=encoder_device.type == "cuda"):
        encoded = encoder.encode_path(
            batch["satellite_dop_path"][0], encoder_device, crop_box)
    return model(
        batch["rgb"].to(device, non_blocking=True),
        satellite_features=encoded["features"].to(device, non_blocking=True),
        satellite_coords=encoded["coords"].to(device, non_blocking=True),
        satellite_grid_size=encoded["grid_size"],
        window_size=int(config["window_size"]),
        overlap_size=int(config["overlap_size"]),
        num_iterations=1,
        no_detach=True,
    )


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
    return losses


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
        in_satellite = torch.linalg.inv(satellite["pose"].float())[:, None] @ uav_relative
        rho = satellite["rho"].float()[:, None]
        predicted_u = in_satellite[..., 0, 3] / rho + (crop[2] - crop[0]) / 2 - .5
        predicted_v = in_satellite[..., 1, 3] / rho + (crop[3] - crop[1]) / 2 - .5
        gt_position = batch["absolute_poses"][0, :, :3, 3].to(device).float()
        metres_x = (bounds[2] - bounds[0]) / (dop_w - 1)
        metres_y = (bounds[3] - bounds[1]) / (dop_h - 1)
        gt_u = (gt_position[:, 0] - bounds[0]) / metres_x - crop[0]
        gt_v = (bounds[3] - gt_position[:, 1]) / metres_y - crop[1]
        error = torch.sqrt(((predicted_u[0] - gt_u) * metres_x).square() +
                           ((predicted_v[0] - gt_v) * metres_y).square())
        metrics["uav_dop_localization_rmse_m"] = float(error.square().mean().sqrt())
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
    for batch in loader:
        log_crop_record(crop_log_path, batch, "val", step)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                            enabled=device.type == "cuda"):
            prediction = forward(model, batch, encoder, device, config)
            losses = joint_batch_loss(prediction, batch, criterion, device, config)
        metrics = {key: float(value) for key, value in losses.items()
                   if key != "sequence_scale" and value.numel() == 1}
        metrics.update(geometry_metrics(prediction, batch, losses, device))
        records.append({"scene": batch["scene"][0],
                        "sequence": batch["sequence"][0],
                        "frame_ids": batch["frame_ids"][0].tolist(),
                        "metrics": metrics})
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
    (validation_dir / f"validation_step_{step:04d}.json").write_text(json.dumps({
        "step": step,
        "aggregation": "equal_weight_per_scene",
        "summary": summary,
        "by_scene": scene_metrics,
        "by_sequence": by_sequence,
        "windows": records,
    }, indent=2))
    return summary


def train(config, resume=None):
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
        changed = [key for key in old_config if key not in ("steps", "config_path")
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
        config.get("dop_year"), balance_scenes=True)
    val_ds, val_loader = make_loader(
        split["val"], int(config["sample_stride"]), tuple(config["image_size"]),
        False, seed, int(config.get("satellite_crop_max_side", 1036)),
        config.get("dop_year"), int(config["val_windows_per_sequence"]))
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
    model, parameters = load_model(
        config, device, None if resume_state is None else resume_state["model"])
    encoder_device = torch.device(config.get("satellite_encoder_device", str(device)))
    encoder = SatelliteEncoder(pretrained=True).to(encoder_device).eval()
    criterion = LoGeRLoss(float(config["lambda_global"]),
                          float(config["lambda_rotation"]),
                          float(config["lambda_translation"]))
    satellite_prefixes = ("alternating_satellite.", "satellite_fusion.",
                          "satellite_feature_injection.", "satellite_geometry_head.")
    loger_parameters = [param for name, param in model.named_parameters()
                        if param.requires_grad and not name.startswith(satellite_prefixes)]
    satellite_parameters = [param for name, param in model.named_parameters()
                            if param.requires_grad and name.startswith(satellite_prefixes)]
    optimizer = torch.optim.AdamW([
        {"params": loger_parameters, "lr": float(config["learning_rate"])},
        {"params": satellite_parameters, "lr": float(config["satellite_learning_rate"])},
    ], weight_decay=float(config["weight_decay"]), foreach=False)
    if resume_state is not None:
        optimizer.load_state_dict(resume_state["optimizer"])
        del resume_state
    writer = SummaryWriter(output / "tensorboard")
    crop_log_path = output / "crop_records.jsonl"
    if resume is None:
        initial_val = evaluate(model, val_loader, encoder, device, config, criterion,
                               crop_log_path, 0, output)
        best = float(initial_val["total"])
        initial = {"model": model.state_dict(), "step": 0,
                   "val": initial_val, "config": config}
        torch.save(initial, output / "best.pt")
        print(f"Training {config['variant']}: {len(train_loader)} train windows, "
              f"{len(val_loader)} validation windows, {config['steps']} steps; "
              f"initial_val={best:.6f}",
              flush=True)
    else:
        best_state = torch.load(output / "best.pt", map_location="cpu", mmap=True,
                                weights_only=False)
        best = float(best_state["val"]["total"])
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
            losses = joint_batch_loss(prediction, batch, criterion, device, config)
        if not torch.isfinite(losses["total"]):
            raise RuntimeError(f"Non-finite training loss at step {step}")
        losses["total"].backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0)
        optimizer.step()
        for key in ("total", "local", "pose", "global"):
            writer.add_scalar(f"train/{key}", losses[key].detach(), step)
        for key in ("satellite", "satellite_geo", "satellite_normal",
                    "satellite_confidence", "satellite_valid_fraction", "rho",
                    "satellite_point_rmse_m", "satellite_depth_rmse_m",
                    "satellite_pose", "satellite_pose_translation_m"):
            writer.add_scalar(f"train/{key}", losses[key].detach(), step)
        writer.add_scalar("train/grad_norm", grad_norm, step)
        if step % 10 == 0 or step == start_step + 1:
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
            if val["total"] < best:
                best = val["total"]
                best_tmp = output / "best.pt.tmp"
                shutil.copy2(output / "latest.pt", best_tmp)
                best_tmp.replace(output / "best.pt")
            print(f"{config['variant']} step={step}/{config['steps']} "
                  f"train={float(losses['total']):.5f} val={val['total']:.5f} "
                  f"local={val['local']:.5f} pose={val['pose']:.5f} "
                  f"grad={float(grad_norm):.4g} "
                  f"peak={torch.cuda.max_memory_allocated(device)/1024**3:.2f}GB",
                  flush=True)
            model.train()

    summary = {"variant": config["variant"], "initial_val": initial_val,
               "best_val_loss": best, "steps": int(config["steps"]),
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
    args = parser.parse_args()
    path = Path(args.config)
    config = yaml.safe_load(path.read_text())
    config["config_path"] = str(path)
    train(config, resume=args.resume)


if __name__ == "__main__":
    main()
