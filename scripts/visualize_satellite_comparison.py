"""Render one top-down DOP/RGB-point-cloud comparison with camera tracks."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
import yaml

from loger.datasets import MovingDroneDataset
from loger.models.pi3 import Pi3
from loger.models.satellite_encoder import SatelliteEncoder
from train.loss import estimate_scale
def align_trajectory(source, target, fit_scale):
    source_mean, target_mean = source.mean(0), target.mean(0)
    centered_source = source - source_mean
    centered_target = target - target_mean
    u, singular, vh = np.linalg.svd(centered_source.T @ centered_target)
    diagonal = np.ones(3)
    diagonal[-1] = np.linalg.det(u @ vh)
    rotation = u @ np.diag(diagonal) @ vh
    scale = (np.dot(singular, diagonal) / np.sum(centered_source ** 2)
             if fit_scale else 1.0)
    aligned = scale * source @ rotation + target_mean - scale * source_mean @ rotation
    error = float(np.sqrt(np.mean(np.sum((aligned - target) ** 2, axis=1))))
    offset = target_mean - scale * source_mean @ rotation
    return aligned, error, scale, rotation, offset


def apply_first_rotation_alignment(points, alignment):
    return alignment["scale"] * points @ alignment["rotation"].T + alignment["translation"]


def align_trajectory_first_rotation_sim3(predicted_camera_poses, gt_camera_poses,
                                          fit_yaw=True):
    """Anchor the first camera rotation, then fit horizontal scale and optional yaw."""
    predicted = np.asarray(predicted_camera_poses, dtype=np.float64)
    target = np.asarray(gt_camera_poses, dtype=np.float64)
    anchor = target[0, :3, :3] @ predicted[0, :3, :3].T
    source_xy = ((predicted[:, :3, 3] - predicted[0, :3, 3]) @ anchor.T)[:, :2]
    target_xy = (target[:, :3, 3] - target[0, :3, 3])[:, :2]
    dot = np.sum(source_xy * target_xy)
    cross = np.sum(source_xy[:, 0] * target_xy[:, 1] -
                   source_xy[:, 1] * target_xy[:, 0])
    denominator = np.sum(source_xy ** 2)
    if denominator <= 1e-12:
        yaw_delta, scale = 0.0, 1.0
    elif fit_yaw:
        yaw_delta = float(np.arctan2(cross, dot))
        scale = float(max(np.hypot(dot, cross) / denominator, 1e-12))
    else:
        yaw_delta = 0.0
        scale = float(max(dot / denominator, 1e-12))
    cosine, sine = np.cos(yaw_delta), np.sin(yaw_delta)
    yaw_rotation = np.array([[cosine, -sine, 0.0],
                             [sine, cosine, 0.0],
                             [0.0, 0.0, 1.0]])
    rotation = yaw_rotation @ anchor
    translation = target[0, :3, 3] - scale * rotation @ predicted[0, :3, 3]
    alignment = {"scale": scale, "rotation": rotation,
                 "translation": translation, "yaw_delta": yaw_delta}
    aligned_poses = predicted.copy()
    aligned_poses[:, :3, :3] = rotation @ predicted[:, :3, :3]
    aligned_poses[:, :3, 3] = apply_first_rotation_alignment(
        predicted[:, :3, 3], alignment)
    alignment["aligned_poses"] = aligned_poses
    alignment["xy_rmse"] = float(np.sqrt(np.mean(np.sum(
        (aligned_poses[:, :2, 3] - target[:, :2, 3]) ** 2, axis=1))))
    return alignment


def reconstruct(prediction, sample, gt_poses, point_stride=2):
    poses = prediction["camera_poses"][0].float().cpu().numpy().astype(np.float64)
    points = prediction["local_points"][0].float().cpu().numpy()
    depth = sample["depth"].numpy()
    height, width = depth.shape[-2:]
    yy, xx = np.meshgrid(np.arange(0, height, 6), np.arange(0, width, 6), indexing="ij")
    pixels = np.stack((xx, yy, np.ones_like(xx)), axis=-1).astype(np.float32)
    rays = pixels @ np.linalg.inv(sample["K"][0].numpy()).T
    target_points = rays[None] * depth[:, ::6, ::6, None]
    sparse_points = points[:, ::6, ::6]
    valid_depth = (depth[:, ::6, ::6] > 0) & np.isfinite(sparse_points).all(-1)
    depth_scale = float(estimate_scale(
        torch.from_numpy(sparse_points)[None],
        torch.from_numpy(target_points)[None],
        torch.from_numpy(valid_depth)[None])[0])
    points = points[:, ::point_stride, ::point_stride]
    colors = sample["rgb"].permute(0, 2, 3, 1).numpy()[:, ::point_stride,
                                                         ::point_stride]
    cloud = np.einsum("fij,fhwj->fhwi", poses[:, :3, :3], points)
    cloud += poses[:, None, None, :3, 3]
    keep = np.isfinite(cloud).all(-1) & (points[..., 2] > 0)
    cloud, colors = cloud[keep], colors[keep]
    gt = gt_poses[:, :3, 3]
    sim3, sim3_rmse, scale, rotation, offset = align_trajectory(
        poses[:, :3, 3], gt, fit_scale=True)
    anchored = align_trajectory_first_rotation_sim3(poses, gt_poses)
    fixed = align_trajectory_first_rotation_sim3(poses, gt_poses, fit_yaw=False)
    cloud_first_rotation_sim3 = apply_first_rotation_alignment(cloud, anchored)
    cloud_first_rotation_fixed_scale = apply_first_rotation_alignment(cloud, fixed)
    first_camera_rotation = poses[0, :3, :3] @ gt_poses[0, :3, :3].T
    cloud_depth_aligned = (depth_scale * (cloud - poses[0, :3, 3]) @
                           first_camera_rotation + gt_poses[0, :3, 3])
    cloud = scale * cloud @ rotation + offset
    se3, se3_rmse, _, _, _ = align_trajectory(poses[:, :3, 3], gt, fit_scale=False)
    return {"cloud": cloud, "cloud_depth_aligned": cloud_depth_aligned,
            "cloud_first_rotation_sim3": cloud_first_rotation_sim3,
            "cloud_first_rotation_fixed_scale": cloud_first_rotation_fixed_scale,
            "colors": colors, "gt": gt,
            "sim3": sim3, "se3": se3,
            "first_rotation_sim3": anchored["aligned_poses"][:, :3, 3],
            "first_rotation_fixed_scale": fixed["aligned_poses"][:, :3, 3],
            "first_rotation_sim3_xy_rmse": anchored["xy_rmse"],
            "first_rotation_fixed_scale_xy_rmse": fixed["xy_rmse"],
            "first_rotation_sim3_scale": anchored["scale"],
            "first_rotation_fixed_scale_scale": fixed["scale"],
            "first_rotation_sim3_yaw_delta_deg": np.degrees(anchored["yaw_delta"]),
            "sim3_rmse": sim3_rmse, "se3_rmse": se3_rmse,
            "sim3_scale": scale, "depth_scale": depth_scale}


def predict(model_config, checkpoint_path, images, device, satellite=None,
            crop_path=None, crop_box=None, merge_mode="concat"):
    kwargs = yaml.safe_load(model_config.read_text())["model"]
    kwargs.pop("se3", None)
    if satellite is not None:
        kwargs.update(alternating_satellite=True, satellite_injection=True,
                      satellite_geometry=True)
    model = Pi3(**kwargs)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", mmap=True,
                            weights_only=False)
    checkpoint_step = checkpoint.get("step")
    state = checkpoint.get("model", checkpoint.get("model_state_dict", checkpoint))
    model.load_state_dict(state, strict=True)
    del state, checkpoint
    model.to(device).eval()
    with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        if satellite is None:
            output = model(images.to(device), window_size=6, overlap_size=2,
                           num_iterations=1, se3=merge_mode == "se3")
        else:
            encoder = SatelliteEncoder(pretrained=True).to(device).eval()
            encoded = encoder.encode_path(crop_path, device, crop_box)
            del encoder
            torch.cuda.empty_cache()
            output = model(images.to(device),
                           satellite_features=encoded["features"],
                           satellite_coords=encoded["coords"],
                           satellite_grid_size=encoded["grid_size"],
                           window_size=6, overlap_size=2, num_iterations=1,
                           se3=merge_mode == "se3")
            output.pop("satellite_geometry", None)
    del model
    torch.cuda.empty_cache()
    return output, checkpoint_step


def draw(output, image, extent, satellite, baseline, year, point_stride,
         checkpoint_step, frame_count, reference_style=False, loger=None):
    output.parent.mkdir(parents=True, exist_ok=True)
    models = [(f"Satellite LoGeR · step {checkpoint_step}", satellite),
              ("LoGeR*", baseline)]
    if loger is not None:
        models.append(("LoGeR", loger))
    figure, axes = plt.subplots(1, len(models), figsize=(9 * len(models), 8),
                                sharex=True, sharey=True,
                                constrained_layout=True)
    trajectories = np.concatenate([satellite["gt"]] +
                                  [result["sim3"] for _, result in models])
    x0 = min(extent[0], trajectories[:, 0].min())
    x1 = max(extent[1], trajectories[:, 0].max())
    y0 = min(extent[2], trajectories[:, 1].min())
    y1 = max(extent[3], trajectories[:, 1].max())
    padding = max(x1 - x0, y1 - y0) * 0.04
    for axis, (name, result) in zip(axes, models):
        axis.imshow(image, extent=extent, alpha=0.42, zorder=0)
        colors = np.clip((result["colors"] - 0.5) * 1.35 + 0.5, 0, 1)
        cloud = result["cloud_depth_aligned"] if reference_style else result["cloud"]
        axis.scatter(cloud[:, 0], cloud[:, 1],
                     c=colors, s=2.4, alpha=0.78, linewidths=0,
                     rasterized=True, zorder=1)
        for key, label, color, style in (
                ("gt", "GT", "#111827", "-"),
                ("sim3", f"Sim(3) ATE {result['sim3_rmse']:.2f} m", "#ec008c", "-")):
            track = result[key]
            axis.plot(track[:, 0], track[:, 1], style, color=color,
                      linewidth=2.6, label=label, zorder=3)
        axis.set(xlim=(x0 - padding, x1 + padding),
                 ylim=(y0 - padding, y1 + padding),
                 xlabel="DOP local X (m)", ylabel="DOP local Y (m)", title=name)
        axis.set_aspect("equal", adjustable="box")
        axis.legend(loc="lower right", facecolor="white", framealpha=0.94)
        axis.grid(alpha=0.16)
    alignment_note = (
        "Tracks: one full-sequence Sim(3) fit; clouds: independent GT-depth scale "
        "and first-camera alignment (reference style)" if reference_style else
        "One full-sequence Sim(3) fit; each model's track and cloud use the same transform")
    figure.suptitle(f"Same {frame_count} consecutive UAV frames · {year} DOP at 42% opacity · "
                    f"RGB point cloud (every {point_stride} pixels)\n"
                    + alignment_note, fontsize=13)
    figure.savefig(output, dpi=180, bbox_inches="tight", pad_inches=0.2)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--satellite-checkpoint", type=Path, required=True)
    parser.add_argument("--baseline-checkpoint", type=Path, required=True)
    parser.add_argument("--loger-checkpoint", type=Path)
    parser.add_argument("--loger-config", type=Path,
                        default=Path("ckpts/LoGeR/original_config.yaml"))
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--sequence", type=Path, required=True)
    parser.add_argument("--start-frame", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--point-stride", type=int, default=2)
    parser.add_argument("--num-frames", type=int, default=24)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--merge-mode", choices=("concat", "se3"), default="concat")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    dataset = MovingDroneDataset(
        sequence_paths=[args.sequence], output="training", mode="window",
        window_size=args.num_frames, stride=1, frame_step=1,
        image_size=tuple(config["image_size"]), dop_year=config.get("dop_year"),
        satellite_crop_max_side=config["satellite_crop_max_side"])
    sample_index = next(i for i, (_, ids) in enumerate(dataset.index)
                        if ids[0] == args.start_frame)
    sample = dataset[sample_index]
    ids = sample["frame_ids"].tolist()
    gt_poses = np.stack([dataset.load_poses(args.sequence)[frame_id][0]
                         for frame_id in ids]).astype(np.float64)
    with Image.open(sample["satellite_dop_path"]) as source:
        full_width, full_height = source.size
        box = sample["satellite_crop_box"].tolist()
        image = np.asarray(source.crop(tuple(box)).convert("RGB"))
    bounds = sample["satellite_dop_bounds"].tolist()
    left, top, right, bottom = box
    extent = (bounds[0] + left * (bounds[2] - bounds[0]) / (full_width - 1),
              bounds[0] + right * (bounds[2] - bounds[0]) / (full_width - 1),
              bounds[3] - bottom * (bounds[3] - bounds[1]) / (full_height - 1),
              bounds[3] - top * (bounds[3] - bounds[1]) / (full_height - 1))
    dataset.close()
    device = torch.device(args.device)
    images = sample["rgb"].unsqueeze(0)
    satellite_prediction, checkpoint_step = predict(
        Path(config["model_config"]), args.satellite_checkpoint, images, device,
        satellite=True, crop_path=sample["satellite_dop_path"], crop_box=box,
        merge_mode=args.merge_mode)
    satellite = reconstruct(satellite_prediction, sample, gt_poses, args.point_stride)
    del satellite_prediction
    baseline_prediction, _ = predict(Path(config["model_config"]),
                                     args.baseline_checkpoint, images, device,
                                     merge_mode=args.merge_mode)
    baseline = reconstruct(baseline_prediction, sample, gt_poses, args.point_stride)
    del baseline_prediction
    loger = None
    if args.loger_checkpoint is not None:
        loger_prediction, _ = predict(args.loger_config, args.loger_checkpoint,
                                      images, device, merge_mode=args.merge_mode)
        loger = reconstruct(loger_prediction, sample, gt_poses, args.point_stride)
        del loger_prediction
    draw(args.output, image, extent, satellite, baseline,
         sample["satellite_dop_year"], args.point_stride, checkpoint_step,
         len(ids), loger=loger)
    draw(args.output.with_name("reference_style.png"), image, extent,
         satellite, baseline, sample["satellite_dop_year"], args.point_stride,
         checkpoint_step, len(ids), reference_style=True, loger=loger)
    metrics = {
        "checkpoint_step": checkpoint_step,
        "merge_mode": args.merge_mode,
        "satellite_checkpoint": str(args.satellite_checkpoint),
        "baseline_checkpoint": str(args.baseline_checkpoint),
        "sequence": str(args.sequence),
        "frame_ids": ids,
        "dop_year": sample["satellite_dop_year"],
        "dop_crop_box_xyxy": box,
        "satellite_sim3_ate_rmse_m": satellite["sim3_rmse"],
        "satellite_se3_ate_rmse_m": satellite["se3_rmse"],
        "original_loger_sim3_ate_rmse_m": baseline["sim3_rmse"],
        "original_loger_se3_ate_rmse_m": baseline["se3_rmse"],
        "satellite_point_count": len(satellite["cloud"]),
        "original_loger_point_count": len(baseline["cloud"]),
        "point_stride_pixels": args.point_stride,
        "satellite_sim3_scale": satellite["sim3_scale"],
        "original_loger_sim3_scale": baseline["sim3_scale"],
        "satellite_gt_depth_scale": satellite["depth_scale"],
        "original_loger_gt_depth_scale": baseline["depth_scale"],
        "alignment": "sim3_comparison uses one GT-camera-center Sim(3) fit over the full sequence per model for both track and cloud; reference_style uses the same Sim(3) track but independently GT-depth-scaled point cloud",
    }
    if loger is not None:
        metrics["loger_checkpoint"] = str(args.loger_checkpoint)
        metrics["loger_sim3_ate_rmse_m"] = loger["sim3_rmse"]
        metrics["loger_se3_ate_rmse_m"] = loger["se3_rmse"]
        metrics["loger_sim3_scale"] = loger["sim3_scale"]
        metrics["loger_gt_depth_scale"] = loger["depth_scale"]
        metrics["loger_point_count"] = len(loger["cloud"])
    (args.output.parent / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"Saved {args.output}; points={len(satellite['cloud'])},"
          f"{len(baseline['cloud'])}; Sim(3) ATE={satellite['sim3_rmse']:.2f},"
          f"{baseline['sim3_rmse']:.2f} m; SE(3) ATE={satellite['se3_rmse']:.2f},"
          f"{baseline['se3_rmse']:.2f} m", flush=True)


if __name__ == "__main__":
    main()
