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
    first_camera_rotation = poses[0, :3, :3] @ gt_poses[0, :3, :3].T
    cloud_depth_aligned = (depth_scale * (cloud - poses[0, :3, 3]) @
                           first_camera_rotation + gt_poses[0, :3, 3])
    cloud = scale * cloud @ rotation + offset
    se3, se3_rmse, _, _, _ = align_trajectory(poses[:, :3, 3], gt, fit_scale=False)
    return {"cloud": cloud, "cloud_depth_aligned": cloud_depth_aligned,
            "colors": colors, "gt": gt,
            "sim3": sim3, "se3": se3,
            "sim3_rmse": sim3_rmse, "se3_rmse": se3_rmse,
            "sim3_scale": scale, "depth_scale": depth_scale}


def predict(model_config, checkpoint_path, images, device, satellite=None,
            crop_path=None, crop_box=None):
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
                           num_iterations=1)
        else:
            encoder = SatelliteEncoder(pretrained=True).to(device).eval()
            encoded = encoder.encode_path(crop_path, device, crop_box)
            output = model(images.to(device),
                           satellite_features=encoded["features"],
                           satellite_coords=encoded["coords"],
                           satellite_grid_size=encoded["grid_size"],
                           window_size=6, overlap_size=2, num_iterations=1)
            output.pop("satellite_geometry", None)
            del encoder
    del model
    torch.cuda.empty_cache()
    return output, checkpoint_step


def draw(output, image, extent, satellite, baseline, year, point_stride,
         checkpoint_step, frame_count, reference_style=False):
    output.parent.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(1, 2, figsize=(18, 8), sharex=True, sharey=True,
                                constrained_layout=True)
    trajectories = np.concatenate((satellite["gt"], satellite["sim3"],
                                   baseline["sim3"]))
    x0 = min(extent[0], trajectories[:, 0].min())
    x1 = max(extent[1], trajectories[:, 0].max())
    y0 = min(extent[2], trajectories[:, 1].min())
    y1 = max(extent[3], trajectories[:, 1].max())
    padding = max(x1 - x0, y1 - y0) * 0.04
    for axis, name, result in zip(axes,
                                   (f"Satellite-guided LoGeR · step {checkpoint_step}",
                                    "Original LoGeR"),
                                   (satellite, baseline)):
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
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--sequence", type=Path, required=True)
    parser.add_argument("--start-frame", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--point-stride", type=int, default=2)
    parser.add_argument("--num-frames", type=int, default=24)
    parser.add_argument("--device", default="cuda:0")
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
        satellite=True, crop_path=sample["satellite_dop_path"], crop_box=box)
    satellite = reconstruct(satellite_prediction, sample, gt_poses, args.point_stride)
    del satellite_prediction
    baseline_prediction, _ = predict(Path(config["model_config"]),
                                     args.baseline_checkpoint, images, device)
    baseline = reconstruct(baseline_prediction, sample, gt_poses, args.point_stride)
    del baseline_prediction
    draw(args.output, image, extent, satellite, baseline,
         sample["satellite_dop_year"], args.point_stride, checkpoint_step,
         len(ids))
    draw(args.output.with_name("reference_style.png"), image, extent,
         satellite, baseline, sample["satellite_dop_year"], args.point_stride,
         checkpoint_step, len(ids), reference_style=True)
    metrics = {
        "checkpoint_step": checkpoint_step,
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
    (args.output.parent / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"Saved {args.output}; points={len(satellite['cloud'])},"
          f"{len(baseline['cloud'])}; Sim(3) ATE={satellite['sim3_rmse']:.2f},"
          f"{baseline['sim3_rmse']:.2f} m; SE(3) ATE={satellite['se3_rmse']:.2f},"
          f"{baseline['se3_rmse']:.2f} m", flush=True)


if __name__ == "__main__":
    main()
