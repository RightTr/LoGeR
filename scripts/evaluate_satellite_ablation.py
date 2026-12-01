"""Evaluate correct, unrelated, and complete-token-shuffled DOPs on fixed windows."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import yaml
from torch.utils.data import DataLoader, Subset

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from loger.datasets import MovingDroneDataset
from loger.models.pi3 import Pi3
from loger.models.satellite_encoder import SatelliteEncoder
from train.loss import LoGeRLoss
from train.train_alternating_satellite import joint_batch_loss, geometry_metrics, mean_metrics
from train.satellite_geometry import project_uav_to_satellite
from scripts.visualize_satellite_comparison import align_trajectory, reconstruct, predict


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/alternating_satellite.yaml"))
    parser.add_argument("--windows", type=Path)
    parser.add_argument("--sequence", type=Path)
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--num-frames", type=int, default=120)
    parser.add_argument("--point-stride", type=int, default=8)
    parser.add_argument("--dop-display-scale", type=float, default=1.0,
                        help="Expand only the displayed DOP underlay; model input crop is unchanged")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--wrong-dop", type=Path, default=Path(
        "/mnt/Data/RIght/MovingDrone_Tiles/airport10/tile04/dop.jpg"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--include-baselines", action="store_true")
    parser.add_argument("--visualize-windows", type=Path)
    parser.add_argument("--resume", action="store_true",
                        help="Skip windows with all three condition records already saved")
    parser.add_argument("--visualize-only", action="store_true",
                        help="Render selected windows without replacing saved ablation metrics")
    parser.add_argument("--permutation-offset", type=int, default=0,
                        help="Original window index offset when evaluating a subset")
    return parser.parse_args()


def donor_crop(path, height, width):
    with Image.open(path) as image:
        full_width, full_height = image.size
    if width > full_width or height > full_height:
        raise ValueError("Unrelated DOP is smaller than the requested crop")
    left = (full_width - width) // 2
    top = (full_height - height) // 2
    return left, top, left + width, top + height


def aggregate(records):
    results = {}
    for condition in ("correct", "wrong", "shuffled"):
        subset = [record for record in records if record["condition"] == condition]
        by_scene = {scene: mean_metrics([r for r in subset if r["scene"] == scene])
                    for scene in sorted({r["scene"] for r in subset})}
        results[condition] = {
            "window_mean": mean_metrics(subset),
            "scene_balanced_mean": mean_metrics(
                [{"metrics": metrics} for metrics in by_scene.values()]),
            "by_scene": by_scene,
        }
    differences = {}
    for comparator in ("wrong", "shuffled"):
        by_key = {(r["sequence"], tuple(r["frame_ids"]), r["condition"]): r
                  for r in records}
        pairs = []
        for r in records:
            if r["condition"] != "correct":
                continue
            other = by_key.get((r["sequence"], tuple(r["frame_ids"]), comparator))
            if other is None:
                continue
            pairs.append({"scene": r["scene"], "metrics": {
                key: r["metrics"][key] - other["metrics"][key]
                for key in r["metrics"]}})
        if pairs:
            scenes = sorted({p["scene"] for p in pairs})
            differences[f"correct_minus_{comparator}"] = mean_metrics([
                {"metrics": mean_metrics([p for p in pairs if p["scene"] == scene])}
                for scene in scenes])
    return results, differences


def dop_display_box(box, image_size, scale):
    left, top, right, bottom = box
    width, height = image_size
    center_x, center_y = (left + right) / 2, (top + bottom) / 2
    half_width = (right - left) * scale / 2
    half_height = (bottom - top) * scale / 2
    return (max(0, round(center_x - half_width)),
            max(0, round(center_y - half_height)),
            min(width, round(center_x + half_width)),
            min(height, round(center_y + half_height)))


def draw_three_conditions(output, batch, reconstructions, metrics, point_stride=2,
                          cloud_key="cloud", dop_display_scale=1.0,
                          first_rotation_mode=None):
    conditions = tuple(reconstructions)
    sequence = Path(batch["sequence"][0])
    ids = batch["frame_ids"][0].tolist()
    with Image.open(batch["satellite_dop_path"][0]) as source:
        full_width, full_height = source.size
        box = tuple(int(v) for v in batch["satellite_crop_box"][0])
        display_box = dop_display_box(box, source.size, dop_display_scale)
        image = np.asarray(source.crop(display_box).convert("RGB"))
    bounds = batch["satellite_dop_bounds"][0].tolist()
    left, top, right, bottom = display_box
    extent = (bounds[0] + left * (bounds[2] - bounds[0]) / (full_width - 1),
              bounds[0] + right * (bounds[2] - bounds[0]) / (full_width - 1),
              bounds[3] - bottom * (bounds[3] - bounds[1]) / (full_height - 1),
              bounds[3] - top * (bounds[3] - bounds[1]) / (full_height - 1))
    track_keys = (("gt", "sim3", "se3") if first_rotation_mode is None else
                  ("gt", "sim3", "first_rotation_sim3",
                   "first_rotation_fixed_scale"))
    tracks = np.concatenate([r[key] for r in reconstructions.values()
                             for key in track_keys])
    x0, x1 = min(extent[0], tracks[:, 0].min()), max(extent[1], tracks[:, 0].max())
    y0, y1 = min(extent[2], tracks[:, 1].min()), max(extent[3], tracks[:, 1].max())
    pad = max(x1 - x0, y1 - y0) * .04
    figure, axes = plt.subplots(1, len(conditions), figsize=(8 * len(conditions), 8), sharex=True, sharey=True,
                                constrained_layout=True)
    for axis, condition in zip(axes, conditions):
        result = reconstructions[condition]
        axis.imshow(image, extent=extent, alpha=.42, zorder=0)
        colors = np.clip((result["colors"] - .5) * 1.35 + .5, 0, 1)
        plotted_cloud = (result[f"cloud_{first_rotation_mode}"]
                         if first_rotation_mode else result[cloud_key])
        axis.scatter(plotted_cloud[:, 0], plotted_cloud[:, 1],
                     c=colors, s=2.4, alpha=.78, linewidths=0,
                     rasterized=True, zorder=1)
        if first_rotation_mode:
            other = ("first_rotation_fixed_scale" if first_rotation_mode == "first_rotation_sim3"
                     else "first_rotation_sim3")
            lines = (("gt", "GT", "#111827", "-"),
                     (first_rotation_mode,
                      f"Anchored XY ATE {result[first_rotation_mode + '_xy_rmse']:.2f} m",
                      "#ec008c", "-"),
                     (other, f"Other anchored {result[other + '_xy_rmse']:.2f} m",
                      "#00a6cf", "--"),
                     ("sim3", f"Full Sim(3) 3D ATE {result['sim3_rmse']:.2f} m",
                      "#16a34a", ":"))
            axis.set_title(f"{condition.capitalize()} · scale="
                           f"{result[first_rotation_mode + '_scale']:.3g} · "
                           f"Δyaw={result['first_rotation_sim3_yaw_delta_deg'] if first_rotation_mode == 'first_rotation_sim3' else 0:.1f}°")
        else:
            lines = (("gt", "GT", "#111827", "-"),
                     ("sim3", f"Sim(3) ATE {result['sim3_rmse']:.2f} m", "#ec008c", "-"),
                     ("se3", f"SE(3) ATE {result['se3_rmse']:.2f} m", "#00a6cf", "--"))
            axis.set_title(condition.capitalize())
        for key, label, color, style in lines:
            track = result[key]
            axis.plot(track[:, 0], track[:, 1], style, color=color,
                      linewidth=2.6, label=label, zorder=3)
        axis.set(xlim=(x0 - pad, x1 + pad), ylim=(y0 - pad, y1 + pad),
                 xlabel="DOP local X (m)", ylabel="DOP local Y (m)")
        axis.set_aspect("equal", adjustable="box")
        axis.legend(loc="upper center", bbox_to_anchor=(.5, -.075), ncol=3,
                    facecolor="white", framealpha=.94, fontsize=9)
        axis.grid(alpha=.16)
    cloud_note = ("Cloud and track: first-camera rotation + XY-fitted yaw/scale"
                  if first_rotation_mode == "first_rotation_sim3" else
                  "Cloud and track: first-camera rotation + XY-fitted scale, yaw fixed"
                  if first_rotation_mode else
                  "Cloud: independent GT-depth scale and first-camera alignment"
                  if cloud_key == "cloud_depth_aligned" else
                  "Cloud and track: one full-sequence camera Sim(3) fit")
    figure.suptitle(f"{sequence.parent.name}/{sequence.name} · frames {ids[0]}–{ids[-1]}"
                    f" · same transparent correct DOP underlay ({dop_display_scale:g}× input crop)\n"
                    f"RGB point cloud (every {point_stride} pixels) · {cloud_note}",
                    fontsize=13)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=180, bbox_inches="tight", pad_inches=.2)
    plt.close(figure)
    (output.parent / "metrics.json").write_text(json.dumps({
        "sequence": str(sequence), "frame_ids": ids,
        "correct_dop_underlay": batch["satellite_dop_path"][0],
        "correct_crop_box": box,
        "wrong_dop_is_not_shown_as_underlay": True,
        "conditions": metrics,
    }, indent=2))


def draw_satellite_geometry(output, batch, maps, metrics, target, valid):
    """Show the orthographic head under each DOP intervention."""
    conditions = ("correct", "wrong", "shuffled")
    target = target[::4, ::4]
    valid = valid[::4, ::4]
    depths = [maps[name]["depth_m"] for name in conditions]
    valid_depth = target[valid]
    depth_min, depth_max = np.percentile(valid_depth, [2, 98])
    errors = [np.abs(depth - target) for depth in depths]
    error_max = max(np.percentile(error[valid], 95) for error in errors)
    delta_max = max(1e-6, *(np.percentile(np.abs(depth - depths[0]), 99)
                           for depth in depths[1:]))
    figure, axes = plt.subplots(3, 6, figsize=(26, 12), constrained_layout=True)
    for row, name in enumerate(conditions):
        data = maps[name]
        depth = depths[row]
        error = errors[row]
        panels = (
            (data["rgb"], "DOP input", None, None, None),
            (depth, "Predicted depth (m)", "viridis", depth_min, depth_max),
            (np.ma.masked_where(~valid, target), "UAV projected GT (m)", "viridis", depth_min, depth_max),
            (np.ma.masked_where(~valid, error), "Absolute depth error (m)", "magma", 0, error_max),
            (depth - depths[0], "Depth minus Correct (m)", "coolwarm", -delta_max, delta_max),
            (data["confidence"], "Predicted confidence", "plasma", 0, 1),
        )
        for col, (image, title, cmap, vmin, vmax) in enumerate(panels):
            axis = axes[row, col]
            axis.imshow(image, cmap=cmap, vmin=vmin, vmax=vmax)
            axis.set_title(title)
            axis.set_xticks([])
            axis.set_yticks([])
        axes[row, 0].set_ylabel(
            f"{name.capitalize()}\nraw rho={data['rho']:.6g}\n"
            f"scaled rho={data['rho_m_per_pixel']:.4f} m/px\n"
            f"display depth RMSE={data['display_depth_rmse_m']:.1f} m",
            fontsize=10)
    bounds = batch["satellite_dop_bounds"][0].tolist()
    dop_h, dop_w = batch["satellite_dop_size_hw"][0].tolist()
    gsd_x = (bounds[2] - bounds[0]) / (dop_w - 1)
    gsd_y = (bounds[3] - bounds[1]) / (dop_h - 1)
    figure.suptitle(
        f"Satellite orthographic head · GT coverage {valid.mean():.1%} · "
        f"DOP pixel spacing X={gsd_x:.4f}, Y={gsd_y:.4f} m/px\n"
        "All rows use the Correct condition's jointly fitted scale; raw rho is relative",
        fontsize=14)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=140, bbox_inches="tight", pad_inches=.2)
    plt.close(figure)
    (output.parent / "satellite_geometry.json").write_text(json.dumps({
        "conditions": {name: {key: value for key, value in maps[name].items()
                              if key not in ("rgb", "depth_m", "confidence")}
                       for name in conditions},
        "gt_valid_fraction": float(valid.mean()),
        "dop_pixel_spacing_m": [gsd_x, gsd_y],
        "note": "All displayed depths and scaled rho values use the Correct condition's fitted scale",
    }, indent=2))


def direct_dop_projection(prediction, batch, satellite, stride=8):
    """Project model UAV points and cameras into DOP pixels without GT alignment."""
    poses = prediction["camera_poses"].float()
    first_relative = torch.linalg.inv(poses[:, :1]) @ poses
    to_satellite = torch.linalg.inv(satellite["pose"].float())[:, None] @ first_relative
    rho = satellite["rho"].float()[0]
    crop = batch["satellite_crop_box"][0]
    width = int(crop[2] - crop[0])
    height = int(crop[3] - crop[1])
    camera_xy = to_satellite[0, :, :2, 3] / rho
    camera_xy[:, 0] += width / 2 - .5
    camera_xy[:, 1] += height / 2 - .5
    local = prediction["local_points"][0, :, ::stride, ::stride].float()
    rotation = to_satellite[0, :, :3, :3]
    translation = to_satellite[0, :, :3, 3]
    cloud = torch.einsum("fij,fhwj->fhwi", rotation, local) + translation[:, None, None]
    cloud_xy = cloud[..., :2] / rho
    cloud_xy[..., 0] += width / 2 - .5
    cloud_xy[..., 1] += height / 2 - .5
    keep = (torch.isfinite(cloud_xy).all(-1) & (local[..., 2] > 0) &
            (cloud_xy[..., 0] >= 0) & (cloud_xy[..., 0] < width) &
            (cloud_xy[..., 1] >= 0) & (cloud_xy[..., 1] < height))
    colors = batch["rgb"][0].permute(0, 2, 3, 1)[:, ::stride, ::stride]
    return {"camera_xy": camera_xy.cpu().numpy(),
            "cloud_xy": cloud_xy[keep].cpu().numpy(),
            "cloud_rgb": colors[keep.cpu()].numpy(),
            "visible_cloud_count": int(keep.sum()),
            "sampled_cloud_count": keep.numel()}


def predicted_surface_overlap(prediction, stride=8, grid=256):
    """Rasterize both predicted surfaces in the satellite head's own frame."""
    satellite = prediction["satellite_geometry"]
    poses = prediction["camera_poses"].float()
    local = prediction["local_points"][:, :, ::stride, ::stride].float()
    relative = torch.linalg.inv(poses[:, :1]) @ poses
    to_sat = torch.linalg.inv(satellite["pose"].float())[:, None] @ relative
    uav = torch.einsum("bfij,bfhwj->bfhwi", to_sat[:, :, :3, :3], local)
    uav += to_sat[:, :, None, None, :3, 3]
    uav = uav[0].reshape(-1, 3)
    sat_depth = satellite["depth"][0].float()
    height, width = sat_depth.shape
    rho = satellite["rho"][0].float()
    x = ((uav[:, 0] / rho + width / 2 - .5) * grid / width).long()
    y = ((uav[:, 1] / rho + height / 2 - .5) * grid / height).long()
    valid = ((x >= 0) & (x < grid) & (y >= 0) & (y < grid) &
             torch.isfinite(uav).all(-1))
    index = y[valid] * grid + x[valid]
    total = torch.zeros(grid * grid, device=uav.device)
    count = torch.zeros_like(total)
    total.scatter_add_(0, index, uav[valid, 2])
    count.scatter_add_(0, index, torch.ones_like(index, dtype=total.dtype))
    uav_map = (total / count.clamp_min(1)).reshape(grid, grid)
    uav_map[count.reshape(grid, grid) == 0] = float("nan")
    sat_map = torch.nn.functional.interpolate(
        sat_depth[None, None], size=(grid, grid), mode="bilinear",
        align_corners=False)[0, 0]
    difference = (uav_map - sat_map).abs()
    return {"satellite": sat_map.cpu().numpy(),
            "uav": uav_map.cpu().numpy(),
            "difference": difference.cpu().numpy(),
            "coverage": float(torch.isfinite(uav_map).float().mean()),
            "median_abs_difference": float(torch.nanmedian(difference))}


def draw_predicted_overlap(output, surfaces):
    names = ("correct", "wrong", "shuffled")
    values = np.concatenate([surfaces[name][key][np.isfinite(surfaces[name][key])]
                             for name in names for key in ("satellite", "uav")])
    low, high = np.percentile(values, [2, 98])
    errors = np.concatenate([surfaces[name]["difference"][np.isfinite(surfaces[name]["difference"])]
                             for name in names])
    error_max = np.percentile(errors, 95)
    fig, axes = plt.subplots(3, 3, figsize=(14, 14), constrained_layout=True)
    for row, name in enumerate(names):
        surface = surfaces[name]
        for col, (key, title) in enumerate((("satellite", "Satellite predicted Z"),
                                            ("uav", "UAV projected Z"),
                                            ("difference", "Absolute Z difference"))):
            axis = axes[row, col]
            data = np.ma.masked_invalid(surface[key])
            shown = axis.imshow(data, cmap="turbo" if col < 2 else "magma",
                                vmin=low if col < 2 else 0,
                                vmax=high if col < 2 else error_max)
            axis.set_title(title)
            axis.set_xticks([])
            axis.set_yticks([])
            if col == 0:
                axis.set_ylabel(f"{name.capitalize()}\ncoverage={surface['coverage']:.1%}\n"
                                f"median |ΔZ|={surface['median_abs_difference']:.3f}")
            fig.colorbar(shown, ax=axis, shrink=.7)
    fig.suptitle("Predicted surfaces in one satellite frame; white means no UAV coverage; no GT fitting")
    fig.savefig(output, dpi=150, bbox_inches="tight")
    plt.close(fig)
    (output.parent / "predicted_surface_overlap.json").write_text(json.dumps({
        name: {"coverage": surfaces[name]["coverage"],
               "median_abs_difference_model_units": surfaces[name]["median_abs_difference"]}
        for name in names}, indent=2))


def draw_joint_dop(output, batch, maps, projections, metrics):
    """Overlay satellite depth and directly projected UAV output on each DOP."""
    crop = batch["satellite_crop_box"][0].tolist()
    width, height = int(crop[2] - crop[0]), int(crop[3] - crop[1])
    bounds = batch["satellite_dop_bounds"][0].tolist()
    dop_h, dop_w = batch["satellite_dop_size_hw"][0].tolist()
    gt = batch["absolute_poses"][0, :, :3, 3].numpy()
    gt_u = (gt[:, 0] - bounds[0]) * (dop_w - 1) / (bounds[2] - bounds[0]) - crop[0]
    gt_v = (bounds[3] - gt[:, 1]) * (dop_h - 1) / (bounds[3] - bounds[1]) - crop[1]
    figure, axes = plt.subplots(2, 3, figsize=(21, 14), sharex=True, sharey=True,
                                constrained_layout=True)
    for col, name in enumerate(("correct", "wrong", "shuffled")):
        axis, cloud_axis = axes[:, col]
        data, projection = maps[name], projections[name]
        rgb = maps["correct"]["rgb"]
        axis.imshow((rgb * .65).astype(np.uint8), extent=(0, width, height, 0))
        axis.imshow(data["depth_m"], extent=(0, width, height, 0),
                    cmap="winter", alpha=.32)
        xy = projection["cloud_xy"]
        if len(xy):
            axis.scatter(xy[::3, 0], xy[::3, 1], c="#ff4d00", s=6,
                         alpha=.85, linewidths=0, rasterized=True,
                         label="UAV pointmap (orange)")
        cloud_axis.set_facecolor("#0b1020")
        cloud_axis.scatter(xy[::2, 0], xy[::2, 1],
                           c=np.clip(projection["cloud_rgb"][::2] * 1.45, 0, 1),
                           s=4, alpha=.9, linewidths=0, rasterized=True)
        cloud_axis.set_title("UAV RGB pointmap alone · same DOP coordinates")
        direct = projection["camera_xy"]
        axis.plot(gt_u, gt_v, color="white", linewidth=3.5, label="GT track")
        axis.plot(direct[:, 0], direct[:, 1], color="#f000a0", linewidth=2.5,
                  marker="o", markersize=2, label="Direct model track")
        overview = axis.inset_axes((.035, .035, .29, .29))
        overview.imshow(maps["correct"]["rgb"], extent=(0, width, height, 0),
                        alpha=.7)
        overview.plot(gt_u, gt_v, color="black", linewidth=2)
        overview.plot(direct[:, 0], direct[:, 1], color="#f000a0", linewidth=2)
        overview.set_xlim(min(0, gt_u.min(), direct[:, 0].min()) - 30,
                          max(width, gt_u.max(), direct[:, 0].max()) + 30)
        overview.set_ylim(max(height, gt_v.max(), direct[:, 1].max()) + 30,
                          min(0, gt_v.min(), direct[:, 1].min()) - 30)
        overview.set_xticks([])
        overview.set_yticks([])
        overview.set_title("Track overview", fontsize=8)
        axis.set(xlim=(0, width), ylim=(height, 0),
                 title=f"{name.capitalize()} · rho={data['rho']:.6g}\n"
                       f"direct DOP RMSE={metrics[name]['uav_dop_localization_rmse_m']:.1f} m · "
                       f"visible UAV points={len(xy):,}",
                 ylabel="DOP crop pixel Y")
        cloud_axis.set(xlim=(0, width), ylim=(height, 0),
                       xlabel="DOP crop pixel X", ylabel="DOP crop pixel Y")
        axis.set_aspect("equal", adjustable="box")
        cloud_axis.set_aspect("equal", adjustable="box")
        axis.legend(loc="lower right", fontsize=8)
    figure.suptitle("Top: correct DOP + satellite depth (blue) + UAV points (orange) + camera tracks\n"
                    "Bottom: UAV pointmap alone. Direct satellite-pose/rho projection; no GT Sim(3) alignment.",
                    fontsize=14)
    figure.savefig(output, dpi=160, bbox_inches="tight", pad_inches=.2)
    plt.close(figure)
    (output.parent / "joint_dop.json").write_text(json.dumps({
        "projection": "inverse predicted satellite pose, then divide XY by predicted rho",
        "gt_alignment_used": False,
        "conditions": {name: {"rho": maps[name]["rho"],
                              "visible_uav_points": projections[name]["visible_cloud_count"],
                              "sampled_uav_points": projections[name]["sampled_cloud_count"],
                              "direct_dop_rmse_m": metrics[name]["uav_dop_localization_rmse_m"]}
                       for name in ("correct", "wrong", "shuffled")},
    }, indent=2))


def draw_ablation_inputs(output, correct_rgb, wrong_rgb, grid_size, permutation):
    """Distinguish RGB encoder input from the post-encoding token shuffle."""
    grid_h, grid_w = grid_size
    height, width = grid_h * 14, grid_w * 14
    correct_rgb = correct_rgb[:height, :width]
    wrong_rgb = wrong_rgb[:height, :width]
    patches = (correct_rgb.reshape(grid_h, 14, grid_w, 14, 3)
               .transpose(0, 2, 1, 3, 4).reshape(grid_h * grid_w, 14, 14, 3))
    shuffled = (patches[permutation].reshape(grid_h, grid_w, 14, 14, 3)
                .transpose(0, 2, 1, 3, 4).reshape(height, width, 3))
    figure, axes = plt.subplots(2, 3, figsize=(18, 12), constrained_layout=True)
    for col, (name, actual, proxy) in enumerate((
            ("Correct", correct_rgb, correct_rgb),
            ("Wrong", wrong_rgb, wrong_rgb),
            ("Shuffled", correct_rgb, shuffled))):
        for row, (image, label) in enumerate(((actual, "RGB sent to DINO"),
                                               (proxy, "Token source patch layout"))):
            axes[row, col].imshow(image)
            axes[row, col].set_title(f"{name}: {label}")
            axes[row, col].set_xticks([])
            axes[row, col].set_yticks([])
    figure.suptitle("Shuffle is applied to DINO feature vectors before positional encoding.\n"
                    "Bottom row is an RGB patch provenance illustration, not the network tensor.",
                    fontsize=14)
    figure.savefig(output, dpi=130, bbox_inches="tight", pad_inches=.2)
    plt.close(figure)


def chunk_gt_diagnostic(prediction, sample, gt_poses, point_stride):
    """Fit each raw chunk to GT independently, for evaluation only."""
    chunks = []
    positions = []
    squared_errors = []
    clouds = []
    colors = []
    overlap_positions = []
    previous_aligned = None
    previous_end = 0
    for raw in prediction["window_predictions"]:
        start, end = raw["frame_range"]
        chunk_sample = {key: sample[key][start:end]
                        for key in ("rgb", "depth", "K")}
        result = reconstruct(raw, chunk_sample, gt_poses[start:end], point_stride)
        skip = max(0, previous_end - start)
        raw_poses = raw["camera_poses"][0].float().cpu().numpy().astype(np.float64)
        if previous_aligned is None:
            aligned_poses = raw_poses.copy()
        else:
            prev = previous_aligned[-2:]
            rotation = prev[0, :3, :3] @ raw_poses[0, :3, :3].T
            previous_step = prev[1, :3, 3] - prev[0, :3, 3]
            current_step = raw_poses[1, :3, 3] - raw_poses[0, :3, 3]
            scale = np.linalg.norm(previous_step) / np.linalg.norm(current_step)
            offset = prev[0, :3, 3] - scale * rotation @ raw_poses[0, :3, 3]
            aligned_poses = raw_poses.copy()
            aligned_poses[:, :3, :3] = rotation @ raw_poses[:, :3, :3]
            aligned_poses[:, :3, 3] = (scale * raw_poses[:, :3, 3] @
                                         rotation.T + offset)
        overlap_positions.append(aligned_poses[skip:, :3, 3])
        previous_aligned = aligned_poses
        unique = result["sim3"][skip:]
        positions.append(unique)
        error = np.sum((unique - gt_poses[start + skip:end, :3, 3]) ** 2, axis=1)
        squared_errors.extend(error.tolist())
        clouds.append(result["cloud_depth_aligned"])
        colors.append(result["colors"])
        chunks.append({"start": start, "end": end,
                       "unique_start": start + skip,
                       "sim3_ate_m": float(np.sqrt(error.mean())),
                       "sim3_scale": result["sim3_scale"]})
        previous_end = end
    overlap_track, overlap_ate, _, _, _ = align_trajectory(
        np.concatenate(overlap_positions), gt_poses[:, :3, 3], fit_scale=True)
    return {"track": np.concatenate(positions),
            "cloud": np.concatenate(clouds), "colors": np.concatenate(colors),
            "ate_m": float(np.sqrt(np.mean(squared_errors))), "chunks": chunks,
            "overlap_track": overlap_track, "overlap_ate_m": overlap_ate}


def draw_chunk_diagnostic(output, sample, gt_poses, merged, chunkwise, point_stride):
    with Image.open(sample["satellite_dop_path"]) as source:
        full_width, full_height = source.size
        box = tuple(int(v) for v in sample["satellite_crop_box"])
        image = np.asarray(source.crop(box).convert("RGB"))
    bounds = sample["satellite_dop_bounds"].tolist()
    left, top, right, bottom = box
    extent = (bounds[0] + left * (bounds[2] - bounds[0]) / (full_width - 1),
              bounds[0] + right * (bounds[2] - bounds[0]) / (full_width - 1),
              bounds[3] - bottom * (bounds[3] - bounds[1]) / (full_height - 1),
              bounds[3] - top * (bounds[3] - bounds[1]) / (full_height - 1))
    tracks = np.concatenate([gt_poses[:, :3, 3]] +
                            [item["sim3"] for item in merged.values()] +
                            [item["track"] for item in chunkwise.values()] +
                            [item["overlap_track"] for item in chunkwise.values()])
    x0, x1 = min(extent[0], tracks[:, 0].min()), max(extent[1], tracks[:, 0].max())
    y0, y1 = min(extent[2], tracks[:, 1].min()), max(extent[3], tracks[:, 1].max())
    pad = max(x1 - x0, y1 - y0) * .04
    fig, axes = plt.subplots(1, 3, figsize=(24, 8), sharex=True, sharey=True,
                             constrained_layout=True)
    for axis, condition in zip(axes, ("correct", "wrong", "shuffled")):
        direct, local = merged[condition], chunkwise[condition]
        axis.imshow(image, extent=extent, alpha=.42, zorder=0)
        axis.scatter(local["cloud"][:, 0], local["cloud"][:, 1],
                     c=np.clip((local["colors"] - .5) * 1.35 + .5, 0, 1),
                     s=2.1, alpha=.7, linewidths=0, rasterized=True, zorder=1)
        for track, label, color in (
                (gt_poses[:, :3, 3], "GT", "#111827"),
                (direct["sim3"], f"One Sim(3): {direct['sim3_rmse']:.2f} m", "#ec008c"),
                (local["overlap_track"],
                 f"Overlap chained: {local['overlap_ate_m']:.2f} m", "#22a06b"),
                (local["track"], f"Per-chunk GT Sim(3): {local['ate_m']:.2f} m", "#00a6cf")):
            axis.plot(track[:, 0], track[:, 1], color=color, linewidth=2.4,
                      label=label, zorder=3)
        axis.set(xlim=(x0 - pad, x1 + pad), ylim=(y0 - pad, y1 + pad),
                 title=condition.capitalize(), xlabel="DOP local X (m)",
                 ylabel="DOP local Y (m)")
        axis.set_aspect("equal", adjustable="box")
        axis.legend(loc="upper center", bbox_to_anchor=(.5, -.075), ncol=2,
                    facecolor="white", framealpha=.94, fontsize=9)
        axis.grid(alpha=.16)
    fig.suptitle("120-frame chunk transform diagnostic · 6-frame chunks, 2-frame overlap\n"
                 "Blue: independent GT-fitted Sim(3) per raw chunk (oracle upper bound); "
                 f"cloud: GT-depth scale + first-camera alignment, every {point_stride} pixels",
                 fontsize=13)
    fig.savefig(output, dpi=180, bbox_inches="tight", pad_inches=.2)
    plt.close(fig)



def evaluate_long(args):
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
    dataset.close()
    box = tuple(int(value) for value in sample["satellite_crop_box"])
    height, width = box[3] - box[1], box[2] - box[0]
    wrong_box = donor_crop(args.wrong_dop, height, width)

    model_config = yaml.safe_load(Path(config["model_config"]).read_text())["model"]
    model_config.pop("se3", None)
    model_config.update(alternating_satellite=True, satellite_injection=True,
                        satellite_geometry=True,
                        recurrent_rho=bool(config.get("recurrent_rho", False)),
                        satellite_injection_mode=config.get("satellite_injection_mode", "original"))
    model = Pi3(**model_config)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", mmap=True,
                            weights_only=False)
    checkpoint_step = checkpoint["step"]
    model.load_state_dict(checkpoint["model"], strict=True)
    del checkpoint
    device = torch.device(args.device)
    model.to(device).eval()
    encoder = SatelliteEncoder(pretrained=True).to(device).eval()
    images = sample["rgb"].unsqueeze(0).to(device)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        correct = encoder.encode_path(sample["satellite_dop_path"], device, box)
        wrong = encoder.encode_path(args.wrong_dop, device, wrong_box)
    permutation = torch.randperm(correct["features"].shape[1],
                                 generator=torch.Generator().manual_seed(1100)).to(device)
    features = {
        "correct": correct["features"],
        "wrong": wrong["features"],
        "shuffled": correct["features"].index_select(1, permutation),
    }
    results = {}
    chunk_results = {}
    metrics = {}
    direct_tracks = {}
    predicted_surfaces = {}
    direct_batch = {
        "satellite_crop_box": sample["satellite_crop_box"][None],
        "rgb": sample["rgb"][None],
    }
    bounds = sample["satellite_dop_bounds"].numpy()
    size = sample["satellite_dop_size_hw"].numpy()
    gsd = np.array([(bounds[2] - bounds[0]) / (size[1] - 1),
                    (bounds[3] - bounds[1]) / (size[0] - 1)])
    gt_pixel = np.column_stack(((gt_poses[:, 0, 3] - bounds[0]) / gsd[0] - box[0],
                                (bounds[3] - gt_poses[:, 1, 3]) / gsd[1] - box[1]))
    for condition, tokens in features.items():
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            prediction = model(
                images, satellite_features=tokens,
                satellite_coords=correct["coords"],
                satellite_grid_size=correct["grid_size"],
                window_size=int(config["window_size"]),
                overlap_size=int(config["overlap_size"]), num_iterations=1,
                se3=bool(config.get("se3", False)),
                no_detach=True,
                return_window_predictions=True)
        result = reconstruct(prediction, sample, gt_poses, args.point_stride)
        projection = direct_dop_projection(prediction, direct_batch,
                                            prediction["satellite_geometry"])
        predicted_surfaces[condition] = predicted_surface_overlap(prediction)
        direct_tracks[condition] = projection["camera_xy"]
        direct_error = np.linalg.norm((projection["camera_xy"] - gt_pixel) * gsd, axis=1)
        chunk_result = chunk_gt_diagnostic(prediction, sample, gt_poses,
                                           args.point_stride)
        results[condition] = result
        chunk_results[condition] = chunk_result
        metrics[condition] = {
            "trajectory_ate_sim3_rmse_m": result["sim3_rmse"],
            "trajectory_ate_se3_rmse_m": result["se3_rmse"],
            "first_rotation_sim3_xy_rmse_m": result["first_rotation_sim3_xy_rmse"],
            "first_rotation_fixed_scale_xy_rmse_m": result["first_rotation_fixed_scale_xy_rmse"],
            "first_rotation_sim3_scale": result["first_rotation_sim3_scale"],
            "first_rotation_fixed_scale_scale": result["first_rotation_fixed_scale_scale"],
            "first_rotation_sim3_yaw_delta_deg": result["first_rotation_sim3_yaw_delta_deg"],
            "sim3_scale": result["sim3_scale"],
            "depth_scale": result["depth_scale"],
            "point_count": len(result["cloud"]),
            "per_chunk_gt_sim3_ate_m": chunk_result["ate_m"],
            "overlap_chained_sim3_ate_m": chunk_result["overlap_ate_m"],
            "merge_gap_m": result["sim3_rmse"] - chunk_result["ate_m"],
            "direct_dop_xy_rmse_m": float(np.sqrt(np.mean(direct_error ** 2))),
        }
        print(f"{condition}: Sim(3) ATE={result['sim3_rmse']:.3f} m; "
              f"SE(3) ATE={result['se3_rmse']:.3f} m", flush=True)
        del prediction
        torch.cuda.empty_cache()

    if args.include_baselines:
        baselines = (
            ("loger_star", Path("ckpts/LoGeR_star/original_config.yaml"),
             Path("ckpts/LoGeR_star/latest.pt"), "se3"),
            ("loger", Path("ckpts/LoGeR/original_config.yaml"),
             Path("ckpts/LoGeR/latest.pt"), "concat"),
        )
        for name, model_config_path, checkpoint_path, merge_mode in baselines:
            baseline_prediction, _ = predict(
                model_config_path, checkpoint_path, images, device,
                merge_mode=merge_mode)
            baseline = reconstruct(baseline_prediction, sample, gt_poses,
                                   args.point_stride)
            results[name] = baseline
            metrics[name] = {
                "trajectory_ate_sim3_rmse_m": baseline["sim3_rmse"],
                "trajectory_ate_se3_rmse_m": baseline["se3_rmse"],
                "first_rotation_sim3_xy_rmse_m": baseline["first_rotation_sim3_xy_rmse"],
                "first_rotation_fixed_scale_xy_rmse_m": baseline["first_rotation_fixed_scale_xy_rmse"],
                "first_rotation_sim3_scale": baseline["first_rotation_sim3_scale"],
                "first_rotation_fixed_scale_scale": baseline["first_rotation_fixed_scale_scale"],
                "first_rotation_sim3_yaw_delta_deg": baseline["first_rotation_sim3_yaw_delta_deg"],
                "sim3_scale": baseline["sim3_scale"],
                "depth_scale": baseline["depth_scale"],
                "point_count": len(baseline["cloud"]),
                "checkpoint": str(checkpoint_path),
                "merge_mode": merge_mode,
            }
            del baseline_prediction
            print(f"{name}: Sim(3) ATE={baseline['sim3_rmse']:.3f} m", flush=True)

    batch = {
        "sequence": [str(args.sequence)],
        "frame_ids": sample["frame_ids"][None],
        "satellite_dop_path": [sample["satellite_dop_path"]],
        "satellite_crop_box": sample["satellite_crop_box"][None],
        "satellite_dop_bounds": sample["satellite_dop_bounds"][None],
    }
    draw_three_conditions(args.output / "ablation_sim3.png", batch, results,
                          metrics, point_stride=args.point_stride,
                          dop_display_scale=args.dop_display_scale)
    draw_three_conditions(args.output / "ablation_reference_style.png", batch,
                          results, metrics, point_stride=args.point_stride,
                          cloud_key="cloud_depth_aligned",
                          dop_display_scale=args.dop_display_scale)
    draw_three_conditions(args.output / "ablation_first_rotation_sim3.png", batch,
                          results, metrics, point_stride=args.point_stride,
                          dop_display_scale=args.dop_display_scale,
                          first_rotation_mode="first_rotation_sim3")
    draw_three_conditions(args.output / "ablation_first_rotation_fixed_scale.png", batch,
                          results, metrics, point_stride=args.point_stride,
                          dop_display_scale=args.dop_display_scale,
                          first_rotation_mode="first_rotation_fixed_scale")
    draw_chunk_diagnostic(args.output / "chunk_gt_alignment.png", sample, gt_poses,
                          results, chunk_results, args.point_stride)
    with Image.open(sample["satellite_dop_path"]) as source:
        display_box = dop_display_box(box, source.size, args.dop_display_scale)
        dop = np.asarray(source.crop(display_box).convert("RGB"))
    display_height, display_width = dop.shape[:2]
    display_shift = np.array([box[0] - display_box[0], box[1] - display_box[1]])
    fig, axes = plt.subplots(1, 3, figsize=(18, 6), sharex=True, sharey=True)
    for axis, condition in zip(axes, ("correct", "wrong", "shuffled")):
        axis.imshow(dop)
        gt_display = gt_pixel + display_shift
        axis.plot(gt_display[:, 0], gt_display[:, 1], color="black", label="GT")
        track = direct_tracks[condition] + display_shift
        axis.plot(track[:, 0], track[:, 1], color="#ec008c", label="Direct output")
        axis.set(xlim=(0, display_width), ylim=(display_height, 0),
                 title=f"{condition} · {metrics[condition]['direct_dop_xy_rmse_m']:.1f} m")
        axis.legend()
    fig.savefig(args.output / "direct_dop_trajectory.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    draw_predicted_overlap(args.output / "predicted_surface_overlap.png",
                           predicted_surfaces)
    with Image.open(sample["satellite_dop_path"]) as source:
        correct_rgb = np.asarray(source.crop(box).convert("RGB"))
    with Image.open(args.wrong_dop) as source:
        wrong_rgb = np.asarray(source.crop(wrong_box).convert("RGB"))
    draw_ablation_inputs(args.output / "ablation_inputs.png", correct_rgb,
                         wrong_rgb, correct["grid_size"], permutation.cpu().numpy())
    details = {
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_step": checkpoint_step,
        "sequence": str(args.sequence),
        "frame_ids": ids,
        "correct_crop_box": box,
        "dop_display_box": display_box,
        "dop_display_scale": args.dop_display_scale,
        "wrong_dop": str(args.wrong_dop),
        "wrong_crop_box": wrong_box,
        "shuffle_policy": "DINO patch feature vectors permuted; original positional coordinates retained",
        "point_stride_pixels": args.point_stride,
        "conditions": metrics,
        "chunk_diagnostic": {name: result["chunks"]
                             for name, result in chunk_results.items()},
    }
    (args.output / "metrics.json").write_text(json.dumps(details, indent=2))
    print(f"Saved {args.output / 'ablation_sim3.png'}", flush=True)


def main():
    args = parse_args()
    if args.sequence is not None:
        evaluate_long(args)
        return
    config = yaml.safe_load(args.config.read_text())
    specified = json.loads(args.windows.read_text())
    indexed_windows = list(enumerate(specified))
    visualize_keys = set()
    if args.visualize_windows is not None:
        visualize_keys = {(item["sequence"], tuple(item["frame_ids"]))
                          for item in json.loads(args.visualize_windows.read_text())}
    if args.visualize_only:
        indexed_windows = [(index, item) for index, item in indexed_windows
                           if (item["sequence"], tuple(item["frame_ids"])) in visualize_keys]
    split = json.loads(Path(config["split_file"]).read_text())
    dataset = MovingDroneDataset(
        sequence_paths=split["val"], output="training", mode="window",
        window_size=24, stride=int(config["sample_stride"]), frame_step=1,
        image_size=tuple(config["image_size"]),
        satellite_crop_max_side=int(config["satellite_crop_max_side"]),
        dop_year=config.get("dop_year"))
    lookup = {(str(path), tuple(ids)): index
              for index, (path, ids) in enumerate(dataset.index)}
    selected = [lookup[(item["sequence"], tuple(item["frame_ids"]))]
                for _, item in indexed_windows]
    loader = DataLoader(Subset(dataset, selected), batch_size=1, shuffle=False,
                        num_workers=0, pin_memory=True)

    model_config = yaml.safe_load(Path(config["model_config"]).read_text())["model"]
    model_config.pop("se3", None)
    model_config.update(alternating_satellite=True, satellite_injection=True,
                        satellite_geometry=True,
                        recurrent_rho=bool(config.get("recurrent_rho", False)),
                        satellite_injection_mode=config.get("satellite_injection_mode", "original"))
    device = torch.device(args.device)
    model = Pi3(**model_config)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", mmap=True,
                            weights_only=False)
    step = checkpoint.get("step")
    model.load_state_dict(checkpoint["model"], strict=True)
    del checkpoint
    model.to(device).eval()
    encoder = SatelliteEncoder(pretrained=True).to(device).eval()
    criterion = LoGeRLoss(float(config["lambda_global"]),
                          float(config["lambda_rotation"]),
                          float(config["lambda_translation"]))

    args.output.mkdir(parents=True, exist_ok=True)
    records_path = args.output / "windows.jsonl"
    records = []
    completed = set()
    if args.resume and not args.visualize_only and records_path.exists():
        existing = [json.loads(line) for line in records_path.read_text().splitlines()
                    if line.strip()]
        keys = {(record["sequence"], tuple(record["frame_ids"]))
                for record in existing}
        completed = {key for key in keys if {record["condition"] for record in existing
                                         if (record["sequence"], tuple(record["frame_ids"])) == key}
                     == {"correct", "wrong", "shuffled"}}
        records = [record for record in existing
                   if (record["sequence"], tuple(record["frame_ids"])) in completed]
        records_path.write_text("".join(json.dumps(record, allow_nan=True) + "\n"
                                        for record in records))
    donor_cache = {}
    try:
        with (open("/dev/null", "w") if args.visualize_only else
              records_path.open("a" if args.resume else "w")) as stream, torch.inference_mode():
            for window_index, batch in enumerate(loader):
                window_key = (batch["sequence"][0],
                              tuple(batch["frame_ids"][0].tolist()))
                if window_key in completed:
                    continue
                make_image = window_key in visualize_keys
                visual_results = {}
                visual_metrics = {}
                satellite_maps = {}
                direct_projections = {}
                visualization_scale = None
                crop_box = tuple(int(v) for v in batch["satellite_crop_box"][0])
                width, height = crop_box[2] - crop_box[0], crop_box[3] - crop_box[1]
                wrong_box = donor_crop(args.wrong_dop, height, width)
                if make_image:
                    with torch.no_grad():
                        sat_target, sat_valid, _ = project_uav_to_satellite(
                            batch["depth"].to(device), batch["K"].to(device),
                            batch["absolute_poses"].to(device),
                            batch["satellite_dop_bounds"].to(device),
                            batch["satellite_dop_size_hw"].to(device),
                            batch["satellite_crop_box"].to(device), (height, width))
                    sat_target = sat_target[0, :, :, 2].cpu().numpy()
                    sat_valid = sat_valid[0].cpu().numpy()
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    correct = encoder.encode_path(batch["satellite_dop_path"][0],
                                                  device, crop_box)
                    if (height, width) not in donor_cache:
                        donor_cache[(height, width)] = encoder.encode_path(
                            args.wrong_dop, device, wrong_box)["features"].cpu()
                wrong_features = donor_cache[(height, width)].to(device)
                if wrong_features.shape != correct["features"].shape:
                    raise ValueError("Wrong DOP patch count differs from correct DOP")
                satellite_grid_size = correct["grid_size"]
                permutation = torch.randperm(
                    correct["features"].shape[1],
                    generator=torch.Generator().manual_seed(
                        1100 + args.permutation_offset + indexed_windows[window_index][0]))
                if make_image:
                    with Image.open(batch["satellite_dop_path"][0]) as source:
                        correct_rgb = np.asarray(source.crop(crop_box).convert("RGB"))
                    with Image.open(args.wrong_dop) as source:
                        wrong_rgb = np.asarray(source.crop(wrong_box).convert("RGB"))
                for condition in ("correct", "wrong", "shuffled"):
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        prediction = model(
                            batch["rgb"].to(device, non_blocking=True),
                            satellite_features=(wrong_features if condition == "wrong"
                                                else correct["features"].index_select(1, permutation.to(device))
                                                if condition == "shuffled" else correct["features"]),
                            satellite_coords=correct["coords"],
                            satellite_grid_size=correct["grid_size"],
                            window_size=int(config["window_size"]),
                            overlap_size=int(config["overlap_size"]),
                            num_iterations=1, no_detach=True,
                            se3=bool(config.get("se3", False)))
                        losses = joint_batch_loss(prediction, batch, criterion, device, config)
                    metrics = {key: float(value) for key, value in losses.items()
                               if key != "sequence_scale" and value.numel() == 1}
                    metrics.update(geometry_metrics(prediction, batch, losses, device))
                    if make_image:
                        sequence = Path(batch["sequence"][0])
                        gt_poses = np.stack([
                            dataset.load_poses(sequence)[frame_id][0]
                            for frame_id in batch["frame_ids"][0].tolist()
                        ]).astype(np.float64)
                        sample = {key: batch[key][0].cpu()
                                  for key in ("rgb", "depth", "K")}
                        visual_results[condition] = reconstruct(
                            prediction, sample, gt_poses, point_stride=2)
                        visual_metrics[condition] = metrics
                        satellite = prediction["satellite_geometry"]
                        sequence_scale = float(losses["sequence_scale"][0])
                        if condition == "correct":
                            visualization_scale = sequence_scale
                        display_scale = visualization_scale
                        display_depth = (satellite["depth"][0, ::4, ::4].float() *
                                         display_scale).cpu().numpy()
                        source_path = (args.wrong_dop if condition == "wrong"
                                       else Path(batch["satellite_dop_path"][0]))
                        source_box = wrong_box if condition == "wrong" else crop_box
                        with Image.open(source_path) as source:
                            rgb = np.asarray(source.crop(source_box).convert("RGB"))
                        satellite_maps[condition] = {
                            "rgb": rgb[::4, ::4],
                            "depth_m": display_depth,
                            "confidence": satellite["confidence_logits"][0, ::4, ::4]
                                          .float().sigmoid().cpu().numpy(),
                            "rho": float(satellite["rho"][0]),
                            "fitted_sequence_scale": sequence_scale,
                            "display_sequence_scale": display_scale,
                            "rho_m_per_pixel": float(satellite["rho"][0]) * display_scale,
                            "display_depth_rmse_m": float(np.sqrt(np.mean(
                                (display_depth[sat_valid[::4, ::4]] -
                                 sat_target[::4, ::4][sat_valid[::4, ::4]]) ** 2))),
                            "predicted_depth_range_m": [
                                float((satellite["depth"][0].float() * display_scale).min()),
                                float((satellite["depth"][0].float() * display_scale).max())],
                        }
                        direct_projections[condition] = direct_dop_projection(
                            prediction, batch, satellite)
                    record = {
                        "condition": condition,
                        "scene": batch["scene"][0],
                        "sequence": batch["sequence"][0],
                        "frame_ids": batch["frame_ids"][0].tolist(),
                        "correct_dop": batch["satellite_dop_path"][0],
                        "correct_crop_box": list(crop_box),
                        "wrong_crop_box": list(wrong_box),
                        "satellite_token_count": int(correct["features"].shape[1]),
                        "checkpoint_step": step,
                        "metrics": metrics,
                    }
                    records.append(record)
                    stream.write(json.dumps(record, allow_nan=True) + "\n")
                    stream.flush()
                    print(f"[{window_index + 1}/{len(indexed_windows)}] "
                          f"{record['scene']} {record['frame_ids'][0]} "
                          f"{condition}: loss={metrics['total']:.4f}, "
                          f"ATE={metrics['trajectory_ate_sim3_rmse_m']:.3f} m",
                          flush=True)
                    del prediction, losses
                del correct, wrong_features
                if make_image:
                    sequence = Path(batch["sequence"][0])
                    folder = args.output / (f"{sequence.parent.name}_{sequence.name}_"
                                            f"{batch['frame_ids'][0, 0]:06d}")
                    draw_three_conditions(folder / "comparison.png", batch,
                                          visual_results, visual_metrics)
                    draw_satellite_geometry(folder / "satellite_geometry.png", batch,
                                            satellite_maps, visual_metrics,
                                            sat_target, sat_valid)
                    draw_joint_dop(folder / "joint_dop.png", batch,
                                   satellite_maps, direct_projections, visual_metrics)
                    draw_ablation_inputs(folder / "ablation_inputs.png",
                                         correct_rgb, wrong_rgb, satellite_grid_size,
                                         permutation.numpy())
                    print(f"Saved {folder / 'comparison.png'}", flush=True)
    finally:
        dataset.close()

    if args.visualize_only:
        return
    summary, differences = aggregate(records)
    result = {
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_step": step,
        "window_count": len(indexed_windows),
        "wrong_dop": str(args.wrong_dop),
        "wrong_coordinate_policy": "Correct DOP Fourier coordinates retained; unrelated DOP RGB replaces content",
        "shuffle_policy": "DINO feature vectors shuffled before projection and Fourier positional encoding; correct DOP coordinates retained",
        "aggregation": "equal_weight_per_scene",
        "conditions": summary,
        "paired_differences": differences,
    }
    (args.output / "summary.json").write_text(json.dumps(result, indent=2,
                                                       allow_nan=True))
    print(json.dumps({"summary": {key: val["scene_balanced_mean"]
                                   for key, val in summary.items()},
                      "paired_differences": differences}, indent=2), flush=True)


if __name__ == "__main__":
    main()
