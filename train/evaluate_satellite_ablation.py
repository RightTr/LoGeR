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
from train.train_alternating_satellite import batch_loss, geometry_metrics, mean_metrics
from train.visualize_satellite_comparison import reconstruct


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/alternating_satellite.yaml"))
    parser.add_argument("--windows", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--wrong-dop", type=Path, default=Path(
        "/mnt/Data/RIght/MovingDrone_Tiles/airport10/tile04/dop.jpg"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--visualize-windows", type=Path)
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


def draw_three_conditions(output, batch, reconstructions, metrics):
    sequence = Path(batch["sequence"][0])
    ids = batch["frame_ids"][0].tolist()
    with Image.open(batch["satellite_dop_path"][0]) as source:
        full_width, full_height = source.size
        box = tuple(int(v) for v in batch["satellite_crop_box"][0])
        image = np.asarray(source.crop(box).convert("RGB"))
    bounds = batch["satellite_dop_bounds"][0].tolist()
    left, top, right, bottom = box
    extent = (bounds[0] + left * (bounds[2] - bounds[0]) / (full_width - 1),
              bounds[0] + right * (bounds[2] - bounds[0]) / (full_width - 1),
              bounds[3] - bottom * (bounds[3] - bounds[1]) / (full_height - 1),
              bounds[3] - top * (bounds[3] - bounds[1]) / (full_height - 1))
    tracks = np.concatenate([r[key] for r in reconstructions.values()
                             for key in ("gt", "sim3", "se3")])
    x0, x1 = min(extent[0], tracks[:, 0].min()), max(extent[1], tracks[:, 0].max())
    y0, y1 = min(extent[2], tracks[:, 1].min()), max(extent[3], tracks[:, 1].max())
    pad = max(x1 - x0, y1 - y0) * .04
    figure, axes = plt.subplots(1, 3, figsize=(24, 8), sharex=True, sharey=True,
                                constrained_layout=True)
    for axis, condition in zip(axes, ("correct", "wrong", "shuffled")):
        result = reconstructions[condition]
        axis.imshow(image, extent=extent, alpha=.42, zorder=0)
        colors = np.clip((result["colors"] - .5) * 1.35 + .5, 0, 1)
        axis.scatter(result["cloud"][:, 0], result["cloud"][:, 1],
                     c=colors, s=2.4, alpha=.78, linewidths=0,
                     rasterized=True, zorder=1)
        for key, label, color, style in (
                ("gt", "GT", "#111827", "-"),
                ("sim3", f"Sim(3) ATE {result['sim3_rmse']:.2f} m", "#ec008c", "-"),
                ("se3", f"SE(3) ATE {result['se3_rmse']:.2f} m", "#00a6cf", "--")):
            track = result[key]
            axis.plot(track[:, 0], track[:, 1], style, color=color,
                      linewidth=2.6, label=label, zorder=3)
        axis.set(xlim=(x0 - pad, x1 + pad), ylim=(y0 - pad, y1 + pad),
                 xlabel="DOP local X (m)", ylabel="DOP local Y (m)",
                 title=condition.capitalize())
        axis.set_aspect("equal", adjustable="box")
        axis.legend(loc="upper center", bbox_to_anchor=(.5, -.075), ncol=3,
                    facecolor="white", framealpha=.94, fontsize=9)
        axis.grid(alpha=.16)
    figure.suptitle(f"{sequence.parent.name}/{sequence.name} · frames {ids[0]}–{ids[-1]}"
                    " · same transparent correct DOP underlay\n"
                    "RGB point cloud (every 2 pixels) · GT camera tracks",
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


def main():
    args = parse_args()
    config = yaml.safe_load(args.config.read_text())
    specified = json.loads(args.windows.read_text())
    visualize_keys = set()
    if args.visualize_windows is not None:
        visualize_keys = {(item["sequence"], tuple(item["frame_ids"]))
                          for item in json.loads(args.visualize_windows.read_text())}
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
                for item in specified]
    loader = DataLoader(Subset(dataset, selected), batch_size=1, shuffle=False,
                        num_workers=0, pin_memory=True)

    model_config = yaml.safe_load(Path(config["model_config"]).read_text())["model"]
    model_config.pop("se3", None)
    model_config.update(alternating_satellite=True, satellite_injection=True)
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
    donor_cache = {}
    try:
        with records_path.open("w") as stream, torch.inference_mode():
            for window_index, batch in enumerate(loader):
                window_key = (batch["sequence"][0],
                              tuple(batch["frame_ids"][0].tolist()))
                make_image = window_key in visualize_keys
                visual_results = {}
                visual_metrics = {}
                crop_box = tuple(int(v) for v in batch["satellite_crop_box"][0])
                width, height = crop_box[2] - crop_box[0], crop_box[3] - crop_box[1]
                wrong_box = donor_crop(args.wrong_dop, height, width)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    correct = encoder.encode_path(batch["satellite_dop_path"][0],
                                                  device, crop_box)
                    if (height, width) not in donor_cache:
                        donor_cache[(height, width)] = encoder.encode_path(
                            args.wrong_dop, device, wrong_box)["features"].cpu()
                wrong_features = donor_cache[(height, width)].to(device)
                if wrong_features.shape != correct["features"].shape:
                    raise ValueError("Wrong DOP patch count differs from correct DOP")
                permutation = torch.randperm(
                    correct["features"].shape[1],
                    generator=torch.Generator().manual_seed(1100 + window_index))
                for condition in ("correct", "wrong", "shuffled"):
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        prediction = model(
                            batch["rgb"].to(device, non_blocking=True),
                            satellite_features=(wrong_features if condition == "wrong"
                                                else correct["features"]),
                            satellite_coords=correct["coords"],
                            satellite_token_permutation=(permutation if
                                condition == "shuffled" else None),
                            window_size=int(config["window_size"]),
                            overlap_size=int(config["overlap_size"]),
                            num_iterations=1, no_detach=True)
                        losses = batch_loss(prediction, batch, criterion, device)
                    metrics = {key: float(losses[key]) for key in
                               ("total", "local", "pose", "global", "rotation",
                                "translation")}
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
                    record = {
                        "condition": condition,
                        "scene": batch["scene"][0],
                        "sequence": batch["sequence"][0],
                        "frame_ids": batch["frame_ids"][0].tolist(),
                        "correct_dop": batch["satellite_dop_path"][0],
                        "correct_crop_box": list(crop_box),
                        "wrong_crop_box": list(wrong_box),
                        "satellite_token_count": int(correct["features"].shape[1]),
                        "metrics": metrics,
                    }
                    records.append(record)
                    stream.write(json.dumps(record, allow_nan=True) + "\n")
                    stream.flush()
                    print(f"[{window_index + 1}/{len(specified)}] "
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
                    print(f"Saved {folder / 'comparison.png'}", flush=True)
    finally:
        dataset.close()

    summary, differences = aggregate(records)
    result = {
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_step": step,
        "window_count": len(specified),
        "wrong_dop": str(args.wrong_dop),
        "wrong_coordinate_policy": "Correct DOP Fourier coordinates retained; unrelated DOP RGB replaces content",
        "shuffle_policy": "Full satellite token shuffled after DINO projection, Fourier PE, and modality embedding",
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
