"""Measure the predicted DOP trajectory without fitting it to GT."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from PIL import Image

from loger.datasets import MovingDroneDataset
from loger.models.pi3 import Pi3
from loger.models.satellite_encoder import SatelliteEncoder
from train.sah_loss import crop_geometry


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--sequence", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=120)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    config = yaml.safe_load(Path("configs/recurrent_alignment.yaml").read_text())
    dataset = MovingDroneDataset(
        sequence_paths=[args.sequence], output="training", mode="window",
        window_size=args.frames, stride=1, frame_step=1,
        image_size=tuple(config["image_size"]), dop_year=config.get("dop_year"),
        satellite_crop_max_side=config["satellite_crop_max_side"])
    sample = dataset[0]
    dataset.close()
    batch = {key: value.unsqueeze(0) if torch.is_tensor(value) else [value]
             for key, value in sample.items()}
    device = torch.device(args.device)
    model_config = yaml.safe_load(Path(config["model_config"]).read_text())["model"]
    model_config.pop("se3", None)
    model_config.update(alternating_satellite=True, satellite_injection=True,
                        satellite_geometry=False, recurrent_alignment=True,
                        pi3x=False, pi3x_metric=False, ttt_pre_norm=False)
    model = Pi3(**model_config)
    base = torch.load(config["base_checkpoint"], map_location="cpu", mmap=True,
                      weights_only=False)
    model.load_state_dict(base["model"], strict=False)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model.recurrent_sah.load_state_dict(state["sah"])
    model.satellite_fusion.load_state_dict(state["fusion"])
    model.satellite_feature_injection.load_state_dict(state["injection"])
    model.alternating_satellite.joint_blocks.load_state_dict(state["joint"])
    del base
    model.to(device).eval()
    encoder = SatelliteEncoder(pretrained=True).to(device).eval()
    box = tuple(int(v) for v in sample["satellite_crop_box"])
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        satellite = encoder.encode_path(sample["satellite_dop_path"], device, box)
        center, span = crop_geometry(batch, device)
        prediction = model(
            batch["rgb"].to(device), satellite_features=satellite["features"],
            satellite_coords=satellite["coords"],
            satellite_grid_size=satellite["grid_size"],
            window_size=6, overlap_size=2, num_iterations=1,
            sah_steps=4, satellite_center_xy=center, satellite_span_xy=span)
    predicted = prediction["geo_camera_poses"][0, :, :2, 3].float().cpu().numpy()
    target = sample["absolute_poses"][:, :2, 3].float().numpy()
    error = np.linalg.norm(predicted - target, axis=1)
    chunks = prediction["alignment_chunks"]
    trace = []
    for chunk in chunks:
        end = chunk["frame_range"][1]
        geo = chunk["decoded"]
        trace.append({"end_frame": end,
                      "scale": float(geo["scale"][0]),
                      "xy": geo["xy"][0].float().cpu().tolist(),
                      "center_rmse_m": float(np.sqrt(np.mean(error[:end] ** 2)))
                      if end == args.frames else None})
    args.output.mkdir(parents=True, exist_ok=True)
    with Image.open(sample["satellite_dop_path"]) as image:
        dop = np.asarray(image.crop(box).convert("RGB"))
    bounds = sample["satellite_dop_bounds"].numpy()
    size = sample["satellite_dop_size_hw"].numpy()
    left, top, right, bottom = box
    extent = (bounds[0] + left * (bounds[2] - bounds[0]) / (size[1] - 1),
              bounds[0] + right * (bounds[2] - bounds[0]) / (size[1] - 1),
              bounds[3] - bottom * (bounds[3] - bounds[1]) / (size[0] - 1),
              bounds[3] - top * (bounds[3] - bounds[1]) / (size[0] - 1))
    fig, ax = plt.subplots(figsize=(10, 9))
    ax.imshow(dop, extent=extent, alpha=.7)
    ax.plot(target[:, 0], target[:, 1], "k-", label="GT", linewidth=2)
    ax.plot(predicted[:, 0], predicted[:, 1], color="#ec008c",
            label="Direct SAH output", linewidth=2)
    ax.scatter(predicted[::10, 0], predicted[::10, 1], c="#ec008c", s=12)
    ax.set_aspect("equal")
    ax.legend()
    ax.set_title(f"Direct DOP XY · {args.frames} frames · RMSE {np.sqrt(np.mean(error**2)):.1f} m")
    fig.savefig(args.output / "direct_trajectory.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    result = {"checkpoint": str(args.checkpoint), "step": state["step"],
              "sequence": str(args.sequence), "frames": args.frames,
              "xy_rmse_m": float(np.sqrt(np.mean(error ** 2))),
              "xy_median_m": float(np.median(error)),
              "xy_p90_m": float(np.percentile(error, 90)),
              "predicted_xy": predicted.tolist(), "gt_xy": target.tolist(),
              "per_chunk": trace,
              "evaluation_alignment": "none; model internal chunk SE3 only",
              "crop_policy": "gt_oracle_development_only"}
    (args.output / "metrics.json").write_text(json.dumps(result, indent=2))
    print(f"step={state['step']} direct_xy_rmse_m={result['xy_rmse_m']:.2f}", flush=True)


if __name__ == "__main__":
    main()
