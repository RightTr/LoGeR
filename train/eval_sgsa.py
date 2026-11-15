"""Evaluate SGSA scale recovery against LoGeR* and unscaled SGGA/R2LA."""

from __future__ import annotations

import argparse
import csv
import json
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import yaml

from eval.datasets_preprocess.movingdrone import load_frames
from loger.models.pi3 import Pi3
from loger.models.satellite_encoder import SatelliteEncoder
from PIL import Image
from train.eval_sgga import metrics, rigid_align, sim3_align
from train.train_sgsa import _dop_metadata


def _load_model(config, checkpoint_path, device):
    model_config = yaml.safe_load(Path(config["model_config"]).read_text())["model"]
    model_config.pop("se3", None)
    model_config.update(
        sgga_enabled=True, r2la_enabled=True, scale_enabled=True,
        scale_feedback=bool(config["scale_feedback"]),
        decoder_gradient_checkpointing=True, ttt_gradient_checkpointing=False,
    )
    model = Pi3(**model_config)
    base = torch.load(config["loger_checkpoint"], map_location="cpu", weights_only=True)
    model.load_state_dict(base.get("model_state_dict", base.get("state_dict", base)), strict=True)
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model.sgga.load_state_dict(state["sgga"], strict=True)
    model.r2la.load_state_dict(state["r2la"], strict=True)
    model.sgst.load_state_dict(state["sgst"], strict=True)
    model.to(device).eval()
    return model


def _encode_dop(sequence, device, batch_size, resample_factor=1.0):
    encoder = SatelliteEncoder(pretrained=True, tile_batch_size=batch_size).to(device).eval()
    source_path = sequence / "dop_view.jpg"
    if resample_factor == 1.0:
        encode_path = source_path
    else:
        if resample_factor <= 0:
            raise ValueError("DOP resample factor must be positive")
        with tempfile.TemporaryDirectory(prefix="sgsa_dop_") as temporary:
            with Image.open(source_path) as source:
                width, height = source.size
                resized = source.resize(
                    (max(1, round(width * resample_factor)),
                     max(1, round(height * resample_factor))),
                    Image.Resampling.LANCZOS,
                )
                encode_path = Path(temporary) / "dop_view_resampled.jpg"
                resized.save(encode_path, quality=95)
            features = encoder.encode_path(encode_path, device).cpu().half()
    if resample_factor == 1.0:
        features = encoder.encode_path(encode_path, device).cpu().half()
    del encoder
    if device.type == "cuda":
        torch.cuda.empty_cache()
    image_hw, gsd = _dop_metadata(sequence)
    image_hw = (round(image_hw[0] * resample_factor), round(image_hw[1] * resample_factor))
    return {"features": features, "image_hw": image_hw,
            "gsd": gsd / resample_factor}


def _predict(model, images, device, dop, *, use_sgga, use_scale):
    model.sgga_enabled = bool(use_sgga)
    model.scale_enabled = bool(use_scale)
    kwargs = {}
    if use_sgga:
        kwargs["satellite_features"] = dop["features"].to(device)
    if use_scale:
        kwargs["satellite_image_hw"] = torch.tensor([dop["image_hw"]], device=device)
        kwargs["satellite_gsd"] = torch.tensor([dop["gsd"]], device=device)
    with torch.inference_mode(), torch.autocast(
            device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        output = model(
            images[None].to(device), window_size=6, overlap_size=2,
            num_iterations=1, no_detach=True, se3=True, **kwargs,
        )
    trajectory = output["camera_poses"][0, :, :3, 3].float().cpu().numpy()
    predicted_scales = output.get("scale_metric")
    if predicted_scales is not None:
        predicted_scales = predicted_scales[0].float().cpu().tolist()
    return trajectory, predicted_scales


def _source_frames(sequence):
    with (sequence / "poses.csv").open(newline="") as file:
        return len(list(csv.DictReader(file)))


def evaluate(sequence, model, device, frames, output, dop_mode, donor=None,
             tile_batch_size=4, resample_factor=1.0):
    nframes = _source_frames(sequence) if frames <= 0 else frames
    images, target, source_ids = load_frames(sequence, nframes, size=(448, 252))
    dop = _encode_dop(sequence, device, tile_batch_size, resample_factor)
    if dop_mode == "zero":
        dop["features"] = torch.zeros_like(dop["features"])
    elif dop_mode == "wrong":
        if donor is None:
            raise ValueError("wrong-DOP evaluation requires another sequence as donor")
        dop = _encode_dop(donor, device, tile_batch_size, resample_factor)

    baseline, _ = _predict(model, images, device, dop, use_sgga=False, use_scale=False)
    unscaled, _ = _predict(model, images, device, dop, use_sgga=True, use_scale=False)
    scaled, scales = _predict(model, images, device, dop, use_sgga=True, use_scale=True)
    result = {
        "sequence": str(sequence), "sampled_frames": len(source_ids),
        "source_frame_ids": source_ids.tolist(), "dop_mode": dop_mode,
        "dop_view_size_px": [dop["image_hw"][1], dop["image_hw"][0]],
        "dop_gsd_m_per_pixel": dop["gsd"],
        "dop_resample_factor": resample_factor,
        "LoGeR_star": metrics(baseline, target)[0],
        "SGGA_R2LA_unscaled": metrics(unscaled, target)[0],
        "SGSA_metric": metrics(scaled, target)[0],
        "predicted_metric_scale_per_window": scales,
    }
    output.mkdir(parents=True, exist_ok=True)
    name = "_".join(sequence.parts[-2:])
    (output / f"{name}.json").write_text(json.dumps(result, indent=2))
    aligned = []
    for trajectory in (baseline, unscaled, scaled):
        rigid = rigid_align(trajectory, target)
        similarity, _ = sim3_align(trajectory, target)
        aligned.append((rigid, similarity))
    figure, axes = plt.subplots(1, 2, figsize=(14, 6), constrained_layout=True)
    for axis, column, title in ((axes[0], 0, "SE(3) aligned"),
                                (axes[1], 1, "Sim(3) aligned")):
        axis.plot(target[:, 0], target[:, 1], "k--", lw=2, label="GT")
        for trajectory, color, label in zip(aligned, ("#4c78a8", "#999999", "#e45756"),
                                            ("LoGeR*", "SGGA/R2LA", "SGSA metric")):
            axis.plot(trajectory[column][:, 0], trajectory[column][:, 1],
                      color=color, lw=1.4, label=label)
        stride = max(1, len(source_ids) // 12)
        for frame_idx in range(0, len(source_ids), stride):
            axis.annotate(str(int(source_ids[frame_idx])), target[frame_idx, :2], fontsize=7)
        axis.set_title(title)
        axis.set_xlabel("X (m)")
        axis.set_ylabel("Y (m)")
        axis.axis("equal")
        axis.grid(alpha=0.25)
        axis.legend()
    figure.suptitle(
        f"{name} | {len(source_ids)} frames | {dop_mode} DOP\n"
        f"DOP View (Satellite Encoder input): {dop['image_hw'][1]} x {dop['image_hw'][0]} px"
        f" | GSD {dop['gsd']:.4f} m/px\n"
        f"ATE SE(3): LoGeR* {result['LoGeR_star']['se3_ate_rmse_m']:.2f} m | "
        f"SGGA/R2LA {result['SGGA_R2LA_unscaled']['se3_ate_rmse_m']:.2f} m | "
        f"SGSA {result['SGSA_metric']['se3_ate_rmse_m']:.2f} m\n"
        f"ATE Sim(3): LoGeR* {result['LoGeR_star']['sim3_ate_rmse_m']:.2f} m | "
        f"SGGA/R2LA {result['SGGA_R2LA_unscaled']['sim3_ate_rmse_m']:.2f} m | "
        f"SGSA {result['SGSA_metric']['sim3_ate_rmse_m']:.2f} m",
        fontsize=11,
    )
    figure.savefig(output / f"{name}.png", dpi=180)
    plt.close(figure)
    print(json.dumps({"sequence": name, "frames": len(source_ids),
                      "LoGeR_star": result["LoGeR_star"],
                      "SGGA_R2LA_unscaled": result["SGGA_R2LA_unscaled"],
                      "SGSA_metric": result["SGSA_metric"],
                      "scales": scales}, indent=2), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--split", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--frames", type=int, nargs="+", default=[64, 256])
    parser.add_argument("--sequences", nargs="*", default=None)
    parser.add_argument("--dop-mode", choices=("correct", "wrong", "zero"), default="correct")
    parser.add_argument("--resample-factor", type=float, default=1.0)
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text())
    checkpoint = args.checkpoint or str(Path(config["output"]) / "best.pt")
    split = json.loads(Path(args.split or config["split_file"]).read_text())
    sequences = [Path(path) for path in (args.sequences or split["val"])]
    device = torch.device(args.device or config["device"])
    model = _load_model(config, checkpoint, device)
    for index, frames in enumerate(args.frames):
        output = Path(config["output"]) / (
            f"eval_{'full' if frames <= 0 else frames}_{args.dop_mode}_resample{args.resample_factor:g}")
        for seq_index, sequence in enumerate(sequences):
            donor = sequences[(seq_index + 1) % len(sequences)] if len(sequences) > 1 else None
            evaluate(sequence, model, device, frames, output, args.dop_mode,
                     donor=donor, tile_batch_size=int(config.get("tile_batch_size", 4)),
                     resample_factor=args.resample_factor)


if __name__ == "__main__":
    main()
