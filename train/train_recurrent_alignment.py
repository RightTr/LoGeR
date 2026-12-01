"""Jointly train recurrent SAH and satellite-guided long-sequence geometry."""

import argparse
import json
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader, Subset

from loger.datasets import MovingDroneDataset
from loger.models.pi3 import Pi3
from loger.models.satellite_encoder import SatelliteEncoder
from train.sah_loss import (crop_geometry, long_sequence_geometry_loss,
                            overlap_consistency_loss, recurrent_alignment_loss)
from train.train_alternating_satellite import scene_balanced_sampler


def make_dataset(paths, config, sample_frames, stride):
    return MovingDroneDataset(
        sequence_paths=paths, output="training", mode="window",
        window_size=sample_frames, stride=stride, frame_step=1,
        image_size=tuple(config["image_size"]),
        satellite_crop_max_side=int(config["satellite_crop_max_side"]),
        dop_year=config.get("dop_year"))


def donor_crop(path, height, width):
    from PIL import Image
    with Image.open(path) as image:
        left = (image.width - width) // 2
        top = (image.height - height) // 2
    return left, top, left + width, top + height


def encode_satellite(encoder, batch, device, wrong_dop=None):
    box = tuple(int(value) for value in batch["satellite_crop_box"][0])
    correct = encoder.encode_path(batch["satellite_dop_path"][0], device, box)
    if wrong_dop is None:
        return correct
    height, width = box[3] - box[1], box[2] - box[0]
    wrong = encoder.encode_path(wrong_dop, device, donor_crop(wrong_dop, height, width))
    wrong["coords"] = correct["coords"]
    return wrong


def forward_loss(model, encoder, batch, device, config, steps=4, recurrence="full",
                 wrong_dop=None, teacher=None):
    encoded = encode_satellite(encoder, batch, device, wrong_dop)
    crop_center, crop_span = crop_geometry(batch, device)
    prediction = model(
        batch["rgb"].to(device), satellite_features=encoded["features"],
        satellite_coords=encoded["coords"], satellite_grid_size=encoded["grid_size"],
        window_size=int(config["window_size"]), overlap_size=int(config["overlap_size"]),
        sah_steps=steps, sah_recurrence=recurrence, num_iterations=1, no_detach=True,
        se3=True, satellite_center_xy=crop_center, satellite_span_xy=crop_span)
    with torch.autocast("cuda", enabled=False):
        sah = recurrent_alignment_loss(prediction["alignment_chunks"], batch,
                                       teacher=teacher, detach_geometry=True)
        geometry = long_sequence_geometry_loss(prediction, batch)
        overlap = overlap_consistency_loss(prediction["alignment_chunks"])
        sah["sah_total"] = sah["total"]
        sah["camera_total"] = geometry["camera"]
        sah["dense_total"] = geometry["dense"]
        sah["overlap_total"] = overlap
        sah["shape"] = geometry["shape"]
        sah["sim3_center_m"] = geometry["sim3_center_m"]
        sah["total"] = (float(config["lambda_sah"]) * sah["sah_total"] +
                        float(config["lambda_camera"]) * geometry["camera"] +
                        float(config["lambda_dense"]) * geometry["dense"] +
                        float(config["lambda_overlap"]) * overlap)
        return sah


def first_chunk(batch, frames):
    sample = dict(batch)
    for key in ("rgb", "depth", "K", "poses", "absolute_poses", "frame_ids", "timestamps"):
        sample[key] = batch[key][:, :frames]
    return sample


@torch.no_grad()
def validate(model, encoder, loader, device, config):
    model.eval()
    multi_chunk = int(config["sample_frames"]) > int(config["window_size"])
    conditions = [("correct_4", 4, "full", None),
                  ("correct_1", 1, "full", None),
                  ("wrong_4", 4, "full", config["wrong_dop"])]
    if multi_chunk:
        conditions += [("independent_4", 4, "independent", None),
                       ("state_4", 4, "state", None),
                       ("single_chunk_4", 4, "full", None)]
    condition_steps = {name: steps for name, steps, _, _ in conditions}
    totals = {name: [] for name, *_ in conditions}
    shapes = {name: [] for name in totals}
    dense = {name: [] for name in totals}
    traces = {name: [] for name in totals}
    for batch in loader:
        teacher = None
        for name, steps, recurrence, wrong in conditions:
            sample = first_chunk(batch, int(config["window_size"])) if name == "single_chunk_4" else batch
            with torch.autocast("cuda", dtype=torch.bfloat16):
                result = forward_loss(model, encoder, sample, device, config, steps,
                                      recurrence=recurrence, wrong_dop=wrong,
                                      teacher=teacher)
            if teacher is None:
                teacher = result["teacher"]
            totals[name].append(float(result["total"]))
            shapes[name].append(float(result["sim3_center_m"]))
            dense[name].append(float(result["dense_total"]))
            traces[name].append([{key: float(value) for key, value in item.items()}
                                 for item in result["iterations"]])
    model.train()
    metrics = {}
    for name in totals:
        iteration_means = [{key: sum(trace[index][key] for trace in traces[name]) /
                            len(traces[name]) for key in traces[name][0][index]}
                           for index in range(len(traces[name][0]))]
        metrics[name] = {"loss": sum(totals[name]) / len(totals[name]),
                         "sim3_center_m": sum(shapes[name]) / len(shapes[name]),
                         "dense_loss": sum(dense[name]) / len(dense[name]),
                         "last_center_m": iteration_means[-1]["center_m"],
                         "iterations": iteration_means,
                         "per_chunk": iteration_means[condition_steps[name] - 1::condition_steps[name]]}
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--sample-frames", type=int)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--initial-sah-checkpoint", type=Path)
    parser.add_argument("--train-joint-blocks", type=int)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    if args.steps is not None:
        config["steps"] = args.steps
    if args.sample_frames is not None:
        config["sample_frames"] = args.sample_frames
    config["output"] = str(args.output)
    if args.initial_sah_checkpoint is not None:
        config["initial_sah_checkpoint"] = str(args.initial_sah_checkpoint)
    if args.train_joint_blocks is not None:
        config["train_joint_blocks"] = args.train_joint_blocks
    torch.manual_seed(int(config["seed"]))
    device = torch.device(config["device"])
    output = Path(config["output"])
    output.mkdir(parents=True, exist_ok=True)
    split = json.loads(Path(config["split_file"]).read_text())
    sample_frames = int(config["sample_frames"])
    train_ds = make_dataset(split["train"], config, sample_frames,
                            int(config["train_sample_stride"]))
    val_ds = make_dataset(split["val"], config, sample_frames,
                          int(config["sample_stride"]))
    generator = torch.Generator().manual_seed(int(config["seed"]))
    train_loader = DataLoader(
        train_ds, batch_size=1, num_workers=0, pin_memory=True,
        sampler=scene_balanced_sampler(train_ds, generator))
    val_indices = [next(i for i, (path, _) in enumerate(val_ds.index)
                        if path == sequence) for sequence in val_ds.paths]
    val_loader = DataLoader(Subset(val_ds, val_indices), batch_size=1,
                            num_workers=0, pin_memory=True)

    model_config = yaml.safe_load(Path(config["model_config"]).read_text())["model"]
    model_config.pop("se3", None)
    model_config.update(alternating_satellite=True, satellite_injection=True,
                        pi3x=False, pi3x_metric=False,
                        ttt_pre_norm=bool(config["ttt_pre_norm"]),
                        satellite_geometry=False, recurrent_alignment=True,
                        decoder_gradient_checkpointing=True,
                        ttt_gradient_checkpointing=True)
    model = Pi3(**model_config)
    base = torch.load(config["base_checkpoint"], map_location="cpu", mmap=True,
                      weights_only=False)
    incompatible = model.load_state_dict(base["model"], strict=False)
    missing = [key for key in incompatible.missing_keys if not key.startswith("recurrent_sah.")]
    unexpected = [key for key in incompatible.unexpected_keys
                  if not key.startswith("satellite_geometry")]
    if missing or unexpected:
        raise RuntimeError(f"Satellite checkpoint mismatch: missing={missing}, unexpected={incompatible.unexpected_keys}")
    print(f"Loaded Satellite LoGeR checkpoint {config['base_checkpoint']}; "
          f"new SAH tensors={len(incompatible.missing_keys)}", flush=True)
    del base
    if config.get("initial_sah_checkpoint") and args.resume is None:
        initial = torch.load(config["initial_sah_checkpoint"], map_location="cpu",
                             weights_only=False)
        model.recurrent_sah.load_state_dict(initial["sah"])
    model.requires_grad_(False)
    model.recurrent_sah.requires_grad_(True)
    model.satellite_fusion.requires_grad_(True)
    model.satellite_feature_injection.requires_grad_(True)
    if int(config["train_joint_blocks"]) > 0:
        for block in model.alternating_satellite.joint_blocks[-int(config["train_joint_blocks"]):]:
            block.requires_grad_(True)
    satellite_trainables = [model.satellite_fusion, model.satellite_feature_injection]
    if int(config["train_joint_blocks"]) > 0:
        satellite_trainables += list(model.alternating_satellite.joint_blocks[-int(config["train_joint_blocks"]):])
    model.to(device).train()
    encoder = SatelliteEncoder(pretrained=True).to(device).eval()
    optimizer = torch.optim.AdamW([
        {"params": model.recurrent_sah.parameters(), "lr": float(config["sah_learning_rate"])},
        {"params": model.satellite_fusion.parameters(),
         "lr": float(config["satellite_learning_rate"])},
        {"params": model.satellite_feature_injection.parameters(),
         "lr": float(config["satellite_learning_rate"])},
        {"params": (p for p in model.alternating_satellite.joint_blocks.parameters()
                    if p.requires_grad),
         "lr": float(config["joint_learning_rate"])}],
        weight_decay=float(config["weight_decay"]))
    first_step = 0
    best = float("inf")
    if args.resume is not None:
        state = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.recurrent_sah.load_state_dict(state["sah"])
        model.satellite_fusion.load_state_dict(state["fusion"])
        model.satellite_feature_injection.load_state_dict(state["injection"])
        model.alternating_satellite.joint_blocks.load_state_dict(state["joint"])
        optimizer.load_state_dict(state["optimizer"])
        first_step, best = state["step"], state["best"]
    calibration_steps = int(config["calibration_steps"])
    for module in satellite_trainables:
        module.requires_grad_(first_step >= calibration_steps)
    iterator = iter(train_loader)
    for step in range(first_step + 1, int(config["steps"]) + 1):
        if step == calibration_steps + 1:
            for module in satellite_trainables:
                module.requires_grad_(True)
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(train_loader)
            batch = next(iterator)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            result = forward_loss(model, encoder, batch, device, config,
                                  steps=int(config["sah_steps"]))
        result["total"].backward()
        grad = torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad], 1.0)
        optimizer.step()
        if step % 10 == 0 or step == first_step + 1:
            print(f"step={step}/{config['steps']} loss={float(result['total']):.5f} "
                  f"camera={float(result['camera_total']):.5f} "
                  f"dense={float(result['dense_total']):.5f} "
                  f"overlap={float(result['overlap_total']):.5f} "
                  f"sah={float(result['sah_total']):.5f} "
                  f"center_m={float(result['iterations'][-1]['center_m']):.2f} "
                  f"geo_xy_m={float(result['iterations'][-1]['dense_xy_m']):.2f} "
                  f"log_scale={float(result['iterations'][-1]['log_scale']):.4f} "
                  f"delta_scale={float(result['iterations'][-1]['delta_log_scale']):.4f} "
                  f"grad={float(grad):.2f}", flush=True)
        if step % int(config["validate_every"]) == 0 or step == int(config["steps"]):
            metrics = validate(model, encoder, val_loader, device, config)
            (output / f"validation_step_{step:04d}.json").write_text(json.dumps(
                {"step": step, "metrics": metrics,
                 "crop_policy": "gt_oracle_development_only"}, indent=2))
            state = {"sah": model.recurrent_sah.state_dict(),
                     "fusion": model.satellite_fusion.state_dict(),
                     "injection": model.satellite_feature_injection.state_dict(),
                     "joint": model.alternating_satellite.joint_blocks.state_dict(),
                     "optimizer": optimizer.state_dict(), "step": step,
                     "best": min(best, metrics["correct_4"]["loss"]),
                     "config": config}
            torch.save(state, output / "latest.pt")
            if metrics["correct_4"]["loss"] < best:
                best = metrics["correct_4"]["loss"]
                torch.save(state, output / "best.pt")
            print(f"validation step={step} {metrics}", flush=True)
    train_ds.close()
    val_ds.close()


if __name__ == "__main__":
    main()
