"""Train the two Satellite-Guided Scale Attention stages."""

from __future__ import annotations

import json
import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from loger.datasets import MovingDroneDataset
from loger.models.pi3 import Pi3
from loger.models.satellite_encoder import SatelliteEncoder
from train.loss import LoGeRLoss, satellite_scale_losses


def _dataset(paths, config, shuffle):
    dataset = MovingDroneDataset(
        sequence_paths=paths, output="training", mode="window",
        window_size=int(config["window_size"]), stride=int(config["sample_stride"]),
        frame_step=1, image_size=tuple(config["image_size"]),
    )
    loader = DataLoader(dataset, batch_size=1, shuffle=shuffle, num_workers=0,
                        pin_memory=torch.cuda.is_available(),
                        generator=torch.Generator().manual_seed(int(config["seed"])))
    return dataset, loader


def _dop_metadata(sequence: Path):
    meta = json.loads((sequence / "meta.json").read_text())
    dops = list(meta["dops"].values())
    if len(dops) != 1:
        raise ValueError(f"Expected one DOP source in {sequence}/meta.json, got {len(dops)}")
    with Image.open(sequence / "dop_view.jpg") as image:
        width, height = image.size
    return (height, width), float(dops[0]["gsd"])


def _encode_satellite(paths, device, tile_batch_size):
    encoder = SatelliteEncoder(pretrained=True, tile_batch_size=tile_batch_size).to(device).eval()
    cache = {}
    unique = sorted({Path(path) for path in paths})
    for index, sequence in enumerate(unique, 1):
        feature = encoder.encode_path(sequence / "dop_view.jpg", device).cpu().half()
        image_hw, gsd = _dop_metadata(sequence)
        cache[str(sequence)] = {"features": feature, "image_hw": image_hw, "gsd": gsd}
        print(f"DOP {index}/{len(unique)}: {sequence} {image_hw}, GSD={gsd:.8f}", flush=True)
    del encoder
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return cache


def _load_model(config, device):
    model_config = yaml.safe_load(Path(config["model_config"]).read_text())["model"]
    model_config.pop("se3", None)
    model_config.update(
        sgga_enabled=True,
        r2la_enabled=True,
        scale_enabled=True,
        scale_feedback=bool(config["scale_feedback"]),
        decoder_gradient_checkpointing=True,
        ttt_gradient_checkpointing=False,
    )
    model = Pi3(**model_config)
    state = torch.load(config["loger_checkpoint"], map_location="cpu", weights_only=True)
    model.load_state_dict(state.get("model_state_dict", state.get("state_dict", state)), strict=True)

    adapter_path = config.get("initial_adapter_checkpoint")
    if adapter_path:
        adapter = torch.load(adapter_path, map_location="cpu", weights_only=False)
        model.sgga.load_state_dict(adapter["sgga"], strict=True)
        model.r2la.load_state_dict(adapter["r2la"], strict=True)
        if "sgst" in adapter:
            model.sgst.load_state_dict(adapter["sgst"], strict=True)

    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for parameter in model.sgst.parameters():
        parameter.requires_grad_(True)
    if config["stage"] == 2:
        for module in (model.sgga, model.r2la):
            for parameter in module.parameters():
                parameter.requires_grad_(True)
    model.to(device).train()
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    return model, parameters


def _forward(model, batch, cache, device, config):
    sequence = batch["sequence"][0]
    dop = cache[sequence]
    return model(
        batch["rgb"].to(device, non_blocking=True),
        satellite_features=dop["features"].to(device, non_blocking=True),
        satellite_image_hw=torch.tensor([dop["image_hw"]], device=device),
        satellite_gsd=torch.tensor([dop["gsd"]], device=device),
        window_size=int(config["window_size"]),
        overlap_size=int(config["overlap_size"]),
        num_iterations=1,
        no_detach=True,
    )


def _losses(prediction, batch, device, geometry_criterion, config, dop):
    targets = {
        "depth": batch["depth"].to(device, non_blocking=True),
        "intrinsics": batch["K"].to(device, non_blocking=True),
        "poses": batch["poses"].to(device, non_blocking=True),
    }
    geometry = geometry_criterion(prediction, targets)
    scale = satellite_scale_losses(
        prediction, targets, dop["gsd"],
        float(config["lambda_scale"]),
        float(config["lambda_metric_points"]),
        float(config["lambda_metric_translation"]),
    )
    total = float(config["lambda_original_geometry"]) * geometry["total"] + scale["total"]
    scale = {key: value for key, value in scale.items() if key != "total"}
    return {"total": total, "scale_total": total -
            float(config["lambda_original_geometry"]) * geometry["total"],
            **{f"geometry_{k}": v for k, v in geometry.items()}, **scale}


@torch.no_grad()
def _validate(model, loader, cache, device, criterion, config, max_steps):
    model.eval()
    totals = {}
    count = 0
    scale_errors = []
    sequences = sorted(str(path) for path in loader.dataset.paths)
    quota = {sequence: max_steps // len(sequences) for sequence in sequences}
    for sequence in sequences[:max_steps % len(sequences)]:
        quota[sequence] += 1
    used = {sequence: 0 for sequence in sequences}
    for batch in loader:
        sequence = batch["sequence"][0]
        if max_steps > 0 and used[sequence] >= quota[sequence]:
            continue
        dop = cache[sequence]
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                            enabled=device.type == "cuda"):
            prediction = _forward(model, batch, cache, device, config)
            values = _losses(prediction, batch, device, criterion, config, dop)
        for key, value in values.items():
            totals[key] = totals.get(key, 0.0) + float(value)
        scale_errors.append(float(values["scale_relative_error"]))
        used[sequence] += 1
        count += 1
        if max_steps > 0 and count >= max_steps:
            break
    model.train()
    result = {key: value / max(count, 1) for key, value in totals.items()}
    result["scale_relative_error_std"] = float(np.std(scale_errors)) if scale_errors else 0.0
    result["evaluated_windows"] = count
    return result


def train(config):
    seed = int(config["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    output = Path(config["output"])
    output.mkdir(parents=True, exist_ok=True)
    shutil.copy2(config["config_path"], output / "config.yaml")
    shutil.copy2(config["split_file"], output / "split.json")
    split = json.loads(Path(config["split_file"]).read_text())
    train_ds, train_loader = _dataset(split["train"], config, True)
    val_ds, val_loader = _dataset(split["val"], config, False)
    device = torch.device(config["device"])
    cache = _encode_satellite([*split["train"], *split["val"]], device,
                              int(config["tile_batch_size"]))
    model, parameters = _load_model(config, device)
    criterion = LoGeRLoss(float(config["lambda_global"]),
                          float(config["lambda_rotation"]),
                          float(config["lambda_translation"]))
    if config["stage"] == 2:
        scale_parameters = list(model.sgst.parameters())
        geometry_parameters = list(model.sgga.parameters()) + list(model.r2la.parameters())
        groups = [
            {"params": scale_parameters, "lr": float(config["scale_learning_rate"])},
            {"params": geometry_parameters, "lr": float(config["attention_learning_rate"])},
        ]
        parameters = scale_parameters + geometry_parameters
    else:
        groups = parameters
    optimizer = torch.optim.AdamW(groups, lr=float(config["learning_rate"]),
                                  weight_decay=float(config["weight_decay"]))
    writer = SummaryWriter(output / config.get("tensorboard_dir", "tensorboard"))
    best = float("inf")
    validations = []
    quick_validation_steps = int(config.get("quick_val_steps", 24))
    quick_validate_every = int(config.get("quick_validate_every", 100))
    full_validate_every = int(config["validate_every"])

    def save_state(step, validation=None):
        state = {"sgga": model.sgga.state_dict(), "r2la": model.r2la.state_dict(),
                 "sgst": model.sgst.state_dict(), "optimizer": optimizer.state_dict(),
                 "step": step, "config": config}
        if validation is not None:
            state["val"] = validation
        torch.save(state, output / "latest.pt")
        return state

    def validate(step, max_steps):
        nonlocal best
        result = _validate(model, val_loader, cache, device, criterion, config, max_steps)
        result["step"] = step
        result["validation_type"] = "full" if max_steps == 0 else "quick"
        for key, value in result.items():
            if isinstance(value, (int, float)):
                writer.add_scalar(f"val/{key}", value, step)
        validations.append(result)
        if max_steps == 0 and result["total"] < best:
            best = result["total"]
            torch.save(save_state(step, result), output / "best.pt")
        print(f"SGSA stage{config['stage']} {result['validation_type']} val step={step}: "
              f"loss={result['total']:.5f}, scale={result['scale']:.5f}, "
              f"relative_error={result['scale_relative_error']:.4f}, "
              f"windows={result['evaluated_windows']}", flush=True)

    started = time.time()
    iterator = iter(train_loader)
    for step in range(1, int(config["steps"]) + 1):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(train_loader)
            batch = next(iterator)
        sequence = batch["sequence"][0]
        dop = cache[sequence]
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                            enabled=device.type == "cuda"):
            prediction = _forward(model, batch, cache, device, config)
            values = _losses(prediction, batch, device, criterion, config, dop)
        if not torch.isfinite(values["total"]):
            raise RuntimeError(f"Non-finite loss at step {step}")
        values["total"].backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0)
        optimizer.step()
        for key, value in values.items():
            writer.add_scalar(f"train/{key}", value.detach() if torch.is_tensor(value) else value, step)
        writer.add_scalar("train/grad_norm", grad_norm, step)
        if device.type == "cuda":
            writer.add_scalar("train/gpu_peak_gb",
                              torch.cuda.max_memory_allocated(device) / 1024**3, step)

        if step % full_validate_every == 0 or step == int(config["steps"]):
            validate(step, int(config.get("val_steps", 0)))
            save_state(step, validations[-1])
        elif quick_validate_every > 0 and step % quick_validate_every == 0:
            validate(step, quick_validation_steps)
            save_state(step)

    if not validations or validations[-1]["validation_type"] != "full":
        validate(int(config["steps"]), int(config.get("val_steps", 0)))
        save_state(int(config["steps"]), validations[-1])

    summary = {"stage": int(config["stage"]), "validation_results": validations,
               "best_val_loss": best, "steps": int(config["steps"]),
               "elapsed_seconds": time.time() - started}
    (output / "summary.json").write_text(json.dumps(summary, indent=2))
    writer.close()
    train_ds.close()
    val_ds.close()
    print(f"Finished SGSA stage {config['stage']}: {summary}", flush=True)


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config_path = Path(args.config)
    config = yaml.safe_load(config_path.read_text())
    config["config_path"] = str(config_path)
    train(config)


if __name__ == "__main__":
    main()
