"""Evaluate the untouched LoGeR checkpoint on a satellite run's validation windows."""

import argparse
import json
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader, Subset

from loger.datasets import MovingDroneDataset
from loger.models.pi3 import Pi3
from train.loss import LoGeRLoss
from train.train_alternating_satellite import (
    batch_loss, geometry_metrics, mean_metrics, select_validation_indices,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--device", default="cuda:1")
    args = parser.parse_args()
    run = args.run
    config = yaml.safe_load((run / "config.yaml").read_text())
    split = json.loads((run / "split.json").read_text())
    expected_windows = json.loads((run / "validation_windows.json").read_text())
    device = torch.device(args.device)

    dataset = MovingDroneDataset(
        sequence_paths=split["val"], output="training", mode="window",
        window_size=24, stride=int(config["sample_stride"]), frame_step=1,
        image_size=tuple(config["image_size"]),
        satellite_crop_max_side=int(config.get("satellite_crop_max_side", 1036)),
        dop_year=config.get("dop_year"),
    )
    indices = select_validation_indices(dataset, int(config["val_windows_per_sequence"]))
    actual_windows = [
        {"sequence": str(dataset.index[index][0]),
         "scene": dataset.index[index][0].parent.name,
         "frame_ids": list(dataset.index[index][1])}
        for index in indices
    ]
    if actual_windows != expected_windows:
        raise ValueError("Validation windows differ from the saved run manifest")
    loader = DataLoader(Subset(dataset, indices), batch_size=1, num_workers=0,
                        pin_memory=True)

    model_config = yaml.safe_load(Path(config["model_config"]).read_text())["model"]
    model_config.pop("se3", None)
    model = Pi3(**model_config)
    checkpoint = torch.load(config["loger_checkpoint"], map_location="cpu", weights_only=True)
    state = checkpoint.get("model_state_dict", checkpoint.get("state_dict", checkpoint))
    model.load_state_dict(state, strict=True)
    del checkpoint, state
    model.to(device).eval()
    criterion = LoGeRLoss(float(config["lambda_global"]),
                          float(config["lambda_rotation"]),
                          float(config["lambda_translation"]))
    records = []
    try:
        with torch.inference_mode():
            for index, batch in enumerate(loader, 1):
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                                    enabled=device.type == "cuda"):
                    prediction = model(
                        batch["rgb"].to(device, non_blocking=True),
                        window_size=int(config["window_size"]),
                        overlap_size=int(config["overlap_size"]),
                        num_iterations=1, no_detach=True,
                    )
                    losses = batch_loss(prediction, batch, criterion, device)
                metrics = {key: float(losses[key]) for key in
                           ("total", "local", "pose", "global", "rotation", "translation")}
                metrics.update(geometry_metrics(prediction, batch, losses, device))
                records.append({**actual_windows[index - 1], "metrics": metrics})
                print(f"original validation {index}/{len(loader)}: "
                      f"{batch['scene'][0]} total={metrics['total']:.4f}", flush=True)
                del prediction, losses
    finally:
        dataset.close()

    scenes = sorted({record["scene"] for record in records})
    scene_metrics = {scene: mean_metrics([record for record in records
                                         if record["scene"] == scene]) for scene in scenes}
    sequences = sorted({record["sequence"] for record in records})
    by_sequence = {sequence: mean_metrics([record for record in records
                                          if record["sequence"] == sequence])
                   for sequence in sequences}
    result = {
        "step": "original",
        "model": "original_loger_checkpoint_without_satellite",
        "checkpoint": config["loger_checkpoint"],
        "weight_dtype": "float32_with_bfloat16_autocast",
        "aggregation": "equal_weight_per_scene",
        "summary": mean_metrics([{"metrics": metrics} for metrics in scene_metrics.values()]),
        "by_scene": scene_metrics,
        "by_sequence": by_sequence,
        "windows": records,
    }
    validation_dir = run / "val_monnitor"
    validation_dir.mkdir(exist_ok=True)
    output = validation_dir / "validation_step_original.json"
    temporary = output.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(result, indent=2))
    temporary.replace(output)
    print(f"Saved {output}: {result['summary']}", flush=True)


if __name__ == "__main__":
    main()
