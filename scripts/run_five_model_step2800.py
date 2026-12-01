"""Reproduce the six 24-frame step-2800 scenes with five comparison columns."""

import json
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw


source = Path("runs/cross3r_dense_joint/ablation_best_step2800")
output = source / "five_model_comparison"
output.mkdir(exist_ok=True)
scenes = []
for metrics_path in sorted(source.glob("*/metrics.json")):
    record = json.loads(metrics_path.read_text())
    folder = output / metrics_path.parent.name
    command = [
        sys.executable, "-u", "-m", "scripts.evaluate_satellite_ablation",
        "--checkpoint", str(source / "checkpoint.pt"),
        "--config", "configs/alternating_satellite.yaml",
        "--sequence", record["sequence"],
        "--start-frame", str(record["frame_ids"][0]),
        "--num-frames", "24", "--point-stride", "8",
        "--output", str(folder), "--include-baselines", "--device", "cuda:1",
    ]
    print(f"Evaluating {metrics_path.parent.name}", flush=True)
    subprocess.run(command, check=True)
    scenes.append((metrics_path.parent.name, folder / "ablation_sim3.png"))

rows = []
for name, image_path in scenes:
    with Image.open(image_path) as image:
        image = image.convert("RGB")
        image.thumbnail((3000, 620))
        row = Image.new("RGB", (3000, 660), "white")
        row.paste(image, ((3000 - image.width) // 2, 30))
        ImageDraw.Draw(row).text((12, 8), name, fill="black")
        rows.append(row)
montage = Image.new("RGB", (3000, 660 * len(rows)), "white")
for index, row in enumerate(rows):
    montage.paste(row, (0, 660 * index))
montage.save(output / "six_scenes_montage.jpg", quality=90)
print(f"Saved {output / 'six_scenes_montage.jpg'}", flush=True)
