"""Export a Stage-0 GT correspondence overlay without running the model."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from PIL import Image

from loger.datasets import MovingDroneDataset
from train.sat_match import project_uav_queries_to_dop


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="configs/MovingDrone_Tiles/split.json")
    parser.add_argument("--output", default="runs/satellite_match_stage0/gt_queries.png")
    parser.add_argument("--queries", type=int, default=32)
    args = parser.parse_args()
    sequence = json.loads(Path(args.split).read_text())["val"][0]
    dataset = MovingDroneDataset([sequence], output="training", mode="window",
                                 window_size=6, stride=6, frame_step=1,
                                 image_size=(252, 448))
    sample = dataset[0]
    crop = sample["satellite_crop_box"]
    grid_size = ((crop[3] - crop[1]) // 14, (crop[2] - crop[0]) // 14)
    uav_grid = (sample["rgb"].shape[-2] // 14,
                sample["rgb"].shape[-1] // 14)
    count = sample["rgb"].shape[0] * uav_grid[0] * uav_grid[1]
    indices = torch.linspace(0, count - 1, args.queries).long()
    target = project_uav_queries_to_dop(
        sample["depth"][None], sample["K"][None],
        sample["absolute_poses"][None], sample["satellite_dop_bounds"][None],
        sample["satellite_dop_size_hw"][None], crop[None], grid_size,
        indices, uav_grid)
    with Image.open(sample["satellite_dop_path"]) as source:
        image = source.crop(tuple(int(value) for value in crop)).convert("RGB")
    figure, axis = plt.subplots(figsize=(10, 10))
    axis.imshow(image)
    points = (target["grid_xy"][0] + 0.5) * 14
    valid = target["positive_mask"][0]
    axis.scatter(points[valid, 0], points[valid, 1], s=25, c="lime", edgecolors="black")
    for index, point in enumerate(points):
        if valid[index]:
            axis.text(float(point[0]), float(point[1]), str(index), color="yellow", fontsize=7)
    axis.set_title(f"{sequence} · {int(valid.sum())}/{len(valid)} GT queries in crop")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(figure)
    output.with_suffix(".json").write_text(json.dumps({
        "sequence": sequence, "crop_box": crop.tolist(),
        "valid_queries": int(valid.sum()), "query_indices": indices.tolist(),
        "grid_xy": target["grid_xy"][0].tolist(),
        "valid": valid.tolist()}, indent=2))
    dataset.close()
    print(output)


if __name__ == "__main__":
    main()
