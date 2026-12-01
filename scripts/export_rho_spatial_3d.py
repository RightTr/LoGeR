"""Export a standalone interactive 3D UAV cloud viewer over the DOP crop."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
import plotly.graph_objects as go
from plotly.offline import plot
import torch
import yaml

from loger.datasets import MovingDroneDataset
from loger.models.pi3 import Pi3
from loger.models.satellite_encoder import SatelliteEncoder
from scripts.visualize_satellite_comparison import reconstruct


def dop_mesh(sample, z):
    box = sample["satellite_crop_box"].tolist()
    bounds = sample["satellite_dop_bounds"].numpy()
    size = sample["satellite_dop_size_hw"].numpy()
    gsd_x = (bounds[2] - bounds[0]) / (size[1] - 1)
    gsd_y = (bounds[3] - bounds[1]) / (size[0] - 1)
    with Image.open(sample["satellite_dop_path"]) as image:
        crop = image.convert("RGB").crop(tuple(box)).resize((128, 128))
    rgb = np.asarray(crop)
    x = bounds[0] + (box[0] + np.linspace(0, box[2] - box[0] - 1, 128)) * gsd_x
    y = bounds[3] - (box[1] + np.linspace(0, box[3] - box[1] - 1, 128)) * gsd_y
    xx, yy = np.meshgrid(x, y)
    grid = np.arange(128 * 128).reshape(128, 128)
    a = grid[:-1, :-1].ravel()
    b = grid[:-1, 1:].ravel()
    c = grid[1:, :-1].ravel()
    d = grid[1:, 1:].ravel()
    return go.Mesh3d(
        x=xx.ravel(), y=yy.ravel(), z=np.full(xx.size, z),
        i=np.concatenate((a, b)), j=np.concatenate((b, d)),
        k=np.concatenate((c, c)),
        vertexcolor=[f"rgb({r},{g},{bl})" for r, g, bl in rgb.reshape(-1, 3)],
        flatshading=False, lighting=dict(ambient=1, diffuse=0),
        name="DOP reference plane", showlegend=True, hoverinfo="skip")


def run_model(name, config_path, checkpoint_path, sample, gt_poses, encoded, device):
    config = yaml.safe_load(config_path.read_text())
    model_config = yaml.safe_load(Path(config["model_config"]).read_text())["model"]
    model_config.pop("se3", None)
    model_config.update(alternating_satellite=True, satellite_injection=True,
                        satellite_geometry=True,
                        recurrent_rho=bool(config.get("recurrent_rho", False)),
                        satellite_injection_mode=config.get("satellite_injection_mode", "original"))
    model = Pi3(**model_config)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", mmap=True, weights_only=False)
    model.load_state_dict(checkpoint["model"], strict=True)
    step = checkpoint["step"]
    del checkpoint
    model.to(device).eval()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        prediction = model(
            sample["rgb"][None].to(device),
            satellite_features=encoded["features"],
            satellite_coords=encoded["coords"],
            satellite_grid_size=encoded["grid_size"],
            window_size=int(config["window_size"]),
            overlap_size=int(config["overlap_size"]),
            num_iterations=1, se3=True, no_detach=True)
    result = reconstruct(prediction, sample, gt_poses, point_stride=16)
    del prediction, model
    torch.cuda.empty_cache()
    print(f"{name} step={step}: Sim(3) ATE={result['sim3_rmse']:.3f} m", flush=True)
    return result, step


def make_html(models, sample, output):
    low_z = min(np.quantile(result["cloud"][:, 2], .02) for result, _ in models.values()) - 6
    traces = [dop_mesh(sample, low_z)]
    colors = {"Original 6k": "#ffffff", "Rho Only": "#fb7185",
              "Spatial D36": "#38bdf8", "Joint": "#facc15"}
    gt = next(iter(models.values()))[0]["gt"]
    traces.append(go.Scatter3d(x=gt[:, 0], y=gt[:, 1], z=gt[:, 2],
                               mode="lines", line=dict(color="#111827", width=7),
                               name="GT camera track", visible=True))
    model_trace_indices = {}
    summary = []
    for name, (result, step) in models.items():
        cloud = result["cloud"]
        rgb = np.clip(result["colors"] * 255, 0, 255).astype(np.uint8)
        if len(cloud) > 80000:
            index = np.linspace(0, len(cloud) - 1, 80000).astype(int)
            cloud, rgb = cloud[index], rgb[index]
        first_index = len(traces)
        traces.append(go.Scatter3d(
            x=cloud[:, 0], y=cloud[:, 1], z=cloud[:, 2],
            mode="markers", marker=dict(size=1.4, opacity=.85,
                                        color=[f"rgb({r},{g},{b})" for r, g, b in rgb]),
            name=f"{name} RGB cloud", visible=name == "Original 6k",
            hoverinfo="skip"))
        track = result["sim3"]
        traces.append(go.Scatter3d(
            x=track[:, 0], y=track[:, 1], z=track[:, 2],
            mode="lines+markers", line=dict(color=colors.get(name, "#facc15"), width=7),
            marker=dict(size=2), name=f"{name} camera track",
            visible=name == "Original 6k"))
        model_trace_indices[name] = (first_index, first_index + 1)
        summary.append(dict(model=name, step=step,
                            sim3_ate_m=result["sim3_rmse"],
                            displayed_points=len(cloud)))
    buttons = []
    for name, indices in model_trace_indices.items():
        visible = [index < 2 or index in indices for index in range(len(traces))]
        buttons.append(dict(label=name, method="update", args=[{"visible": visible}]))
    fig = go.Figure(data=traces)
    fig.update_layout(
        title="120-frame UAV reconstruction over DOP · GT Sim(3) aligned for shape comparison",
        paper_bgcolor="#0b1220", plot_bgcolor="#0b1220", font=dict(color="#e5e7eb"),
        scene=dict(xaxis_title="East (m)", yaxis_title="North (m)",
                   zaxis_title="Height (m)", aspectmode="data",
                   bgcolor="#0b1220"),
        margin=dict(l=0, r=0, t=85, b=0),
        updatemenus=[dict(type="buttons", direction="right", x=.02, y=1.08,
                          buttons=buttons, showactive=True)],
        legend=dict(x=.01, y=.98),
    )
    chart = plot(fig, output_type="div", include_plotlyjs=True,
                 config={"scrollZoom": True, "displaylogo": False})
    rows = "".join(f"<tr><td>{item['model']}</td><td>{item['step']}</td>"
                   f"<td>{item['sim3_ate_m']:.3f}</td><td>{item['displayed_points']:,}</td></tr>"
                   for item in summary)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        "<!doctype html><meta charset='utf-8'><title>Satellite LoGeR 3D comparison</title>"
        "<style>body{margin:0;background:#0b1220;color:#e5e7eb;font:15px system-ui}"
        "header{padding:12px 24px}table{border-collapse:collapse}td,th{padding:5px 16px;"
        "border-bottom:1px solid #334155;text-align:left}small{color:#94a3b8}</style>"
        "<header><h2>Satellite LoGeR · 3D comparison</h2>"
        "<p>Drag to orbit; scroll to zoom. Choose a model above the scene.</p>"
        "<small>DOP is a flat RGB reference plane; its height is only for display. "
        "Point clouds and tracks use one GT Sim(3) fit per model, so this view assesses "
        "reconstruction shape, not direct geographic localization.</small>"
        "<table><tr><th>Model</th><th>Step</th><th>Sim(3) ATE (m)</th>"
        "<th>Displayed points</th></tr>" + rows + "</table></header>" + chart)
    output.with_suffix(".json").write_text(json.dumps(summary, indent=2))
    print(f"Saved {output}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sequence", type=Path, default=Path(
        "/mnt/Data/RIght/MovingDrone_Tiles/rural1/tile01"))
    parser.add_argument("--frames", type=int, default=120)
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--output", type=Path, default=Path(
        "runs/satellite_rho_spatial/preview_gpu1/reconstruction_3d.html"))
    parser.add_argument("--include-joint", action="store_true")
    args = parser.parse_args()
    dataset = MovingDroneDataset(
        sequence_paths=[args.sequence], output="training", mode="window",
        window_size=args.frames, stride=1, frame_step=1, image_size=(252, 448),
        satellite_crop_max_side=1036)
    sample = dataset[0]
    ids = sample["frame_ids"].tolist()
    gt_poses = np.stack([dataset.load_poses(args.sequence)[frame_id][0]
                         for frame_id in ids]).astype(np.float64)
    dataset.close()
    device = torch.device(args.device)
    encoder = SatelliteEncoder(pretrained=True).to(device).eval()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        encoded = encoder.encode_path(sample["satellite_dop_path"], device,
                                      tuple(int(v) for v in sample["satellite_crop_box"]))
    specs = [
        ("Original 6k", Path("configs/alternating_satellite_se3_from5k.yaml"),
         Path("runs/cross3r_dense_joint_se3_from5k/latest.pt")),
        ("Rho Only", Path("configs/rho_only_1k.yaml"),
         Path("runs/satellite_rho_spatial/rho_only/latest.pt")),
        ("Spatial D36", Path("configs/spatial_d36_1k.yaml"),
         Path("runs/satellite_rho_spatial/spatial_d36/best.pt")),
    ]
    if args.include_joint:
        specs.append(("Joint", Path("configs/joint_rho_spatial_1k.yaml"),
                      Path("runs/satellite_rho_spatial/joint_rho_spatial/best.pt")))
    models = {name: run_model(name, config, checkpoint, sample, gt_poses,
                              encoded, device) for name, config, checkpoint in specs}
    make_html(models, sample, args.output)


if __name__ == "__main__":
    main()
