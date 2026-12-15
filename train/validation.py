"""Evaluate absolute geographic errors and correct/wrong/shuffled DOP sensitivity."""
import argparse
import json
from pathlib import Path
from contextlib import nullcontext

import torch
import yaml

from train.loss import LoGeRLoss
from loger.models.satellite_encoder import SatelliteEncoder


def autocast(device):
    return torch.autocast('cuda', dtype=torch.bfloat16) if device.type == 'cuda' else nullcontext()


@torch.no_grad()
def evaluate(model, loader, satellite_encoder, device, config, criterion, max_steps=None, dop_mode='correct'):
    from train.train import forward
    was_training = model.training
    model.eval()
    records = []
    geometry_criterion = LoGeRLoss() if config.get('monitor_geometry', False) else None
    limit = int(config['val_steps'] if max_steps is None else max_steps)
    count = min(len(loader.dataset), limit) if limit > 0 else len(loader.dataset)
    selected = torch.linspace(0, len(loader.dataset) - 1, count).round().long().tolist()
    batches = (torch.utils.data.default_collate([loader.dataset[i]]) for i in selected)
    traces = []
    for index, batch in enumerate(batches):
        with autocast(device):
            prediction = forward(model, batch, satellite_encoder, loader.dataset, device, config, dop_mode)
            losses = criterion(prediction, batch)
        values = {k: float(v) for k, v in losses.items()}
        if geometry_criterion is not None:
            geometry = geometry_criterion(prediction, {
                'depth': batch['depth'].to(device),
                'intrinsics': batch['K'].to(device),
                'poses': batch['poses'].to(device),
            })
            values.update({f'native_geometry_{k}': float(v) for k, v in geometry.items()})
        records.append(values)
        trace = []
        windows = prediction['satellite_windows']
        for index, window in enumerate(windows):
            # Online uses this window's phi; final reprojects the same frames using
            # the last recurrent state. Assign overlap frames to the later chunk.
            end = windows[index + 1]['start'] if index + 1 < len(windows) else window['end']
            count = end - window['start']
            segment = dict(window, end=end,
                           canonical_points=window['canonical_points'][:, :count],
                           canonical_cameras=window['canonical_cameras'][:, :count],
                           camera_poses=window['camera_poses'][:, :count],
                           local_points=window['local_points'][:, :count])
            online = criterion.alignment({'satellite_windows': [segment]}, batch)
            # Prefix uses phi_t against all geometry observed through t; final
            # uses the latest sequence state against the same history.
            prefix = criterion.alignment({'satellite_windows': windows[:index + 1]}, batch)
            final = criterion.final_alignment({'satellite_windows': windows[:index + 1]}, batch)
            trace.append(dict(start=window['start'], end=end,
                              camera_xy_rmse_m=float(final['camera_xy_rmse_m']),
                              point_3d_rmse_m=float(final['point_3d_rmse_m']),
                              online_camera_xy_rmse_m=float(online['camera_xy_rmse_m']),
                              online_point_3d_rmse_m=float(online['point_3d_rmse_m']),
                              prefix_camera_xy_rmse_m=float(prefix['camera_xy_rmse_m']),
                              prefix_point_3d_rmse_m=float(prefix['point_3d_rmse_m']),
                              state_rms=float(window['state_rms']),
                              phi=window['phi'].detach().float().cpu().tolist()))
        traces.append(dict(sequence=batch['sequence'][0], frame_ids=batch['frame_ids'].tolist(),
                           protocol=batch['satellite_protocol'][0], windows=trace))
        if limit > 0 and index + 1 >= limit:
            break
    model.train(was_training)
    model._satellite_validation_traces = traces
    result = {k: sum(row[k] for row in records) / len(records) for k in records[0]}
    for metric, count_key in (('camera_xy_rmse_m', 'camera_count'),
                              ('point_xy_rmse_m', 'point_count'),
                              ('point_3d_rmse_m', 'point_count')):
        count = sum(row[count_key] for row in records)
        squared = sum(row[metric] ** 2 * row[count_key] for row in records)
        result[count_key] = count
        result[metric] = (squared / count) ** .5
    result['alignment_mode'] = 'final_state_full_sequence'
    result['rollout_windows'] = sum(len(t['windows']) for t in traces) / len(traces)
    result['first_window_camera_xy_rmse_m'] = sum(t['windows'][0]['camera_xy_rmse_m'] for t in traces) / len(traces)
    result['last_window_camera_xy_rmse_m'] = sum(t['windows'][-1]['camera_xy_rmse_m'] for t in traces) / len(traces)
    return result



def main():
    from train.train import load_model, make_loader, load_split, build_criterion
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/satellite_cross_sah.yaml')
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output', default=None)
    parser.add_argument('--max-windows', type=int, default=0)
    parser.add_argument('--satellite-mode', choices=('full', 'footprint'))
    parser.add_argument('--frames', type=int)
    parser.add_argument('--window-size', type=int)
    parser.add_argument('--overlap-size', type=int)
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text())
    if args.satellite_mode: config['validation_satellite_mode'] = args.satellite_mode
    if args.frames: config['sequence_length'] = args.frames
    if args.window_size: config['window_size'] = args.window_size
    if args.overlap_size is not None: config['overlap_size'] = args.overlap_size
    device = torch.device(config['device'])
    split = load_split(config)
    dataset, loader, _ = make_loader(split['val'], config)
    satellite_encoder = SatelliteEncoder(pretrained=True, tile_batch_size=int(config['tile_batch_size'])).to(device).eval()
    model = load_model(config, device, args.checkpoint).eval()
    criterion = build_criterion(config)
    results, traces = {}, {}
    for mode in ('correct', 'wrong', 'shuffled'):
        results[mode] = evaluate(model, loader, satellite_encoder, device, config, criterion,
                                 max_steps=args.max_windows, dop_mode=mode)
        traces[mode] = model._satellite_validation_traces
    results = {'protocol': config.get('validation_satellite_mode', 'full'),
               'sequence_length': config.get('sequence_length', config['window_size']),
               'window_size': config['window_size'], 'metrics': results, 'rollout_traces': traces}
    output = Path(args.output or str(Path(config['output']) / 'geographic_evaluation.json'))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))
    dataset.close()


if __name__ == '__main__': main()
