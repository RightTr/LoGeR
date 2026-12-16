"""Evaluate absolute geographic errors and correct/wrong/shuffled DOP sensitivity."""
import argparse
import json
from pathlib import Path
from contextlib import nullcontext

import torch
import yaml

from loger.models.satellite_encoder import SatelliteEncoder


def autocast(device):
    return torch.autocast('cuda', dtype=torch.bfloat16) if device.type == 'cuda' else nullcontext()


@torch.no_grad()
def evaluate(model, loader, satellite_encoder, device, config, criterion, max_steps=None, dop_mode='correct', *, indices=None, rows=None):
    from train.train import forward
    was_training = model.training
    model.eval()
    previous_mode = criterion.training
    criterion.eval()
    records = []
    skipped = 0
    limit = int(config['val_steps'] if max_steps is None else max_steps)
    count = min(len(loader.dataset), limit) if limit > 0 else len(loader.dataset)
    selected = indices if indices is not None else validation_indices(len(loader.dataset), count)
    batches = (torch.utils.data.default_collate([loader.dataset[i]]) for i in selected)
    traces = []
    for sample_id, batch in zip(selected, batches):
        with autocast(device):
            prediction = forward(model, batch, satellite_encoder, loader.dataset, device, config, dop_mode)
        prefixes = []
        losses = criterion(prediction, batch, prefix_metrics=prefixes)
        windows = prediction['satellite_windows']
        del prediction
        if not losses['batch_valid']:
            skipped += 1
            print('Invalid validation sequence', batch['sequence'], dop_mode, flush=True)
            continue
        values = {k: float(v) for k, v in losses.items()}
        # Keep the training Prefix metric and the final global-state metric
        # separate: the latter is used for long-rollout model selection.
        final_metrics = prefixes[-1]
        for key in ('camera_xy_rmse_m', 'point_xy_rmse_m', 'point_3d_rmse_m'):
            values[f'prefix_{key}'] = values[key]
            values[f'final_{key}'] = float(final_metrics[key])
        records.append(values)
        if rows is not None:
            rows[sample_id] = values
        trace = []
        for index, (window, metrics) in enumerate(zip(windows, prefixes)):
            end = windows[index + 1]['start'] if index + 1 < len(windows) else window['end']
            row = dict(start=window['start'], end=end, prefix_end=window['end'])
            for key in ('camera_xy_rmse_m', 'point_3d_rmse_m'):
                row[key] = row['prefix_' + key] = float(metrics[key])
                row['online_' + key] = float(metrics['online_' + key])
            trace.append(row)
        del windows
        traces.append(dict(sequence=batch['sequence'][0], frame_ids=batch['frame_ids'].tolist(),
                           protocol=batch['satellite_protocol'][0], windows=trace))
    model.train(was_training)
    criterion.train(previous_mode)
    model._satellite_validation_traces = traces
    return summarize(records, skipped)


def validation_indices(size, count):
    return torch.linspace(0, size - 1, min(size, count)).round().long().tolist()


def summarize(records, skipped=0):
    if not records:
        raise RuntimeError(f'No valid validation sequences (skipped={skipped})')
    result = {k: sum(row[k] for row in records) / len(records) for k in records[0]}
    result['skipped_sequences'] = skipped
    for metric, count_key in (('camera_xy_rmse_m', 'camera_count'),
                              ('point_xy_rmse_m', 'point_count'),
                              ('point_3d_rmse_m', 'point_count')):
        count = sum(row[count_key] for row in records)
        squared = sum(row[metric] ** 2 * row[count_key] for row in records)
        result[count_key] = count
        result[metric] = (squared / max(count, 1)) ** .5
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
    if args.frames: config.update(sequence_length=args.frames, min_sequence_length=args.frames, source_sequence_length=args.frames)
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
