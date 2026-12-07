"""Train the original SGGA + R2LA model with one DDP worker per GPU."""
from __future__ import annotations

import argparse
from datetime import timedelta
import hashlib
import json
import os
import random
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import yaml
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler
from torch.utils.tensorboard import SummaryWriter
from tqdm.auto import tqdm

from loger.datasets import MovingDroneDataset
from loger.models.satellite_encoder import SatelliteEncoder
from train.loss import LoGeRLoss
from train.train_sgga import batch_loss, evaluate, forward, load_model


class SatelliteCache:
    """Rank zero creates FP16 features; workers load a tile on first use."""
    def __init__(self, paths):
        self.paths = paths
        self.values = {}

    def __getitem__(self, sequence):
        if sequence not in self.values:
            self.values[sequence] = torch.load(self.paths[sequence], map_location='cpu', weights_only=True)
        return self.values[sequence]


def build_cache(datasets, directory, device, tile_batch_size):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    encoder = SatelliteEncoder(pretrained=True, tile_batch_size=tile_batch_size).to(device).eval()
    digest = hashlib.sha256(b'dinov2-vits14-reg-LVD142M-fp32-to-fp16-v1')
    for name, value in encoder.state_dict().items():
        digest.update(name.encode())
        digest.update(value.detach().contiguous().cpu().numpy().tobytes())
    root = Path(__file__).resolve().parent.parent
    sources = [root / 'loger/models/satellite_encoder.py', *sorted((root / 'loger/models/dinov2').rglob('*.py'))]
    for path in sources:
        digest.update(path.read_bytes())
    digest.update(str(tile_batch_size).encode())
    version = digest.hexdigest()
    sequences = {str(path): path for dataset in datasets for path in dataset.paths}
    paths = {}
    for index, (sequence, path) in enumerate(sequences.items(), 1):
        image = path / 'dop_view.jpg'
        stat = image.stat()
        key = json.dumps([str(image.resolve()), stat.st_size, stat.st_mtime_ns, version])
        target = directory / (hashlib.sha256(key.encode()).hexdigest() + '.pt')
        if not target.exists():
            features = encoder.encode_path(image, device).cpu().half()
            with tempfile.NamedTemporaryFile(dir=directory, suffix='.tmp', delete=False) as handle:
                temporary = Path(handle.name)
            try:
                torch.save(features, temporary)
                os.replace(temporary, target)
            finally:
                temporary.unlink(missing_ok=True)
        paths[sequence] = str(target)
        print(f'DOP cache {index}/{len(sequences)}: {image}', flush=True)
    del encoder
    torch.cuda.empty_cache()
    return paths


def rng_state(device):
    return {'python': random.getstate(), 'numpy': np.random.get_state(),
            'torch': torch.get_rng_state(), 'cuda': torch.cuda.get_rng_state(device)}


def restore_rng(state, device):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'].cpu())
    torch.cuda.set_rng_state(state['cuda'].cpu(), device)


def save_checkpoint(path, model, optimizer, step, best, val, config, states, epoch, offset):
    state = {'sgga': model.sgga.state_dict(), 'r2la': model.r2la.state_dict(),
             'optimizer': optimizer.state_dict(), 'step': step, 'best': best, 'val': val,
             'config': config, 'rank_rng': states, 'sampler_epoch': epoch, 'sampler_offset': offset}
    tmp = path.with_suffix('.pt.tmp')
    torch.save(state, tmp)
    os.replace(tmp, path)


def write_log(output, record):
    with (output / 'train.log').open('a', encoding='utf-8') as handle:
        handle.write(json.dumps(record) + '\n')


def write_validation(output, writer, step, values, windows):
    record = {'split': 'validation', 'step': step, 'windows': windows, **values}
    write_log(output, record)
    directory = output / 'val'
    directory.mkdir(exist_ok=True)
    (directory / f'step_{step:06d}.json').write_text(
        json.dumps({'step': step, 'windows': windows, 'results': values}, indent=2) + '\n')
    for key, value in values.items():
        writer.add_scalar(f'val/{key}', value, step)


def train(config, resume=None):
    rank = int(os.environ['RANK'])
    local_rank = int(os.environ['LOCAL_RANK'])
    world_size = int(os.environ['WORLD_SIZE'])
    distributed = config['distributed']
    if (not config['sgga_enabled'] or not config['r2la_enabled'] or config['train_only_r2la']
            or config['turn_off_ttt'] or config['turn_off_swa']
            or not config['decoder_gradient_checkpointing'] or config['ttt_gradient_checkpointing']
            or config['precision'] != 'bf16' or not config['validation_rank0_only']
            or distributed['per_gpu_batch_size'] != 1 or distributed['num_workers'] != 0):
        raise ValueError('This trainer uses the original SGGA + R2LA BF16 settings and one window per GPU')
    torch.cuda.set_device(local_rank)
    dist.init_process_group(distributed['backend'], timeout=timedelta(hours=2))
    device = torch.device('cuda', local_rank)
    seed = int(config['seed'])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    output = Path(config['output'])
    if rank == 0:
        output.mkdir(parents=True, exist_ok=True)
        if not resume and ((output / 'latest.pt').exists() or (output / 'best.pt').exists()):
            raise FileExistsError(f'Refusing to overwrite existing run: {output}')
        if not resume:
            shutil.copy2(config['config_path'], output / 'config.yaml')
            shutil.copy2(config['split_file'], output / 'split.json')
    dist.barrier()

    split = json.loads(Path(config['split_file']).read_text())
    dataset_options = dict(output='training', mode='window', window_size=int(config['window_size']),
                           stride=int(config['sample_stride']), frame_step=int(config['frame_step']),
                           image_size=tuple(config['image_size']))
    train_ds = MovingDroneDataset(sequence_paths=split['train'], **dataset_options)
    val_ds = MovingDroneDataset(sequence_paths=split['val'], **dataset_options)
    sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True, seed=seed)
    loader = DataLoader(train_ds, batch_size=int(distributed['per_gpu_batch_size']), sampler=sampler,
                        num_workers=int(distributed['num_workers']), pin_memory=True,
                        generator=torch.Generator().manual_seed(seed + rank))
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=0, pin_memory=True,
                            generator=torch.Generator().manual_seed(seed)) if rank == 0 else None
    cache_paths = [build_cache((train_ds, val_ds), config['satellite_cache_dir'], device,
                               int(config['tile_batch_size'])) if rank == 0 else None]
    dist.broadcast_object_list(cache_paths, src=0)
    cache = SatelliteCache(cache_paths[0])
    model, parameters = load_model(config, device)
    criterion = LoGeRLoss(float(config['lambda_global']), float(config['lambda_rotation']),
                          float(config['lambda_translation']))
    optimizer = torch.optim.AdamW(parameters, lr=float(config['learning_rate']),
                                  weight_decay=float(config['weight_decay']))
    state = torch.load(resume, map_location='cpu', weights_only=False) if resume else None
    if state:
        if len(state['rank_rng']) != world_size:
            raise ValueError('Resume requires the same world size')
        previous = state['config']
        for key in ('seed', 'window_size', 'overlap_size', 'sample_stride', 'frame_step', 'image_size'):
            if previous[key] != config[key]:
                raise ValueError(f'Resume requires the same {key}')
        if json.loads((output / 'split.json').read_text()) != split:
            raise ValueError('Resume requires the same train/validation split')
        model.sgga.load_state_dict(state['sgga'])
        model.r2la.load_state_dict(state['r2la'])
        optimizer.load_state_dict(state['optimizer'])
    ddp = DistributedDataParallel(model, device_ids=[local_rank], broadcast_buffers=False,
                                  find_unused_parameters=distributed['find_unused_parameters'])
    writer = SummaryWriter(output / 'tensorboard') if rank == 0 else None
    start = int(state['step']) if state else 0
    best = float(state['best']) if state else float('inf')
    epoch = int(state['sampler_epoch']) if state else 0
    offset = int(state['sampler_offset']) if state else 0
    random.seed(seed + rank)
    np.random.seed(seed + rank)
    torch.manual_seed(seed + rank)
    torch.cuda.manual_seed(seed + rank)
    initial_val = None
    if not state and rank == 0:
        initial_val = evaluate(model, val_loader, cache, device, config, criterion, int(config['val_steps']))
        best = float(initial_val['total'])
        val_windows = min(len(val_loader), int(config['val_steps'])) if int(config['val_steps']) > 0 else len(val_loader)
        write_validation(output, writer, 0, initial_val, val_windows)
        print(f"{config['variant']}: {len(split['train'])} train / {len(split['val'])} val, initial={initial_val}", flush=True)
    dist.barrier()
    sampler.set_epoch(epoch)
    iterator = iter(loader)
    for _ in range(offset):
        next(iterator)
    if state:
        restore_rng(state['rank_rng'][rank], device)
    else:
        # The baseline can be the best checkpoint, even if every update regresses.
        states = [None] * world_size
        dist.all_gather_object(states, rng_state(device))
        if rank == 0:
            save_checkpoint(output / 'best.pt', model, optimizer, 0, best, initial_val, config, states, epoch, offset)
    started = time.monotonic()
    last_log_time, last_log_step = started, start
    last_val = state.get('val') if state else initial_val
    progress = tqdm(range(start + 1, int(config['steps']) + 1), initial=start,
                    total=int(config['steps']), desc='Training', unit='step', disable=rank != 0)
    for step in progress:
        if offset == len(loader):
            epoch += 1
            offset = 0
            sampler.set_epoch(epoch)
            iterator = iter(loader)
        batch = next(iterator)
        offset += 1
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            prediction = forward(ddp, batch, cache, device, config)
            losses = batch_loss(prediction, batch, criterion, device)
        losses['total'].backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(parameters, float(config['grad_clip']))
        optimizer.step()
        validate = step % int(config['validate_every']) == 0 or step == int(config['steps'])
        if step % int(config['log_every']) == 0 or step == 1 or validate:
            values = torch.stack([losses[key].detach().float() for key in ('total', 'local', 'pose', 'global')])
            dist.all_reduce(values)
            values /= world_size
            peaks = [None] * world_size
            dist.all_gather_object(peaks, torch.cuda.max_memory_allocated(device) / 1024**3)
            if rank == 0:
                now = time.monotonic()
                throughput = (step - last_log_step) * world_size / (now - last_log_time)
                last_log_time, last_log_step = now, step
                sgga_gates = model.sgga.sgga_gates.detach().float().cpu().tolist()
                r2la_gates = model.r2la.region_residual_scale.detach().float().cpu().tolist()
                log = {'split': 'train', 'step': step,
                       **{key: float(value) for key, value in zip(('total', 'local', 'pose', 'global'), values)},
                       'grad_norm': float(grad_norm), 'lr': float(optimizer.param_groups[0]['lr']),
                       'frames': int(config['window_size']), 'world_size': world_size,
                       'windows_per_second': throughput, 'gpu_peak_bytes': [int(peak * 1024**3) for peak in peaks],
                       'sgga_gates': sgga_gates, 'r2la_gates': r2la_gates}
                write_log(output, log)
                progress.set_postfix(loss=f"{log['total']:.4f}", windows_s=f'{throughput:.2f}')
                for key, value in zip(('total', 'local', 'pose', 'global'), values):
                    writer.add_scalar(f'train/{key}', value, step)
                writer.add_scalar('train/grad_norm', grad_norm, step)
                for index, gate in enumerate(model.sgga.sgga_gates):
                    writer.add_scalar(f'train/sgga_gate_{index}', gate.detach(), step)
                for index, gate in enumerate(model.r2la.region_residual_scale):
                    writer.add_scalar(f'train/r2la_gate_{index}', gate.detach(), step)
                for index, peak in enumerate(peaks):
                    writer.add_scalar(f'train/gpu_{index}_peak_gb', peak, step)
                writer.add_scalar('train/windows_per_second', throughput, step)
        save = step % int(config['save_every']) == 0 or validate or step == int(config['steps'])
        improved = False
        if validate:
            if rank == 0:
                last_val = evaluate(model, val_loader, cache, device, config, criterion, int(config['val_steps']))
                val_windows = min(len(val_loader), int(config['val_steps'])) if int(config['val_steps']) > 0 else len(val_loader)
                write_validation(output, writer, step, last_val, val_windows)
                improved = last_val['total'] < best
                best = min(best, last_val['total'])
                tqdm.write(f"step={step}/{config['steps']} train={log['total']:.5f} val={last_val['total']:.5f} "
                           f"local={last_val['local']:.5f} pose={last_val['pose']:.5f} global={last_val['global']:.5f}")
            dist.barrier()
        if save:
            states = [None] * world_size
            dist.all_gather_object(states, rng_state(device))
            if rank == 0:
                save_checkpoint(output / 'latest.pt', model, optimizer, step, best, last_val,
                                config, states, epoch, offset)
                if improved:
                    shutil.copy2(output / 'latest.pt', output / 'best.pt')
            dist.barrier()
    if rank == 0:
        summary = {'variant': config['variant'], 'initial_val': initial_val, 'best_val_loss': best,
                   'steps': int(config['steps']), 'world_size': world_size,
                   'elapsed_seconds': time.monotonic() - started, 'base_checkpoint': config['loger_checkpoint']}
        (output / 'summary.json').write_text(json.dumps(summary, indent=2))
        writer.close()
    train_ds.close()
    val_ds.close()
    dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--resume')
    args = parser.parse_args()
    path = Path(args.config)
    config = yaml.safe_load(path.read_text())
    config['config_path'] = str(path)
    train(config, args.resume)


if __name__ == '__main__':
    main()
