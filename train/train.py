"""Train the satellite branch with frozen LoGeR."""
import argparse
from contextlib import nullcontext
from datetime import timedelta
import json
import os
from pathlib import Path
import random
import shutil
import math
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler
import yaml

from loger.datasets.satellite_training import RecurrentSatelliteDataset
from loger.models.pi3 import Pi3
from loger.models.satellite_encoder import SatelliteEncoder
from train.loss import JointLoss
from train.validation import evaluate

def resource_metrics(device):
    result = {}
    for line in Path('/proc/self/status').read_text().splitlines():
        key, _, value = line.partition(':')
        if key in ('VmRSS', 'VmSwap'):
            result[{'VmRSS': 'process_rss_bytes', 'VmSwap': 'process_swap_bytes'}[key]] = int(value.split()[0]) * 1024
    if device.type == 'cuda':
        result.update(gpu_allocated_bytes=torch.cuda.memory_allocated(device),
                      gpu_reserved_bytes=torch.cuda.memory_reserved(device),
                      gpu_peak_bytes=torch.cuda.max_memory_allocated(device))
    return result

def write_status(output, **values):
    path = Path(output) / 'status.json'
    values.update(updated_unix=time.time(), pid=os.getpid())
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(values, indent=2))
    os.replace(temporary, path)


SATELLITE_PREFIXES = ('satellite_embedding.', 'satellite_cross.', 'satellite_fusion.', 'satellite_sah.')

def load_model(config, device, joint_checkpoint=None):
    options = yaml.safe_load(Path(config['model_config']).read_text())['model'].copy()
    options.pop('se3', None)
    options.update(satellite_enabled=True, cross_indices=config['cross_indices'],
                   satellite_grid=config['satellite_grid'], satellite_dim=config['satellite_dim'],
                   satellite_heads=config['satellite_heads'], sah_refine_steps=config.get('sah_refine_steps', 4), decoder_gradient_checkpointing=False,
                   sah_heads=config.get('sah_heads', 8), sah_transformer_depth=config.get('sah_transformer_depth', 2),
                   sah_mlp_ratio=config.get('sah_mlp_ratio', 4.),
                   ttt_gradient_checkpointing=False, freeze_loger=bool(config.get('freeze_loger', False)))
    base_path = Path(config['loger_checkpoint'])
    model = Pi3(**options)
    checkpoint = torch.load(base_path, map_location='cpu', weights_only=True, mmap=True)
    state = {key.removeprefix('module.'): value for key, value in
             checkpoint.get('model_state_dict', checkpoint).items()}
    # Load the pretrained LoGeR only; Cross/PE/SAH keep their fresh initialization.
    model.load_state_dict({key: value for key, value in state.items()
                           if not key.startswith(SATELLITE_PREFIXES)}, strict=False)
    del checkpoint, state
    if joint_checkpoint:
        state = torch.load(joint_checkpoint, map_location='cpu', weights_only=False)
        load_joint(model, state.get('joint', state.get('satellite', {})))
    return model.to(device)

def satellite_state(model):
    return {name: value.detach().cpu() for name, value in model.state_dict().items()
            if name.startswith(SATELLITE_PREFIXES)}


def load_satellite(model, state):
    model.load_state_dict(state, strict=False)


def joint_state(model):
    """Store all trainable joint weights, without duplicating frozen base weights."""
    trainable = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    return {name: value.detach().cpu() for name, value in model.state_dict().items()
            if name in trainable or name.startswith(SATELLITE_PREFIXES)}


def load_joint(model, state):
    model.load_state_dict(state, strict=False)


def build_optimizer(model, config):
    groups = []
    covered = set()
    for name, module in (('satellite_embedding', model.satellite_embedding),
                         ('satellite_cross', model.satellite_cross),
                         ('satellite_fusion', model.satellite_fusion),
                         ('sah', model.satellite_sah)):
        parameters = list(module.parameters())
        covered.update(id(parameter) for parameter in parameters)
        for decay in (True, False):
            groups.append(dict(name=name + ('_decay' if decay else '_no_decay'),
                               params=[p for p in parameters if (p.ndim >= 2) == decay],
                               lr=float(config[f'{name}_lr']),
                               weight_decay=float(config['weight_decay']) if decay else 0.))
    # Stage 2 separates LoGeR temporal-decoder, TTT and SWA rates.
    buckets = {'decoder': [], 'ttt': [], 'swa': []}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad or id(parameter) in covered:
            continue
        bucket = 'ttt' if name.startswith(('ttt_layers.', 'ttt_gate_projs.')) else ('swa' if name.startswith('swa.') else 'decoder')
        buckets[bucket].append(parameter)
    for name, parameters in buckets.items():
        for decay in (True, False):
            selected = [p for p in parameters if (p.ndim >= 2) == decay]
            if selected:
                groups.append(dict(name=name + ('_decay' if decay else '_no_decay'), params=selected,
                                   lr=float(config[f'{name}_lr']),
                                   weight_decay=float(config['weight_decay']) if decay else 0.))
    return torch.optim.AdamW(groups)


def build_criterion(config):
    return JointLoss(config['lambda_camera'], config['lambda_point'], config['lambda_point_3d'],
                     config.get('lambda_geometry', 0.), config.get('lambda_alignment', 1.),
                     config.get('sah_supervision', 'all'), config.get('sah_refine_decay', .6),
                     config.get('monitor_geometry', True), config.get('prefix_supervision', True),
                     config.get('final_supervision', True))


def load_split(config):
    split = json.loads(Path(config['split_file']).read_text())
    root = config.get('data_root')
    if root:
        for partition in ('train', 'val'):
            split[partition] = [str(Path(root) / Path(path).parent.name / Path(path).name)
                                for path in split[partition]]
    return split

def make_loader(paths, config, shuffle=False, rank=0, world=1):
    dataset = RecurrentSatelliteDataset(paths, config, training=shuffle)
    sampler = DistributedSampler(dataset, num_replicas=world, rank=rank, shuffle=shuffle,
                                 seed=int(config['seed']))
    loader = DataLoader(dataset, batch_size=1, sampler=sampler, num_workers=0,
                        pin_memory=False, generator=torch.Generator().manual_seed(config['seed'] + rank))
    return dataset, loader, sampler

def forward(model, batch, satellite_encoder, dataset, device, config, dop_mode='correct'):
    image = batch['satellite_rgb'][0]
    if dop_mode == 'wrong':
        from PIL import Image
        sequence = Path(batch['sequence'][0])
        donor_sequence = next(Path(path) for path in dataset.paths if Path(path) != sequence)
        with Image.open(dataset.load_dop(donor_sequence)['dop_path']) as donor:
            donor = donor.convert('RGB').resize((image.shape[-1], image.shape[-2]))
            image = torch.from_numpy(np.array(donor, copy=True)).permute(2, 0, 1).float() / 255
    with torch.no_grad(), torch.autocast(device.type, enabled=False):
        features = satellite_encoder.encode_image(image, device).float()
    if dop_mode == 'shuffled':
        flat = features.flatten(2)
        order = torch.randperm(flat.shape[-1], generator=torch.Generator().manual_seed(317)).to(features.device)
        features = flat[:, :, order].reshape_as(features)
    # Absolute poses and all GT geographic data stay outside model inputs.
    return model(batch['rgb'].to(device), satellite_features=features,
                 dop_size_hw=batch['dop_size_hw'].to(device), window_size=int(config['window_size']),
                 overlap_size=int(config['overlap_size']),
                 detach_satellite_state=bool(config.get('detach_satellite_state', False)), no_detach=True)

def autocast(device):
    return torch.autocast('cuda', dtype=torch.bfloat16) if device.type == 'cuda' else nullcontext()


def reduce_metrics(losses, world):
    keys = list(losses)
    values = torch.stack([losses[key].detach().double() for key in keys])
    metrics = (('camera_xy_rmse_m', 'camera_count'), ('point_xy_rmse_m', 'point_count'),
               ('point_3d_rmse_m', 'point_count'))
    for metric, count in metrics:
        values[keys.index(metric)] = losses[metric].detach().double().square() * losses[count]
    if world > 1:
        dist.all_reduce(values)
    result = dict(zip(keys, (values / world).tolist()))
    for metric, count in metrics:
        result[metric] = (values[keys.index(metric)] / values[keys.index(count)]).sqrt().item()
        result[count] = values[keys.index(count)].item()
    return result

def rng_state():
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state() if torch.cuda.is_available() else None)

def restore_rng(state):
    random.setstate(state['python']); np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'].cpu())
    if state['cuda'] is not None:
        torch.cuda.set_rng_state(state['cuda'].cpu())

def train(config, resume=None, smoke_steps=None):
    rank, world = int(os.environ.get('RANK', 0)), int(os.environ.get('WORLD_SIZE', 1))
    device = torch.device(config['device'])
    if world > 1 and device.type == 'cuda':
        device = torch.device('cuda', int(os.environ.get('LOCAL_RANK', 0)))
    if device.type == 'cuda':
        torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group('nccl' if device.type == 'cuda' else 'gloo', timeout=timedelta(hours=2))
    def barrier():
        if world > 1: dist.barrier()
    seed = int(config['seed'])
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    output = Path(config['output'])
    if rank == 0:
        output.mkdir(parents=True, exist_ok=True)
        if not resume:
            (output / 'config.yaml').write_text(yaml.safe_dump(config))
    barrier()
    split = load_split(config)
    train_ds, loader, sampler = make_loader(split['train'], config, True, rank, world)
    if rank == 0:
        val_ds, val_loader, _ = make_loader(split['val'], config)
    satellite_encoder = SatelliteEncoder(pretrained=True, tile_batch_size=int(config['tile_batch_size'])).to(device).eval()
    model = load_model(config, device).train()
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = build_optimizer(model, config)
    def learning_rate_factor(index):
        warmup = min((index + 1) / max(int(config.get('warmup', 0)), 1), 1.)
        return warmup * .5 * (1 + math.cos(math.pi * min(index, int(config['steps'])) / max(int(config['steps']), 1)))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, learning_rate_factor)
    criterion = build_criterion(config)
    step, epoch, offset, best = 0, 0, 0, float('inf')
    state = torch.load(resume, map_location='cpu', weights_only=False) if resume else None
    if state:
        load_joint(model, state.get('joint', state.get('satellite', {}))); optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        step, epoch, offset, best = state['step'], state['epoch'], state['offset'], state['best']
    train_model = DistributedDataParallel(model, device_ids=[device.index] if device.type == 'cuda' else None,
                                         broadcast_buffers=False) if world > 1 else model
    sampler.set_epoch(epoch)
    train_ds.set_epoch(epoch)
    iterator = iter(loader)
    for _ in range(offset): next(iterator)
    if state: restore_rng(state['rank_rng'][rank])
    else:
        random.seed(seed + rank); np.random.seed(seed + rank); torch.manual_seed(seed + rank)
    stop = step + smoke_steps if smoke_steps is not None else int(config['steps'])
    if rank == 0:
        write_status(output, phase='training', step=step, total_steps=stop, **resource_metrics(device))
    last_time, last_step = time.monotonic(), step
    while step < stop:
        if offset == len(loader):
            epoch += 1; offset = 0; sampler.set_epoch(epoch)
            train_ds.set_epoch(epoch)
            iterator = iter(loader)
        data_start = time.monotonic()
        batch = next(iterator); offset += 1; step += 1
        data_ms = (time.monotonic() - data_start) * 1000
        current = config
        if device.type == 'cuda': torch.cuda.reset_peak_memory_stats(device)
        forward_start = time.monotonic()
        optimizer.zero_grad(set_to_none=True)
        with autocast(device):
            prediction = forward(train_model, batch, satellite_encoder, train_ds, device, current)
            losses = criterion(prediction, batch)
        if device.type == 'cuda': torch.cuda.synchronize(device)
        forward_ms = (time.monotonic() - forward_start) * 1000
        backward_start = time.monotonic()
        losses['total'].backward()
        grad = torch.nn.utils.clip_grad_norm_(parameters, float(config['grad_clip']), error_if_nonfinite=False)
        if device.type == 'cuda': torch.cuda.synchronize(device)
        backward_ms = (time.monotonic() - backward_start) * 1000
        optimizer.step()
        scheduler.step()
        log_step = step % int(config['log_every']) == 0 or step == 1
        if log_step:
            metrics = reduce_metrics(losses, world)
        if rank == 0 and log_step:
            now = time.monotonic()
            record = dict(split='train', step=step, grad_norm=float(grad),
                          world_size=world, batch_size_per_gpu=1, global_batch_size=world,
                          learning_rates={group['name']: group['lr'] for group in optimizer.param_groups}, data_time_ms=data_ms, forward_time_ms=forward_ms,
                          backward_time_ms=backward_ms, sequences_per_second=(step - last_step) * world / (now - last_time),
                          frames=batch['rgb'].shape[1], window_size=current['window_size'], overlap_size=current['overlap_size'],
                          rollout_windows=len(prediction['satellite_windows']),
                          satellite_state_rms=[float(w['state_rms']) for w in prediction['satellite_windows']],
                          satellite_cross_gates=[float(m.gate.detach().tanh()) for m in model.satellite_cross],
                          satellite_cross_update_ratios=[float(x) for x in model._satellite_cross_ratios],
                          frame_sampling=batch['frame_sampling'],
                          temporal_span=batch['temporal_span'].tolist(),
                          **resource_metrics(device), **metrics)
            last_time, last_step = now, step
            write_status(output, phase='training', total_steps=stop, **record)
            with (output / 'train.log').open('a') as f: f.write(json.dumps(record) + '\n')
            print(json.dumps(record), flush=True)
        validate = step % int(config['validate_every']) == 0 or step == stop
        if validate:
            if rank == 0:
                write_status(output, phase='validation', step=step, total_steps=stop, **resource_metrics(device))
                val = evaluate(model, val_loader, satellite_encoder, device, config, criterion,
                               max_steps=1 if smoke_steps is not None else None)
                convergence = model._satellite_validation_traces
                ablations = {}
                if config.get('validate_satellite_ablation', True):
                    for mode in ('correct', 'wrong', 'shuffled'):
                        ablations[mode] = evaluate(model, val_loader, satellite_encoder, device, config, criterion,
                            max_steps=1 if smoke_steps is not None else int(config.get('ablation_steps', 4)), dop_mode=mode)
            barrier()
            states = [None] * world
            if world > 1: dist.all_gather_object(states, rng_state())
            else: states[0] = rng_state()
            if rank == 0:
                improved = val['camera_xy_rmse_m'] < best
                best = min(best, val['camera_xy_rmse_m'])
                record = dict(split='validation', step=step, **val)
                with (output / 'train.log').open('a') as f: f.write(json.dumps(record) + '\n')
                (output / 'val').mkdir(exist_ok=True)
                (output / 'val' / f'step_{step:06d}.json').write_text(json.dumps(record, indent=2))
                (output / 'val' / f'rollout_{step:06d}.json').write_text(json.dumps(
                    {'step': step, 'protocol': config.get('validation_satellite_mode', 'full'),
                     'convergence': convergence, 'satellite_ablation': ablations}, indent=2))
                checkpoint = dict(joint=joint_state(model), optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(), step=step,
                                  epoch=epoch, offset=offset, best=best, rank_rng=states, config=config, split=split,
                                  base_commit='e8dd1ef9d9')
                torch.save(checkpoint, output / 'latest.pt.tmp')
                os.replace(output / 'latest.pt.tmp', output / 'latest.pt')
                if improved: shutil.copy2(output / 'latest.pt', output / 'best.pt')
                print(json.dumps(record), flush=True)
            barrier()
            last_time, last_step = time.monotonic(), step
        del prediction, losses, batch
    if rank == 0:
        write_status(output, phase='completed', step=step, total_steps=stop, best_camera_xy_rmse_m=best, **resource_metrics(device))
    train_ds.close()
    if rank == 0: val_ds.close()
    if world > 1: dist.destroy_process_group()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/satellite_cross_sah.yaml')
    parser.add_argument('--resume')
    parser.add_argument('--smoke-steps', type=int)
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text())
    train(config, args.resume, args.smoke_steps)

if __name__ == '__main__': main()
