"""Jointly fine-tune LoGeR's temporal modules and the satellite branch."""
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

SATELLITE_PREFIXES = ('satellite_embedding.', 'satellite_cross.', 'satellite_fusion.', 'satellite_sah.')

def load_model(config, device, joint_checkpoint=None):
    options = yaml.safe_load(Path(config['model_config']).read_text())['model'].copy()
    options.pop('se3', None)
    options.update(satellite_enabled=True, cross_indices=config['cross_indices'],
                   satellite_grid=config['satellite_grid'], satellite_dim=config['satellite_dim'],
                   satellite_heads=config['satellite_heads'], sah_refine_steps=config.get('sah_refine_steps', 4),
                   decoder_gradient_checkpointing=config.get('decoder_gradient_checkpointing', False),
                   sah_heads=config.get('sah_heads', 8), sah_transformer_depth=config.get('sah_transformer_depth', 2),
                   sah_mlp_ratio=config.get('sah_mlp_ratio', 4.),
                   ttt_gradient_checkpointing=config.get('ttt_gradient_checkpointing'),
                   satellite_gradient_checkpointing=config.get('satellite_gradient_checkpointing', True),
                   freeze_loger=bool(config.get('freeze_loger', False)))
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
    # LoGeR temporal modules retain their own fine-tuning rates.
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


def curriculum_config(config, step):
    """Interpolate the LoGeR chunk curriculum without mutating saved config."""
    curriculum = config.get('curriculum', {})
    if not curriculum.get('enabled', False):
        return config
    total = max(int(config['steps']) - 1, 1)
    progress = min(max(step - 1, 0) / total, 1.)

    def interpolate(name):
        start, end = (int(value) for value in curriculum[name])
        return round(start + (end - start) * progress)

    window_size = interpolate('window_size')
    overlap_size = min(interpolate('overlap_size'), window_size - 1)
    return {**config, 'window_size': window_size, 'overlap_size': overlap_size}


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
        # Shuffle happens after 16x16 pooling inside SatelliteTokenEmbedding.
        # This preserves local descriptors while removing their map locations.
        shuffle_satellite_tokens = True
    else:
        shuffle_satellite_tokens = False
    # Absolute poses and all GT geographic data stay outside model inputs.
    return model(batch['rgb'].to(device), satellite_features=features,
                 dop_size_hw=batch['dop_size_hw'].to(device), window_size=int(config['window_size']),
                 overlap_size=int(config['overlap_size']),
                 detach_satellite_state=bool(config.get('detach_satellite_state', False)),
                 shuffle_satellite_tokens=shuffle_satellite_tokens, no_detach=True)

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


def write_log(output, split, record):
    """Append compact, machine-readable records; details live in val/ files."""
    with (Path(output) / f'{split}.log').open('a') as file:
        file.write(json.dumps(record, sort_keys=True) + '\n')


def mean_or_zero(values):
    return sum(values) / len(values) if values else 0.


def train_record(step, losses, optimizer, grad_norm, sequences_per_second, model, config):
    return dict(
        step=step,
        total=losses['total'],
        geometry=losses['geometry_total'],
        alignment=losses['alignment_total'],
        camera=losses['camera_xy'],
        point=losses['point_xy'],
        point3d=losses['point_3d'],
        camera_xy_rmse_m=losses['camera_xy_rmse_m'],
        point_xy_rmse_m=losses['point_xy_rmse_m'],
        lr=optimizer.param_groups[0]['lr'],
        grad_norm=grad_norm,
        sequences_per_second=sequences_per_second,
        chunk_size=config['window_size'],
        overlap_size=config['overlap_size'],
        satellite_gate=mean_or_zero([float(block.gate.detach().tanh()) for block in model.satellite_cross]),
        satellite_update_ratio=mean_or_zero([float(value) for value in model._satellite_cross_ratios]),
    )


def format_record(split, record):
    fields = [f'{split} step={record["step"]}', f'loss={record["total"]:.4f}',
              f'align={record["alignment"]:.4f}',
              f'cam={record["camera_xy_rmse_m"]:.2f}m',
              f'point={record["point_xy_rmse_m"]:.2f}m']
    if split == 'train':
        fields.extend((f'lr={record["lr"]:.2e}', f'grad={record["grad_norm"]:.2f}',
                       f'seq/s={record["sequences_per_second"]:.2f}'))
        fields.append(f'chunk={record["chunk_size"]}/{record["overlap_size"]}')
    else:
        fields.extend((f'wrong={record["wrong_camera_xy_rmse_m"]:.2f}m',
                       f'shuffled={record["shuffled_camera_xy_rmse_m"]:.2f}m'))
    return ' '.join(fields)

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
    # DINOv2's cache download is not multi-process safe: only rank 0 may
    # create/update it, then the remaining ranks load the completed artifact.
    if rank == 0:
        satellite_encoder = SatelliteEncoder(pretrained=True, tile_batch_size=int(config['tile_batch_size'])).to(device).eval()
    barrier()
    if rank != 0:
        satellite_encoder = SatelliteEncoder(pretrained=True, tile_batch_size=int(config['tile_batch_size'])).to(device).eval()
    barrier()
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
    last_time, last_step = time.monotonic(), step
    while step < stop:
        if offset == len(loader):
            epoch += 1; offset = 0; sampler.set_epoch(epoch)
            train_ds.set_epoch(epoch)
            iterator = iter(loader)
        batch = next(iterator); offset += 1; step += 1
        current = curriculum_config(config, step)
        optimizer.zero_grad(set_to_none=True)
        with autocast(device):
            prediction = forward(train_model, batch, satellite_encoder, train_ds, device, current)
            losses = criterion(prediction, batch)
        losses['total'].backward()
        grad = torch.nn.utils.clip_grad_norm_(parameters, float(config['grad_clip']), error_if_nonfinite=False)
        optimizer.step()
        scheduler.step()
        log_step = step % int(config['log_every']) == 0 or step == 1
        if log_step:
            metrics = reduce_metrics(losses, world)
        if rank == 0 and log_step:
            now = time.monotonic()
            record = train_record(step, metrics, optimizer, float(grad),
                                  (step - last_step) * world / (now - last_time), model, current)
            last_time, last_step = now, step
            write_log(output, 'train', record)
            print(format_record('train', record), flush=True)
        validate = step % int(config['validate_every']) == 0 or step == stop
        if validate:
            if rank == 0:
                val = evaluate(model, val_loader, satellite_encoder, device, current, criterion,
                               max_steps=1 if smoke_steps is not None else None)
                convergence = model._satellite_validation_traces
                ablations = {}
                if config.get('validate_satellite_ablation', True):
                    for mode in ('correct', 'wrong', 'shuffled'):
                        ablations[mode] = evaluate(model, val_loader, satellite_encoder, device, current, criterion,
                            max_steps=1 if smoke_steps is not None else int(config.get('ablation_steps', 4)), dop_mode=mode)
            barrier()
            states = [None] * world
            if world > 1: dist.all_gather_object(states, rng_state())
            else: states[0] = rng_state()
            if rank == 0:
                improved = val['final_camera_xy_rmse_m'] < best
                best = min(best, val['final_camera_xy_rmse_m'])
                record = dict(step=step, total=val['total'], geometry=val['geometry_total'],
                              alignment=val['alignment_total'], camera=val['camera_xy'],
                              point=val['point_xy'], point3d=val['point_3d'],
                              camera_xy_rmse_m=val['final_camera_xy_rmse_m'],
                              point_xy_rmse_m=val['final_point_xy_rmse_m'],
                              point_3d_rmse_m=val['final_point_3d_rmse_m'],
                              prefix_camera_xy_rmse_m=val['prefix_camera_xy_rmse_m'],
                              prefix_point_xy_rmse_m=val['prefix_point_xy_rmse_m'],
                              wrong_camera_xy_rmse_m=ablations.get('wrong', val)['final_camera_xy_rmse_m'],
                              shuffled_camera_xy_rmse_m=ablations.get('shuffled', val)['final_camera_xy_rmse_m'],
                              chunk_size=current['window_size'], overlap_size=current['overlap_size'])
                write_log(output, 'val', record)
                (output / 'val').mkdir(exist_ok=True)
                (output / 'val' / f'step_{step:06d}.json').write_text(json.dumps(
                    {'metrics': val, 'satellite_ablation': ablations}, indent=2))
                (output / 'val' / f'rollout_{step:06d}.json').write_text(json.dumps(
                    {'step': step, 'protocol': config.get('validation_satellite_mode', 'full'),
                     'convergence': convergence, 'satellite_ablation': ablations}, indent=2))
                checkpoint = dict(joint=joint_state(model), optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(), step=step,
                                  epoch=epoch, offset=offset, best=best, rank_rng=states, config=config, split=split,
                                  base_commit='e8dd1ef9d9')
                torch.save(checkpoint, output / 'latest.pt.tmp')
                os.replace(output / 'latest.pt.tmp', output / 'latest.pt')
                if improved: shutil.copy2(output / 'latest.pt', output / 'best.pt')
                print(format_record('val', record), flush=True)
            barrier()
            last_time, last_step = time.monotonic(), step
        del prediction, losses, batch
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
