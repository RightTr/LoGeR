"""Train the recurrent satellite branch over a frozen or joint LoGeR base."""
import argparse
from contextlib import nullcontext
from datetime import timedelta
import json
import os
from pathlib import Path
import random
import fcntl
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
from loger.models.layers.sah import DOP_PIXEL_UNIT
from loger.models.satellite_encoder import SatelliteEncoder
from train.loss import JointLoss
from train.validation import evaluate, summarize, validation_indices

SATELLITE_PREFIXES = ('satellite_embedding.', 'satellite_cross.', 'satellite_fusion.', 'satellite_sah.')


def checkpoint_state(checkpoint, path):
    """Accept raw LoGeR weights and the common model/state_dict wrappers."""
    for key in ('model_state_dict', 'state_dict', 'model'):
        if key in checkpoint:
            checkpoint = checkpoint[key]
            break
    if not isinstance(checkpoint, dict):
        raise ValueError(f'{path} does not contain a model state dictionary')
    state = {key.removeprefix('module.'): value for key, value in checkpoint.items()
             if isinstance(value, torch.Tensor)}
    if not state:
        raise ValueError(f'{path} does not contain tensor model weights')
    return state


def load_model(config, device, joint_checkpoint=None):
    options = yaml.safe_load(Path(config['model_config']).read_text())['model'].copy()
    options.pop('se3', None)  # Forward-time LoGeR* merge control, not a constructor argument.
    options.update(satellite_enabled=True, cross_indices=config['cross_indices'],
                   offload_chunk_state=config.get('offload_chunk_state', False),
                   uav_encoder_batch_size=config.get('uav_encoder_batch_size', 8),
                   sah_refine_steps=config.get('sah_refine_steps', 4),
                   satellite_lora_rank=config.get('satellite_lora_rank', 32),
                   satellite_lora_alpha=config.get('satellite_lora_alpha', 32.),
                   decoder_gradient_checkpointing=config.get('decoder_gradient_checkpointing', False),
                   sah_transformer_depth=config.get('sah_transformer_depth', 2),
                   sah_mlp_ratio=config.get('sah_mlp_ratio', 4.),
                   ttt_gradient_checkpointing=config.get('ttt_gradient_checkpointing'),
                   freeze_loger=bool(config.get('freeze_loger', False)))
    options.update(detach_cross_uav_features=config.get('detach_cross_uav_features', False),
                   detach_sah_camera_tokens=config.get('detach_sah_camera_tokens', False))
    base_path = Path(config['loger_checkpoint'])
    model = Pi3(**options)
    checkpoint = torch.load(base_path, map_location='cpu', weights_only=True, mmap=True)
    state = checkpoint_state(checkpoint, base_path)
    # Satellite modules are intentionally new. Every other model tensor must
    # come from the LoGeR checkpoint before the backbone is frozen.
    base_state = {key: value for key, value in state.items()
                  if not key.startswith(SATELLITE_PREFIXES)}
    incompatible = model.load_state_dict(base_state, strict=False)
    missing_base = [key for key in incompatible.missing_keys
                    if not key.startswith(SATELLITE_PREFIXES)]
    if missing_base or incompatible.unexpected_keys:
        details = []
        if missing_base:
            details.append(f'missing LoGeR keys: {missing_base[:8]}')
        if incompatible.unexpected_keys:
            details.append(f'unexpected checkpoint keys: {incompatible.unexpected_keys[:8]}')
        raise RuntimeError(f'Incomplete LoGeR checkpoint load from {base_path}: ' + '; '.join(details))
    del checkpoint, state
    if joint_checkpoint:
        state = torch.load(joint_checkpoint, map_location='cpu', weights_only=False)
        load_joint(model, state.get('joint', state.get('satellite', {})))
    return model.to(device)


def verify_trainable_parameters(model, freeze_loger):
    """Fail early if a satellite-only run accidentally unfreezes LoGeR."""
    if not freeze_loger:
        return
    trainable = [name for name, parameter in model.named_parameters() if parameter.requires_grad]
    unexpected = [name for name in trainable if not name.startswith('satellite_')]
    if unexpected:
        raise RuntimeError(f'freeze_loger=true left LoGeR parameters trainable: {unexpected[:3]}')
    if not trainable:
        raise RuntimeError('freeze_loger=true left no satellite parameters trainable')

def joint_state(model):
    """Store all trainable joint weights, without duplicating frozen base weights."""
    trainable = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    return {name: value.detach().cpu() for name, value in model.state_dict().items()
            if name in trainable or name.startswith(SATELLITE_PREFIXES)}


def load_joint(model, state):
    model.load_state_dict(state, strict=False)


def build_optimizer(model, config):
    # Preserve checkpoint group order, including empty satellite groups.
    satellites = {
        'satellite_embedding': model.satellite_embedding,
        'satellite_cross': model.satellite_cross,
        'satellite_fusion': model.satellite_fusion,
        'sah': model.satellite_sah,
    }
    buckets = {name: list(module.parameters()) for name, module in satellites.items()}
    covered = {id(p) for params in buckets.values() for p in params}
    buckets.update(decoder=[], ttt=[], swa=[])
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad or id(parameter) in covered:
            continue
        if name.startswith(('ttt_layers.', 'ttt_gate_projs.')):
            bucket = 'ttt'
        elif name.startswith('swa.'):
            bucket = 'swa'
        else:
            bucket = 'decoder'
        buckets[bucket].append(parameter)

    groups = []
    for name, parameters in buckets.items():
        for decay in (True, False):
            selected = [p for p in parameters if (p.ndim >= 2) == decay]
            if selected or name in satellites:
                groups.append(dict(name=name + ('_decay' if decay else '_no_decay'), params=selected,
                                   lr=float(config[f'{name}_lr']),
                                   weight_decay=float(config['weight_decay']) if decay else 0.))
    return torch.optim.AdamW(groups, foreach=False)


def move_adam_moments(optimizer, device):
    """Keep Adam step counters on CPU and move only the two FP32 moment buffers."""
    for state in optimizer.state.values():
        for name in ('exp_avg', 'exp_avg_sq'):
            state[name] = state[name].to(device, non_blocking=device.type == 'cuda')



def build_criterion(config):
    return JointLoss(config['lambda_camera'], config['lambda_point'], config['lambda_point_3d'],
                     config.get('lambda_geometry', 1.), config.get('lambda_alignment', .5),
                     alignment_point_stride=config.get('alignment_point_stride', 4),
                     scale_estimation_stride=config.get('scale_estimation_stride', 4),
                     sah_refine_decay=config.get('sah_refine_decay', .6),
                     monitor_geometry=config.get('monitor_geometry', True),
                     geometry_loss_mode=config.get('geometry_loss_mode', 'native_loger'),
                     lambda_global=config.get('lambda_global', .5),
                     lambda_rotation=config.get('lambda_rotation', .1),
                     lambda_translation=config.get('lambda_translation', 10.))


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
        base_model = model.module if isinstance(model, DistributedDataParallel) else model
        features = satellite_encoder.encode_image(image, device, base_model.uav_encoder.backbone).float()
    # Absolute poses and all GT geographic data stay outside model inputs.
    return model(batch['rgb'].to(device), satellite_features=features,
                 dop_size_hw=batch['dop_size_hw'].to(device), window_size=int(config['window_size']),
                 overlap_size=int(config['overlap_size']),
                 se3=bool(config.get('se3', False)),
                 detach_satellite_state=bool(config.get('detach_satellite_state', False)),
                 shuffle_satellite_tokens=(dop_mode == 'shuffled'), no_detach=True)

def autocast(device):
    return torch.autocast('cuda', dtype=torch.bfloat16) if device.type == 'cuda' else nullcontext()


def checked_backward(losses, parameters, clip, world):
    # Complete the DDP reducer on every rank even when one batch is invalid.
    losses['total'].backward()
    norm = torch.nn.utils.clip_grad_norm_(parameters, clip, error_if_nonfinite=False)
    flags = torch.stack((losses['batch_valid'] == 0, ~torch.isfinite(norm))).int()
    if world > 1:
        dist.all_reduce(flags, op=dist.ReduceOp.MAX)
    bad_batch, bad_grad = flags.tolist()
    return norm, bad_batch, bad_grad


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
        result[metric] = (values[keys.index(metric)] / values[keys.index(count)].clamp_min(1)).sqrt().item()
        result[count] = values[keys.index(count)].item()
    return result


def save_checkpoint(output, checkpoint, improved):
    """Publish one new file atomically. A best link survives replacement of latest."""
    latest = output / 'latest.pt'
    temp = output / 'latest.pt.tmp'
    torch.save(checkpoint, temp)
    os.replace(temp, latest)
    if improved:
        link = output / 'best.pt.tmp'
        link.unlink(missing_ok=True)
        os.link(latest, link)
        os.replace(link, output / 'best.pt')


def write_log(output, split, record):
    """Append compact, machine-readable records; details live in val/ files."""
    with (Path(output) / f'{split}.log').open('a') as file:
        file.write(json.dumps(record, sort_keys=True) + '\n')


def mean_or_zero(values):
    return sum(values) / len(values) if values else 0.


def scale_metrics(values):
    keys = ('sequence_scale', 'canonical_scale', 'sah_scale', 'effective_metric_scale',
            'camera_baseline_ratio', 'pointmap_scale_ratio', 'rpe_translation_m')
    return {key: values[key] for key in keys if key in values}


def train_record(step, losses, optimizer, grad_norm, sequences_per_second, model, config):
    return dict(
        step=step,
        total=losses['total'],
        geometry=losses['geometry_total'],
        **scale_metrics(losses),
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
    elif 'wrong_camera_xy_rmse_m' in record:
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
        if world > 1:
            dist.barrier(device_ids=[device.index] if device.type == 'cuda' else None)
    seed = int(config['seed'])
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    output = Path(config['output'])
    if rank == 0:
        output.mkdir(parents=True, exist_ok=True)
        run_lock = (output / '.train.lock').open('a')
        fcntl.flock(run_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not resume and (output / 'latest.pt').exists():
            raise FileExistsError(f'{output} already has a checkpoint. Resume or choose a fresh output.')
        if not resume:
            (output / 'config.yaml').write_text(yaml.safe_dump(config))
    barrier()
    split = load_split(config)
    train_ds, loader, sampler = make_loader(split['train'], config, True, rank, world)
    if rank == 0:
        val_ds, val_loader, _ = make_loader(split['val'], config)
    model = load_model(config, device).train()
    verify_trainable_parameters(model, bool(config.get('freeze_loger', False)))
    # The tile wrapper owns no DINO parameters: satellite and UAV use this
    # one already-loaded frozen LoGeR backbone.
    satellite_encoder = SatelliteEncoder(tile_batch_size=int(config['tile_batch_size'])).to(device).eval()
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
        joint = state.get('joint', state.get('satellite', {}))
        load_joint(model, joint)
        optimizer.load_state_dict(state['optimizer'])
        if 'satellite_sah.alignment_head.weight' in joint:
            # dL/d(normalized XY) = 512 * dL/d(pixel XY).
            for parameter in model.satellite_sah.normalized_head.parameters():
                moments = optimizer.state.get(parameter, {})
                if moments:
                    moments['exp_avg'][6:8].mul_(DOP_PIXEL_UNIT)
                    moments['exp_avg_sq'][6:8].mul_(DOP_PIXEL_UNIT ** 2)
        scheduler.load_state_dict(state['scheduler'])
        step, epoch, offset, best = state['step'], state['epoch'], state['offset'], state['best']
    # Old optimizers include these compatibility-only tensors. Keep their slots
    # but exclude them from DDP, since TTT.forward only uses to_qkv.
    for layer in model.ttt_layers or ():
        layer.to_qkv_stack.requires_grad_(False)
    offload = config.get('offload_chunk_state', False) and device.type == 'cuda'
    if offload:
        move_adam_moments(optimizer, torch.device('cpu'))
    train_model = DistributedDataParallel(model, device_ids=[device.index] if device.type == 'cuda' else None,
                                         broadcast_buffers=False, gradient_as_bucket_view=True) if world > 1 else model
    sampler.set_epoch(epoch)
    train_ds.set_epoch(epoch)
    iterator = iter(loader)
    for _ in range(offset): next(iterator)
    if state:
        restore_rng(state['rank_rng'][rank])
        del state, joint
    else:
        random.seed(seed + rank); np.random.seed(seed + rank); torch.manual_seed(seed + rank)
    stop = step + smoke_steps if smoke_steps is not None else int(config['steps'])
    last_time, last_step = time.monotonic(), step
    consecutive_skips = 0
    while step < stop:
        if offset == len(loader):
            epoch += 1; offset = 0; sampler.set_epoch(epoch)
            train_ds.set_epoch(epoch)
            iterator = iter(loader)
        batch = next(iterator); offset += 1
        current = curriculum_config(config, step + 1)
        optimizer.zero_grad(set_to_none=True)
        with autocast(device):
            prediction = forward(train_model, batch, satellite_encoder, train_ds, device, current)
        losses = criterion(prediction, batch)
        grad, bad_batch, bad_grad = checked_backward(losses, parameters, float(config['grad_clip']), world)
        if bad_batch or bad_grad:
            consecutive_skips += 1
            event = dict(step=step + 1, rank=rank, sequence=str(batch['sequence']),
                         local_valid=bool(losses['batch_valid']), invalid_batch=bool(bad_batch),
                         invalid_gradient=bool(bad_grad), consecutive_skips=consecutive_skips)
            write_log(output, f'skipped_rank{rank}', event)
            print('Skipped update', event, flush=True)
            del prediction, losses, batch
            if consecutive_skips >= 10:
                raise RuntimeError('10 consecutive invalid updates; see skipped_rank*.log')
            continue
        consecutive_skips = 0
        del prediction
        if offload:
            move_adam_moments(optimizer, device)
        optimizer.step()
        if offload:
            move_adam_moments(optimizer, torch.device('cpu'))
        step += 1
        scheduler.step()
        log_step = step % int(config['log_every']) == 0 or step == 1
        if log_step:
            metrics = reduce_metrics(losses, world)
        if rank == 0 and log_step:
            now = time.monotonic()
            record = train_record(step, metrics, optimizer, float(grad),
                                  (step - last_step) * world / (now - last_time), model, current)
            last_time, last_step = now, step
            if device.type == 'cuda':
                record['peak_allocated_gib'] = torch.cuda.max_memory_allocated(device) / 2**30
                torch.cuda.reset_peak_memory_stats(device)
            write_log(output, 'train', record)
            print(format_record('train', record), flush=True)
        del losses, batch
        full = step % int(config.get('full_validate_every', 500)) == 0 or step == stop
        ablate = config.get('validate_satellite_ablation', True) and step % int(config.get('ablation_every', 500)) == 0
        long_every = config.get('long_validate_every', 0)
        long_eval = long_every and step % long_every == 0
        if full or ablate or long_eval or step % int(config['validate_every']) == 0:
            optimizer.zero_grad(set_to_none=True)
            if rank == 0:
                # Hold the validation window fixed throughout the training curriculum.
                limit = 1 if smoke_steps is not None else int(config['val_steps'] if full else config.get('quick_val_steps', 4))
                ids = validation_indices(len(val_ds), limit or len(val_ds))
                rows = {}
                val = evaluate(model, val_loader, satellite_encoder, device, config, criterion,
                               indices=ids, rows=rows)
                convergence = model._satellite_validation_traces
                ablations, long_results = {}, {}
                if ablate:
                    subset = [ids[i] for i in validation_indices(len(ids), int(config.get('ablation_steps', 4)))]
                    selected = [i for i in subset if i in rows]
                    if selected:
                        ablations['correct'] = summarize([rows[i] for i in selected])
                        for mode in ('wrong', 'shuffled'):
                            ablations[mode] = evaluate(model, val_loader, satellite_encoder, device, config,
                                                       criterion, dop_mode=mode, indices=selected)
                if long_eval:
                    for frames in config['long_val_frames']:
                        long_cfg = dict(config, sequence_length=frames, min_sequence_length=frames,
                                        source_sequence_length=frames)
                        long_ds, long_loader, _ = make_loader(split['val'], long_cfg)
                        try:
                            long_results[frames] = evaluate(model, long_loader, satellite_encoder, device,
                                                            long_cfg, criterion, max_steps=1)
                        finally:
                            long_ds.close()
                    if device.type == 'cuda':
                        torch.cuda.empty_cache()
            barrier()
            states = [None] * world
            if full:
                if world > 1: dist.all_gather_object(states, rng_state())
                else: states[0] = rng_state()
            if rank == 0:
                improved = full and not val['skipped_sequences'] and val['final_camera_xy_rmse_m'] < best
                if improved:
                    best = val['final_camera_xy_rmse_m']
                record = dict(step=step, skipped_sequences=val['skipped_sequences'], total=val['total'], geometry=val['geometry_total'],
                              alignment=val['alignment_total'], camera=val['camera_xy'],
                              point=val['point_xy'], point3d=val['point_3d'],
                              camera_xy_rmse_m=val['final_camera_xy_rmse_m'],
                              point_xy_rmse_m=val['final_point_xy_rmse_m'],
                              point_3d_rmse_m=val['final_point_3d_rmse_m'],
                              prefix_camera_xy_rmse_m=val['prefix_camera_xy_rmse_m'],
                              prefix_point_xy_rmse_m=val['prefix_point_xy_rmse_m'],
                              validation='full' if full else 'quick', sequences=len(rows),
                              chunk_size=config['window_size'], overlap_size=config['overlap_size'])
                record.update(scale_metrics(val))
                for mode, metrics in ablations.items():
                    record[f'{mode}_camera_xy_rmse_m'] = metrics['final_camera_xy_rmse_m']
                write_log(output, 'val', record)
                (output / 'val').mkdir(exist_ok=True)
                (output / 'val' / f'step_{step:06d}.json').write_text(json.dumps(
                    {'metrics': val, 'satellite_ablation': ablations, 'long': long_results}, indent=2))
                (output / 'val' / f'rollout_{step:06d}.json').write_text(json.dumps(
                    {'step': step, 'protocol': config.get('validation_satellite_mode', 'full'),
                     'convergence': convergence, 'satellite_ablation': ablations}, indent=2))
                if full:
                    checkpoint = dict(joint=joint_state(model), optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(), step=step,
                                      epoch=epoch, offset=offset, best=best, rank_rng=states, config=config, split=split,
                                      base_commit='b9874eb')
                    save_checkpoint(output, checkpoint, improved)
                    del checkpoint
                print(format_record('val', record), flush=True)
            barrier()
            last_time, last_step = time.monotonic(), step
    train_ds.close()
    if rank == 0:
        val_ds.close()
        run_lock.close()
    if world > 1:
        # Release the DDP buckets and allocator cache before NCCL teardown.
        del train_model
        if device.type == 'cuda':
            torch.cuda.empty_cache()
        dist.destroy_process_group()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/satellite_cross_sah.yaml')
    parser.add_argument('--resume')
    parser.add_argument('--smoke-steps', type=int)
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text())
    train(config, args.resume, args.smoke_steps)

if __name__ == '__main__': main()
