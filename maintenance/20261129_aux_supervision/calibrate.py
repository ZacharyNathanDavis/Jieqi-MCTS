"""Exactly one epoch of auxiliary heads; original NBT3 tensors stay frozen."""
import argparse
import json
import math
from pathlib import Path
import sys
import time
import traceback

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'search/tools'), str(HERE)]
from data import GameDataset, sha
from model import AuxiliaryNBT3, supervised_loss
from network_model_factory import load_checkpoint_model
from train import save_json, save_torch, validate_config

EXPECTED_PARENT = '5d05aa1ea16ef153194daabd76d004e23c9be0a444bd9c28b1848e28535a2ee9'


def evaluate(model, dataset, config, device):
    model.eval()
    numerators, denominators = {}, {}
    ids = dataset.ids['validation']
    with torch.no_grad():
        for start in range(0, len(ids), config['batch_size']):
            batch = dataset.batch(ids[start:start + config['batch_size']], device=device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
                output = model(batch['board'], batch['globals'])
            _, losses, _ = supervised_loss(output, batch, config)
            for name, value in losses.items():
                if name in ('anchor_value', 'anchor_policy', 'action_q', 'q_pair'):
                    continue
                denom = (batch['weight'] * batch['future_mask'].sum(-1)).sum() if name == 'future_board' else batch['weight'].sum()
                numerators[name] = numerators.get(name, 0.) + float(value) * float(denom)
                denominators[name] = denominators.get(name, 0.) + float(denom)
    metrics = {name: numerators[name] / max(denominators[name], 1e-12) for name in numerators}
    metrics['auxiliary_objective'] = sum(config['loss_weights'][name] * value for name, value in metrics.items()
                                         if name not in ('value', 'policy'))
    return metrics


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--parent', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--batch-size', type=int, default=1024)
    p.add_argument('--learning-rate', type=float, default=0.001)
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    p.add_argument('--threads', type=int, default=6)
    args = p.parse_args()
    output = args.out.resolve()
    if not output.is_relative_to(HERE) or output == HERE or output.exists():
        raise ValueError('Require a new experiment subdirectory; no overwrite')
    output.mkdir(parents=True)
    try:
        train(args, output)
    except BaseException:
        save_json(output / 'failure.json', dict(error=traceback.format_exc()))
        raise


def train(args, output):
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested, no CPU fallback')
    if args.batch_size < 1 or not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        raise ValueError('Invalid optimizer configuration')
    torch.set_num_threads(args.threads)
    torch.manual_seed(20261129)
    np.random.seed(20261129)
    config = json.loads((HERE / 'config.json').read_text(encoding='utf-8'))
    config.update(batch_size=args.batch_size, learning_rate=args.learning_rate)
    # Uniform head learning-rate schedule; loss scales stay explicit and recorded.
    validate_config(config)
    if sha(args.parent) != EXPECTED_PARENT:
        raise ValueError('Wrong parent: this run is pinned to the tested ABJ6 -> SP1')
    dataset = GameDataset(args.manifest, config)
    for index, entry in enumerate(dataset.entries):
        rows, _ = dataset.game(index)
        if any('action_q' in row for row in rows):
            raise ValueError('This calibration request is for archived no-Q self-play only')
    state = torch.load(args.parent, map_location='cpu', weights_only=False)
    reference = {name: tensor.detach().cpu().clone() for name, tensor in state['state_dict'].items()}
    model = AuxiliaryNBT3(load_checkpoint_model(state, device)).to(device)
    trainable = model.freeze_for_head_calibration(q_labels=False)
    optimizer = torch.optim.AdamW(trainable, lr=args.learning_rate, weight_decay=config['weight_decay'])
    names = [name for name, param in model.named_parameters() if param.requires_grad]
    if any(name.startswith(('base.', 'action_q.')) for name in names):
        raise ValueError('Frozen base or unsupported Q head entered optimizer')
    probe = dataset.batch(dataset.ids['validation'][:7], device=device)
    with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
        before_probe = model(probe['board'], probe['globals'])
    before_probe = {k: before_probe[k].detach().clone() for k in ('value', 'policy')}
    receipt = dict(schema='nbt3_aux_heads_calibration_v1', epochs=1,
        parent=str(args.parent), parent_sha256=EXPECTED_PARENT, manifest_sha256=sha(args.manifest),
        config=config, train_positions=len(dataset.ids['train']), validation_positions=len(dataset.ids['validation']),
        games=len(dataset.entries), parameters_frozen=sum(p.numel() for p in model.parameters() if not p.requires_grad),
        trainable_parameters=sum(p.numel() for p in trainable), trainable_names=names,
        device=str(device), gpu=torch.cuda.get_device_name(0) if device.type == 'cuda' else None,
        q_labels=0, inventory_head=False, teacher='original SP1 remains byte-identical',
        validation='whole-deal stable 10% split, no mirror; original rows and labels preserved',
        learning_rate='constant .001 for newly initialized heads only; original model frozen')
    save_json(output / 'request.json', receipt)
    save_json(output / 'status.json', dict(state='INITIAL_VALIDATION', positions=len(dataset.ids['validation'])))
    initial = evaluate(model, dataset, config, device)
    save_json(output / 'initial_validation.json', initial)
    order = np.concatenate(list(dataset.training_order(config['seed'])))
    steps, positions, seconds = 0, 0, time.perf_counter()
    sums = {}
    model.train()
    model.base.eval()
    for start in range(0, len(order), config['batch_size']):
        batch = dataset.batch(order[start:start + config['batch_size']],
                              seed=config['seed'] + steps, mirror=True, device=device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
            prediction = model(batch['board'], batch['globals'])
        loss, components, coverage = supervised_loss(prediction, batch, config)
        if not torch.isfinite(loss):
            raise ValueError('Nonfinite calibration loss')
        loss.backward()
        gradient = torch.nn.utils.clip_grad_norm_(trainable, 5, error_if_nonfinite=True)
        if any(p.grad is not None for p in model.base.parameters()):
            raise ValueError('Unexpected gradient on frozen base')
        optimizer.step()
        steps += 1
        positions += len(batch['outcome'])
        for k, value in components.items():
            sums[k] = sums.get(k, 0.) + float(value.detach()) * len(batch['outcome'])
        if steps % 10 == 0 or positions == len(order):
            report = dict(state='TRAINING', epoch=1, steps=steps, positions=positions,
                total_positions=len(order), seconds=time.perf_counter() - seconds,
                positions_per_second=positions / (time.perf_counter() - seconds),
                gradient_norm=float(gradient), losses={k: float(v.detach()) for k, v in components.items()}, coverage=coverage)
            save_json(output / 'status.json', report)
            print(json.dumps(report), flush=True)
    if positions != len(dataset.ids['train']) or len(np.unique(order)) != positions:
        raise ValueError('One-epoch row coverage changed')
    save_json(output / 'status.json', dict(state='FINAL_VALIDATION', epoch=1, steps=steps, positions=positions))
    final = evaluate(model, dataset, config, device)
    save_json(output / 'final_validation.json', final)
    for name, tensor in model.base.state_dict().items():
        if not torch.equal(tensor.detach().cpu(), reference[name]):
            raise ValueError(f'Frozen original tensor changed: {name}')
    with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
        after_probe = model(probe['board'], probe['globals'])
    probe_delta = {k: float((after_probe[k] - before_probe[k]).abs().max()) for k in before_probe}
    if max(probe_delta.values()) != 0:
        raise ValueError('Original P/V output changed under frozen calibration')
    save_torch(output / 'heads_epoch01.pt', dict(schema='nbt3_aux_calibrated_heads_v1',
        auxiliary_state_dict={name: value for name, value in model.state_dict().items() if not name.startswith('base.')},
        parent_sha256=EXPECTED_PARENT, config=config, epoch=1, validation=final))
    save_torch(output / 'aux_resume.pt', model.training_checkpoint(config, epoch=1, steps=steps,
        optimizer=optimizer.state_dict(), request=receipt, initial_validation=initial, final_validation=final))
    summary = dict(state='COMPLETE', epochs=1, steps=steps, positions=positions,
        initial_validation=initial, final_validation=final,
        auxiliary_objective_improved=final['auxiliary_objective'] < initial['auxiliary_objective'],
        base_tensors_bitwise_unchanged=True, original_pv_probe_max_abs=probe_delta,
        trainable_parameters=receipt['trainable_parameters'], q_labels=0,
        heads_sha256=sha(output / 'heads_epoch01.pt'), resume_sha256=sha(output / 'aux_resume.pt'),
        training_seconds=time.perf_counter()-seconds, production_replaced=False)
    save_json(output / 'summary.json', summary)
    save_json(output / 'status.json', summary)
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
