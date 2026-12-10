"""Continue the frozen-base head calibration for three additional epochs."""
import argparse
import copy
import json
import math
from pathlib import Path
import shutil
import sys
import time
import traceback

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'search/tools'), str(HERE)]
from calibrate import evaluate, EXPECTED_PARENT
from data import GameDataset, sha
from model import AuxiliaryNBT3, supervised_loss
from network_model_factory import load_checkpoint_model
from train import save_json, save_torch, validate_config


def restore(source, manifest, device):
    """Strict full optimizer continuation, with the same original model frozen."""
    summary = json.loads((source / 'summary.json').read_text(encoding='utf-8'))
    saved = torch.load(source / 'aux_resume.pt', map_location='cpu', weights_only=False)
    previous_request = saved['request']
    if (summary['state'] != 'COMPLETE' or saved['epoch'] != 1 or saved['steps'] != 147
            or sha(source / 'aux_resume.pt') != summary['resume_sha256']
            or sha(source / 'heads_epoch01.pt') != summary['heads_sha256']
            or previous_request['parent_sha256'] != EXPECTED_PARENT
            or previous_request['manifest_sha256'] != sha(manifest)):
        raise ValueError('Completed epoch01, its artifacts, or original data identity changed')
    config = copy.deepcopy(saved['config'])
    validate_config(config)
    parent_path = Path(previous_request['parent'])
    if not parent_path.is_absolute():
        parent_path = ROOT / parent_path
    if sha(parent_path) != EXPECTED_PARENT:
        raise ValueError('Parent checkpoint identity mismatch')
    state = torch.load(parent_path, map_location='cpu', weights_only=False)
    model = AuxiliaryNBT3(load_checkpoint_model(state, device)).to(device)
    model.load_state_dict(saved['state_dict'], strict=True)
    parameters = model.freeze_for_head_calibration(q_labels=False)
    optimizer = torch.optim.AdamW(parameters, lr=config['learning_rate'], weight_decay=config['weight_decay'])
    optimizer.load_state_dict(saved['optimizer'])
    if any(p.requires_grad for p in model.base.parameters()) or any(p.requires_grad for p in model.action_q.parameters()):
        raise ValueError('Original or unsupported action-Q head was unfrozen')
    if any(not torch.equal(tensor.detach().cpu(), state['state_dict'][name])
           for name, tensor in model.base.state_dict().items()):
        raise ValueError('Resume original base differs from pinned parent')
    names = [name for name, param in model.named_parameters() if param.requires_grad]
    if names != previous_request['trainable_names']:
        raise ValueError('Trainable parameter ordering/scope changed')
    optimizer_steps = {int(value['step']) for value in optimizer.state.values() if 'step' in value}
    if optimizer_steps != {147}:
        raise ValueError('Optimizer moments/step counters did not continue epoch01')
    return model, optimizer, saved, state


def run(args, output):
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested, no CPU fallback')
    if args.epochs != 3:
        raise ValueError('This continuation is locked to the authorized three extra epochs')
    torch.set_num_threads(2)
    torch.manual_seed(20261129)
    np.random.seed(20261129)
    source = args.source.resolve()
    model, optimizer, previous, parent_state = restore(source, args.manifest, device)
    config = copy.deepcopy(previous['config'])
    dataset = GameDataset(args.manifest, config)
    if (len(dataset.ids['train']) != 150094 or len(dataset.ids['validation']) != 15727
            or len(dataset.entries) != 1785):
        raise ValueError('Original whole-game split/count changed')
    original_q = {name: value.detach().cpu().clone() for name, value in model.action_q.state_dict().items()}
    parameters = [p for p in model.parameters() if p.requires_grad]
    request = dict(schema='nbt3_aux_heads_continue_v1', source=str(source),
        source_resume_sha256=sha(source / 'aux_resume.pt'), original_parent_sha256=EXPECTED_PARENT,
        manifest_sha256=sha(args.manifest), config=config, previous_epoch=1, additional_epochs=3,
        final_epoch=4, total_steps_expected=588, train_positions_per_epoch=150094,
        validation_positions=15727, trainable_names=[n for n, p in model.named_parameters() if p.requires_grad],
        trainable_parameters=sum(p.numel() for p in parameters), base_frozen=True, unlabeled_q_frozen=True,
        optimizer_resumed=True, initial_optimizer_steps=147,
        gpu=torch.cuda.get_device_name(0) if device.type == 'cuda' else None,
        source_sha256={name: sha(HERE / name) for name in ['continue_calibration.py', 'calibrate.py', 'model.py', 'data.py']})
    save_json(output / 'request.json', request)
    reference_metrics = previous['final_validation']
    history = [dict(epoch=1, total_steps=147, validation=reference_metrics,
                    heads_sha256=sha(source / 'heads_epoch01.pt'), source=str(source))]
    best_epoch, best_metric = 1, reference_metrics['auxiliary_objective']
    shutil.copyfile(source / 'heads_epoch01.pt', output / 'best_heads.pt')
    probe = dataset.batch(dataset.ids['validation'][:7], device=device)
    model.eval()
    with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
        predictions = model(probe['board'], probe['globals'])
    reference_probe = {k: predictions[k].detach().clone() for k in ('value', 'policy')}
    initial_optimizer_steps = sorted({int(v['step']) for v in optimizer.state.values() if 'step' in v})
    save_json(output / 'preflight.json', dict(passed=True, base_frozen=True, q_frozen=True,
        optimizer_steps=initial_optimizer_steps, resumed_epoch=1, trainable_parameters=request['trainable_parameters']))
    steps, all_positions = previous['steps'], 0
    started = time.perf_counter()
    for epoch in (2, 3, 4):
        order = np.concatenate(list(dataset.training_order(config['seed'] + epoch - 1)))
        if len(order) != 150094 or len(np.unique(order)) != 150094:
            raise ValueError('Incomplete or repeated epoch row coverage')
        positions, sums = 0, {}
        model.train()
        model.base.eval()
        for offset in range(0, len(order), config['batch_size']):
            batch = dataset.batch(order[offset:offset + config['batch_size']],
                seed=config['seed'] + steps, mirror=True, device=device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
                predictions = model(batch['board'], batch['globals'])
            loss, losses, _ = supervised_loss(predictions, batch, config)
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite loss')
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(parameters, 5, error_if_nonfinite=True)
            if any(p.grad is not None for p in model.base.parameters()) or any(p.grad is not None for p in model.action_q.parameters()):
                raise ValueError('Frozen model/Q received gradients')
            optimizer.step()
            steps += 1
            positions += len(batch['outcome'])
            all_positions += len(batch['outcome'])
            for name, value in losses.items():
                sums[name] = sums.get(name, 0.) + float(value.detach()) * len(batch['outcome'])
            if steps % 10 == 0 or positions == len(order):
                report = dict(state='TRAINING', epoch=epoch, total_steps=steps, epoch_positions=positions,
                    epoch_total=len(order), continuation_positions=all_positions,
                    seconds=time.perf_counter()-started, gradient_norm=float(norm))
                save_json(output / 'status.json', report)
                print(json.dumps(report), flush=True)
        save_json(output / 'status.json', dict(state='VALIDATING', epoch=epoch, total_steps=steps,
                                               continuation_positions=all_positions))
        metrics = evaluate(model, dataset, config, device)
        for name, tensor in model.base.state_dict().items():
            if not torch.equal(tensor.detach().cpu(), parent_state['state_dict'][name]):
                raise ValueError(f'Original base changed: {name}')
        for name, tensor in model.action_q.state_dict().items():
            if not torch.equal(tensor.detach().cpu(), original_q[name]):
                raise ValueError('Unsupported action-Q head changed')
        if metrics['value'] != reference_metrics['value'] or metrics['policy'] != reference_metrics['policy']:
            raise ValueError('Original main value/policy validation changed')
        with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
            probe_after = model(probe['board'], probe['globals'])
        delta = {k: float((probe_after[k] - reference_probe[k]).abs().max()) for k in reference_probe}
        if any(delta.values()):
            raise ValueError('Original P/V probe changed')
        heads_path = output / f'heads_epoch{epoch:02d}.pt'
        save_torch(heads_path, dict(schema='nbt3_aux_calibrated_heads_v1',
            auxiliary_state_dict={n: v for n, v in model.state_dict().items() if not n.startswith('base.')},
            parent_sha256=EXPECTED_PARENT, config=config, epoch=epoch, validation=metrics,
            trained_heads=['wdl', 'short', 'error', 'moves_left', 'soft_policy', 'future'], q_labels=0))
        history.append(dict(epoch=epoch, total_steps=steps, train_positions=positions,
            training={k: v / positions for k, v in sums.items()}, validation=metrics,
            original_pv_probe_max_abs=delta, heads_sha256=sha(heads_path)))
        if metrics['auxiliary_objective'] < best_metric:
            best_epoch, best_metric = epoch, metrics['auxiliary_objective']
            shutil.copyfile(heads_path, output / 'best_heads.pt')
        resume_path = output / f'aux_resume_epoch{epoch:02d}.pt'
        save_torch(resume_path, model.training_checkpoint(config, epoch=epoch, steps=steps,
            optimizer=optimizer.state_dict(), request=request, history=history,
            torch_rng_state=torch.get_rng_state(), numpy_rng_state=np.random.get_state(),
            cuda_rng_state=torch.cuda.get_rng_state_all() if device.type == 'cuda' else None))
        history[-1]['resume_sha256'] = sha(resume_path)
        save_json(output / 'history.json', history)
        print(json.dumps(history[-1]), flush=True)
    report = dict(state='COMPLETE', additional_epochs=3, cumulative_epochs=4,
        total_steps=steps, continuation_train_positions=all_positions,
        initial_validation=reference_metrics, final_validation=history[-1]['validation'],
        best_epoch=best_epoch, best_auxiliary_objective=best_metric,
        all_original_tensors_unchanged=True, unsupported_q_unchanged=True,
        original_pv_probe_max_abs=history[-1]['original_pv_probe_max_abs'],
        training_seconds=time.perf_counter()-started,
        best_heads_sha256=sha(output / 'best_heads.pt'), production_replaced=False)
    save_json(output / 'summary.json', report)
    save_json(output / 'status.json', report)
    print(json.dumps(report), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, default=HERE / 'local_heads_epoch01')
    p.add_argument('--manifest', type=Path, default=HERE / 'prepared_heads_cloud/manifest.json')
    p.add_argument('--out', type=Path, default=HERE / 'local_heads_epochs02_04')
    p.add_argument('--epochs', type=int, default=3)
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    args = p.parse_args()
    output = args.out.resolve()
    if not output.is_relative_to(HERE) or output == HERE or output.exists():
        raise ValueError('Require a new maintenance output directory')
    output.mkdir(parents=True)
    try:
        run(args, output)
    except BaseException:
        save_json(output / 'failure.json', dict(error=traceback.format_exc()))
        raise


if __name__ == '__main__':
    main()
