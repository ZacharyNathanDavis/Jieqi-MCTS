"""Explicit prepare/train/export CLI; never promotes or contacts the cloud."""
import argparse
import copy
import json
import math
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'search/tools'), str(HERE)]
from data import GameDataset, make_manifest, sha
from model import AuxiliaryNBT3, SCHEMA, supervised_loss
from network_model_factory import load_checkpoint_model, export_checkpoint_model


def save_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    tmp.replace(path)


def save_torch(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    torch.save(value, tmp)
    tmp.replace(path)


def assert_output(path):
    path = Path(path).resolve()
    if not path.is_relative_to(HERE) or path == HERE:
        raise ValueError('Candidate output must be a new subdirectory of this maintenance experiment')
    return path


def validate_config(config):
    if config.get('schema') != SCHEMA or len(config['short_lambdas']) != 2 or len(config['future_plies']) != 2:
        raise ValueError('Expected pinned two-horizon auxiliary config')
    if (any(not math.isfinite(x) or not 0 <= x < 1 for x in config['short_lambdas'])
            or any(not isinstance(x, int) or x < 1 for x in config['future_plies'])
            or not math.isfinite(config['soft_policy_temperature']) or config['soft_policy_temperature'] < 1
            or any(not math.isfinite(x) or x < 0 for x in config['loss_weights'].values())
            or config['batch_size'] < 1 or config['learning_rate'] <= 0
            or config['q_min_visits'] < 1 or config['q_pair_min_visits'] < config['q_min_visits']):
        raise ValueError('Invalid loss weights, horizons or optimization settings')


def evaluate(model, parent, dataset, ids, config, device):
    model.eval()
    totals, denominators = {}, {}
    coverage = dict(q_labeled_rows=0, q_labeled_actions=0, q_pairs=0, rows=0)
    with torch.no_grad():
        for start in range(0, len(ids), config['batch_size']):
            batch = dataset.batch(ids[start:start + config['batch_size']], device=device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
                output = model(batch['board'], batch['globals'])
                anchor = parent(batch['board'], batch['globals'])
            _, losses, metrics = supervised_loss(output, batch, config, anchor)
            weight = float(batch['weight'].sum())
            for name, value in losses.items():
                # Conditional losses use the sum of their eligible row weights.
                eligible = (batch['q_mask'].any(-1) if name == 'action_q' else
                    (batch['future_mask'].sum(-1)) if name == 'future_board' else None)
                if name == 'q_pair':
                    ok = batch['q_mask'] & (batch['q_support'] >= config['q_pair_min_visits'])
                    diff = batch['q'][:, :, None] - batch['q'][:, None, :]
                    eligible = (ok[:, :, None] & ok[:, None, :] &
                        (diff > config['q_pair_margin'])).flatten(1).any(-1)
                denominator = weight if eligible is None else float((batch['weight'] * eligible).sum())
                totals[name] = totals.get(name, 0.) + float(value) * denominator
                denominators[name] = denominators.get(name, 0.) + denominator
            for k in coverage:
                coverage[k] += metrics[k]
    result = {k: totals[k] / max(denominators[k], 1e-12) for k in totals}
    result.update(coverage=coverage, positions=len(ids))
    # Select only on original P/V tasks, never because a new auxiliary is easy.
    result['selection_objective'] = result['value'] + config['loss_weights']['policy'] * result['policy']
    return result


def run(args):
    config = json.loads(args.config.read_text(encoding='utf-8'))
    validate_config(config)
    if args.command == 'prepare':
        out = assert_output(args.out)
        out.mkdir(parents=True, exist_ok=False)
        result = make_manifest(args.data, out / 'manifest.json', args.validation_fraction)
        print(json.dumps(dict(games=result['games'], positions=result['positions'],
            manifest=str(out / 'manifest.json'), rulespec_sha256=result['rulespec_sha256'],
            skipped_duplicates=len(result['skipped_duplicate_files']))))
        return
    if args.command == 'export':
        state = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
        if state.get('architecture') != 'jieqi_nbt3_256x128_4x3_ff256_v1':
            raise ValueError('Export requires the stripped base checkpoint, not aux_resume.pt')
        output = assert_output(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        if output.exists():
            raise ValueError('Do not overwrite an existing export')
        base = load_checkpoint_model(state, 'cpu').eval()
        export_checkpoint_model(base, output, torch.device('cpu'))
        print(json.dumps(dict(onnx=str(output), sha256=sha(output))))
        return
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested; no CPU fallback')
    torch.set_num_threads(2)
    torch.manual_seed(config['seed'])
    np.random.seed(config['seed'])
    if args.epochs < 1 or args.max_steps < 0:
        raise ValueError('Invalid epochs/step cap')
    out = assert_output(args.out)
    out.mkdir(parents=True, exist_ok=False)
    config['parent_checkpoint'] = str(args.parent or ROOT / config['parent_checkpoint'])
    if args.batch_size:
        if args.batch_size < 1:
            raise ValueError('Invalid batch size')
        config['batch_size'] = args.batch_size
    dataset = GameDataset(args.manifest, config)
    for name in ('train', 'validation'):
        if not len(dataset.ids[name]):
            raise ValueError('Need nonempty whole-game train/validation splits')
    state = torch.load(config['parent_checkpoint'], map_location='cpu', weights_only=False)
    base = load_checkpoint_model(state, device)
    parent = copy.deepcopy(base).requires_grad_(False).eval()
    model = AuxiliaryNBT3(base).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['learning_rate'],
                                  weight_decay=config['weight_decay'])
    resume = None
    if args.resume:
        resume = torch.load(args.resume, map_location='cpu', weights_only=False)
        if (resume.get('schema') != SCHEMA or resume.get('config') != config
                or resume['run']['parent_sha256'] != sha(config['parent_checkpoint'])
                or resume['run']['manifest_sha256'] != sha(args.manifest)
                or resume['history'][-1]['partial_epoch']):
            raise ValueError('Resume requires identical config/data/parent and a completed epoch')
        model.load_state_dict(resume['state_dict'], strict=True)
        optimizer.load_state_dict(resume['optimizer'])
        torch.set_rng_state(resume['torch_rng_state'])
        np.random.set_state(resume['numpy_rng_state'])
        if device.type == 'cuda' and resume['cuda_rng_state'] is not None:
            torch.cuda.set_rng_state_all(resume['cuda_rng_state'])
    receipt = dict(schema=SCHEMA, config=config, parent_sha256=sha(config['parent_checkpoint']),
        parent_architecture=state['architecture'], parent_epoch=state.get('epoch'),
        parent_abj_epoch=state.get('parent_abj_epoch'), manifest_sha256=sha(args.manifest),
        train_positions=len(dataset.ids['train']), validation_positions=len(dataset.ids['validation']),
        device=str(device), gpu=torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
        requested_epochs=args.epochs, max_steps=args.max_steps, selection='terminal Brier + weighted policy CE',
        auxiliary_parameters=sum(p.numel() for p in model.parameters()) - sum(p.numel() for p in base.parameters()))
    save_json(out / 'run.json', receipt)
    history = copy.deepcopy(resume['history']) if resume else []
    steps = resume['steps'] if resume else 0
    best = math.inf
    initial = evaluate(model, parent, dataset, dataset.ids['validation'], config, device)
    save_json(out / 'initial_validation.json', initial)
    if resume:
        receipt['parent_reference_objective'] = resume['run'].get('parent_reference_objective')
        if receipt['parent_reference_objective'] is None:
            receipt['parent_reference_objective'] = json.loads(
                (args.resume.resolve().parent / 'initial_validation.json').read_text(encoding='utf-8'))['selection_objective']
    else:
        receipt['parent_reference_objective'] = initial['selection_objective']
    save_json(out / 'run.json', receipt)
    if resume:
        previous_best = args.resume.resolve().parent / 'best_base.pt'
        if sha(previous_best) != resume['best_base_sha256']:
            raise ValueError('Resume best candidate changed or is missing')
        best = resume['best_objective']
        shutil.copyfile(previous_best, out / 'best_base.pt')
    started = time.perf_counter()
    first_epoch = resume['epoch'] + 1 if resume else 1
    starting_steps = steps
    for epoch in range(first_epoch, first_epoch + args.epochs):
        model.train()
        ids = np.concatenate(list(dataset.training_order(config['seed'] + epoch)))
        sums, nrows = {}, 0
        for offset in range(0, len(ids), config['batch_size']):
            batch = dataset.batch(ids[offset:offset + config['batch_size']],
                seed=config['seed'] + steps, mirror=True, device=device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
                output = model(batch['board'], batch['globals'])
                with torch.no_grad():
                    anchor = parent(batch['board'], batch['globals'])
            total, losses, coverage = supervised_loss(output, batch, config, anchor)
            if not torch.isfinite(total):
                raise ValueError('Nonfinite training loss')
            total.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            steps += 1
            nrows += len(batch['outcome'])
            for k, v in losses.items():
                sums[k] = sums.get(k, 0.) + float(v.detach()) * len(batch['outcome'])
            save_json(out / 'status.json', dict(state='TRAINING', epoch=epoch, steps=steps,
                train_rows_this_epoch=nrows, seconds=time.perf_counter() - started,
                gradient_norm=float(norm), losses={k: float(v.detach()) for k, v in losses.items()}, coverage=coverage))
            if args.max_steps and steps - starting_steps >= args.max_steps:
                break
        validation = evaluate(model, parent, dataset, dataset.ids['validation'], config, device)
        metrics = dict(epoch=epoch, steps=steps, train_rows=nrows,
            partial_epoch=nrows < len(ids), training={k: v / nrows for k, v in sums.items()}, validation=validation)
        history.append(metrics)
        metadata = dict(epoch=epoch, auxiliary_supervision=SCHEMA, parent_sha256=receipt['parent_sha256'],
            manifest_sha256=receipt['manifest_sha256'], validation=validation, partial_epoch=metrics['partial_epoch'])
        save_torch(out / f'base_epoch{epoch:02d}.pt', model.base_checkpoint(**metadata))
        if validation['selection_objective'] < best:
            best = validation['selection_objective']
            save_torch(out / 'best_base.pt', model.base_checkpoint(**metadata))
        save_torch(out / 'aux_resume.pt', model.training_checkpoint(config, epoch=epoch, steps=steps,
            optimizer=optimizer.state_dict(), history=history, run=receipt,
            best_objective=best, best_base_sha256=sha(out / 'best_base.pt'),
            torch_rng_state=torch.get_rng_state(), numpy_rng_state=np.random.get_state(),
            cuda_rng_state=torch.cuda.get_rng_state_all() if device.type == 'cuda' else None))
        save_json(out / 'history.json', history)
        print(json.dumps(metrics), flush=True)
        if args.max_steps and steps - starting_steps >= args.max_steps:
            break
    save_json(out / 'status.json', dict(state='COMPLETE', epochs=len(history), steps=steps,
        initial_selection_objective=initial['selection_objective'], best_selection_objective=best,
        parent_reference_objective=receipt['parent_reference_objective'],
        better_than_parent=best < receipt['parent_reference_objective'],
        seconds=time.perf_counter() - started, production_replaced=False))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, default=HERE / 'config.json')
    sub = p.add_subparsers(dest='command', required=True)
    prepare = sub.add_parser('prepare')
    prepare.add_argument('--data', type=Path, nargs='+', required=True)
    prepare.add_argument('--out', type=Path, required=True)
    prepare.add_argument('--validation-fraction', type=float, default=.1)
    train = sub.add_parser('train')
    train.add_argument('--manifest', type=Path, required=True)
    train.add_argument('--out', type=Path, required=True)
    train.add_argument('--parent', type=Path)
    train.add_argument('--resume', type=Path, help='aux_resume.pt after a complete epoch; --epochs adds epochs')
    train.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    train.add_argument('--epochs', type=int, default=1)
    train.add_argument('--batch-size', type=int)
    train.add_argument('--max-steps', type=int, default=0)
    export = sub.add_parser('export')
    export.add_argument('--checkpoint', type=Path, required=True)
    export.add_argument('--output', type=Path, required=True)
    run(p.parse_args())


if __name__ == '__main__':
    main()
