"""Standalone five-epoch ABJ fine-tuning. Never promotes a production model."""
import argparse
import contextlib
import json
import math
import os
import random
import signal
import sys
import time
import traceback
from pathlib import Path
from control import file_lock

# Each reader gets one thread. The trainer sets its own explicit thread count.
for _key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '1'
import numpy as np
import torch
from train_model import initialize, SCHEMA, ROOT
from data import Catalog, game_loader, groups, microbatches, sha
from losses import WEIGHTS, denominators, numerators, objective, normalized

HERE = Path(__file__).resolve().parent
STOP = False


def save_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    with temp.open('w', encoding='utf-8', newline='\n') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n'); f.flush(); os.fsync(f.fileno())
    os.replace(temp, path)


def save_torch(path, value):
    temp = Path(str(path) + f'.{os.getpid()}.tmp')
    with temp.open('wb') as f:
        torch.save(value, f); f.flush(); os.fsync(f.fileno())
    os.replace(temp, path)


def verify_bundle():
    path = ROOT / 'bundle.json'
    if not path.exists():
        return 'development'
    m = json.loads(path.read_text(encoding='utf-8'))
    for rel, checksum in m['files'].items():
        if sha(ROOT / rel) != checksum:
            raise ValueError('Training package changed: ' + rel)
    return sha(path)


def stop_signal(*_):
    global STOP
    STOP = True


def rng_state():
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])


def restore_rng(state):
    random.setstate(state['python']); np.random.set_state(state['numpy']); torch.set_rng_state(state['torch'])
    if state['cuda']:
        torch.cuda.set_rng_state_all(state['cuda'])


def precision(device, name):
    if device.type == 'cpu':
        return 'fp32'
    if name == 'auto':
        return 'bf16' if torch.cuda.is_bf16_supported() else 'fp16'
    if name == 'bf16' and not torch.cuda.is_bf16_supported():
        raise ValueError('GPU does not support BF16; use --precision fp16')
    return name


def autocast(device, name):
    return torch.autocast(device.type, dtype=torch.bfloat16 if name == 'bf16' else torch.float16) if name != 'fp32' else contextlib.nullcontext()


def move(batch, device):
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def group_denominators(parts, device):
    d = {k: torch.zeros((), dtype=torch.float32) for k in WEIGHTS}
    for part in parts:
        for k, v in denominators(part).items():
            d[k] += v
    return {k: v.to(device) for k, v in d.items()}


def optimizer_group(model, optimizer, scaler, parts, device, dtype, microbatch):
    """OOM retries only forward/backward, before any optimizer update."""
    d = group_denominators(parts, device)
    while True:
        optimizer.zero_grad(set_to_none=True)
        nsum = {k: torch.zeros((), device=device) for k in WEIGHTS}
        try:
            for cpu in microbatches(parts, microbatch):
                b = move(cpu, device)
                with autocast(device, dtype):
                    o = model(b['board'], b['globals'])
                n = numerators(o, b)
                loss = objective(n, d)
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite training loss; last complete checkpoint preserved')
                scaler.scale(loss).backward()
                for k in WEIGHTS:
                    nsum[k] += n[k].detach()
                del o, n, loss, b
            break
        except torch.OutOfMemoryError:
            # Clear tensor references in this frame before empty_cache.
            o = n = loss = b = None
            optimizer.zero_grad(set_to_none=True)
            if device.type != 'cuda' or microbatch <= 1:
                raise
            microbatch = max(1, microbatch // 2)
            torch.cuda.empty_cache()
            print('OOM_RETRY microbatch=' + str(microbatch), flush=True)
    scaler.unscale_(optimizer)
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
    if not torch.isfinite(grad_norm):
        raise FloatingPointError('Nonfinite gradients; optimizer not updated; last checkpoint preserved')
    # Any optimizer-stage exception is fatal: a partially updated optimizer is
    # never written over a valid checkpoint.
    scaler.step(optimizer); scaler.update()
    return {k: float(v) for k, v in nsum.items()}, {k: float(v) for k, v in d.items()}, microbatch, float(grad_norm)


def evaluate(model, catalog, args, epoch, device, dtype, publish):
    model.eval(); nsum = {k: 0. for k in WEIGHTS}; dsum = dict(nsum); rows = 0
    counters = dict(root_weight=0., root_squared_error=0., policy_weight=0., policy_correct=0., wdl_weight=0., wdl_correct=0.)
    games = catalog.ordered('validation', epoch, args.seed)
    loader = game_loader(games, dict(game=0, row=0), 'validation', epoch, args.seed, args.loader_workers, device.type == 'cuda')
    last = time.monotonic(); micro = args.microbatch
    with torch.no_grad():
        for parts, cursor in groups(loader, dict(game=0, row=0), args.batch):
            for cpu in microbatches(parts, micro):
                b = move(cpu, device)
                with autocast(device, dtype):
                    o = model(b['board'], b['globals'])
                n, d = numerators(o, b), denominators(b)
                for k in WEIGHTS:
                    nsum[k] += float(n[k]); dsum[k] += float(d[k])
                w = b['weight']; rw = w * b['outcome_mask'] * b['value_mask']
                pw = w * b['outcome_mask'] * b['main_policy_mask']; ww = w * b['outcome_mask']
                counters['root_weight'] += float(rw.sum())
                counters['root_squared_error'] += float((rw * (o['value'] - b['value']).square()).sum())
                counters['policy_weight'] += float(pw.sum())
                counters['policy_correct'] += float((pw * (o['policy'].argmax(-1) == b['main_action'])).sum())
                counters['wdl_weight'] += float(ww.sum())
                counters['wdl_correct'] += float((ww * (o['wdl'].argmax(-1) == b['outcome'])).sum())
                rows += len(w)
            if STOP or (Path(args.out) / 'STOP').exists():
                return None
            if time.monotonic() - last >= 15:
                publish('VALIDATING', validation_rows_done=rows, validation_games_done=cursor['game'])
                last = time.monotonic()
            if args.test_validation_rows and rows >= args.test_validation_rows:
                break
    metrics = normalized(nsum, dsum)
    if not all(math.isfinite(v) for v in metrics.values()):
        raise FloatingPointError('Nonfinite validation metrics')
    return dict(rows=rows, losses=metrics, weighted_loss=sum(WEIGHTS[k] * metrics[k] for k in WEIGHTS),
        label_weight_sums=dsum, actual_root_value_mse=counters['root_squared_error'] / max(counters['root_weight'], 1e-12),
        actual_root_policy_top1=counters['policy_correct'] / max(counters['policy_weight'], 1e-12),
        actual_root_wdl_accuracy=counters['wdl_correct'] / max(counters['wdl_weight'], 1e-12),
        root_metric_weights=counters)


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', default='/root/autodl-tmp/abj_train_only_20261205/index.json')
    p.add_argument('--out', default='/root/autodl-tmp/abj_route_training_20261205')
    p.add_argument('--init', default=str(ROOT / 'weights/abj_epoch06_sp_epoch01.pt'))
    p.add_argument('--epochs', type=int, default=5)
    p.add_argument('--batch', type=int, default=1024)
    p.add_argument('--microbatch', type=int, default=128)
    p.add_argument('--loader-workers', type=int, default=12)
    p.add_argument('--cpu-threads', type=int, default=4)
    p.add_argument('--lr-base', type=float, default=2e-5)
    p.add_argument('--lr-head', type=float, default=1e-4)
    p.add_argument('--weight-decay', type=float, default=.01)
    p.add_argument('--warmup-steps', type=int, default=1000)
    p.add_argument('--seed', type=int, default=20261205)
    p.add_argument('--precision', choices=('auto', 'bf16', 'fp16', 'fp32'), default='auto')
    p.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    p.add_argument('--checkpoint-seconds', type=int, default=120)
    p.add_argument('--max-steps', type=int, default=0, help='Stop after this cumulative step; 0 means the full run')
    p.add_argument('--test-validation-rows', type=int, default=0, help='CPU regression only; must be 0 for formal training')
    p.add_argument('--preflight', action='store_true')
    p.add_argument('--test-interrupt-during-validation', action='store_true', help=argparse.SUPPRESS)
    return p.parse_args()


def run(args):
    global STOP
    if min(args.epochs, args.batch, args.microbatch, args.cpu_threads) < 1 or args.loader_workers < 0:
        raise ValueError('Invalid training sizes')
    if args.test_validation_rows and args.device != 'cpu':
        raise ValueError('Formal GPU validation cannot be truncated')
    out = Path(args.out).resolve(); args.out = str(out); out.mkdir(parents=True, exist_ok=True)
    signal.signal(signal.SIGINT, stop_signal); signal.signal(signal.SIGTERM, stop_signal)
    bundle = verify_bundle()
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable. Select a working PyTorch/CUDA GPU image; no silent CPU fallback')
    torch.set_num_threads(args.cpu_threads)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = True
    dtype = precision(device, args.precision)
    started = time.monotonic(); info = dict(pid=os.getpid(), device=str(device), precision=dtype, bundle_sha256=bundle)
    def publish(state, **extra):
        info.update(state=state, heartbeat_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
            elapsed_seconds=round(time.monotonic() - started, 2), **extra)
        save_json(out / 'status.json', info)
        print(json.dumps(info, ensure_ascii=False), flush=True)
    publish('CHECKING_DATA')
    catalog = Catalog(args.data)
    info.update(dataset_sha256=catalog.fingerprint, dataset=catalog.totals,
        cpu_threads=args.cpu_threads, loader_workers=args.loader_workers, epochs=args.epochs,
        effective_batch=args.batch, training_started=False, production_promoted=False)
    model = initialize(args.init).to(device)
    base = list(model.network.base.parameters()); ids = {id(p) for p in base}
    heads = [p for p in model.parameters() if id(p) not in ids]
    optimizer = torch.optim.AdamW([dict(params=base, lr=args.lr_base), dict(params=heads, lr=args.lr_head)], weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler('cuda', enabled=device.type == 'cuda' and dtype == 'fp16')
    config = dict(epochs=args.epochs, batch=args.batch, lr_base=args.lr_base, lr_head=args.lr_head,
        weight_decay=args.weight_decay, warmup_steps=args.warmup_steps, seed=args.seed,
        precision=dtype, device=args.device, loss_weights=WEIGHTS, dataset_sha256=catalog.fingerprint,
        initial_sha256=sha(args.init), bundle_sha256=bundle, test_validation_rows=args.test_validation_rows)
    steps_per_epoch = math.ceil(catalog.totals['train']['rows'] / args.batch)
    total_steps = steps_per_epoch * args.epochs
    step = 0; epoch = 0; cursor = dict(game=0, row=0); rows_seen = 0
    best = float('inf'); history = []; micro = args.microbatch
    latest = out / 'latest.pt'
    if latest.exists() and not args.preflight:
        ck = torch.load(latest, map_location='cpu', weights_only=False)
        if ck.get('schema') != SCHEMA or ck.get('config') != config:
            raise ValueError('Resume configuration/dataset/code differs. Use original settings or a fresh --out')
        model.load_state_dict(ck['state_dict'], strict=True); optimizer.load_state_dict(ck['optimizer'])
        scaler.load_state_dict(ck['scaler']); restore_rng(ck['rng'])
        step = ck['step']; epoch = ck['epoch']; cursor = ck['cursor']; rows_seen = ck['rows_seen']
        best = ck['best']; history = ck['history']; micro = ck['microbatch']
        del ck
        publish('RESUMED', step=step, epoch=epoch + 1, cursor=cursor, train_rows_seen=rows_seen)
    def checkpoint():
        payload = dict(schema=SCHEMA, config=config, state_dict=model.state_dict(), optimizer=optimizer.state_dict(),
            scaler=scaler.state_dict(), rng=rng_state(), step=step, epoch=epoch, cursor=cursor,
            rows_seen=rows_seen, best=best, history=history, microbatch=micro)
        save_torch(latest, payload)
    if args.preflight:
        game = next(g for g in catalog.games if g['split'] == 'train')
        from data import Games
        cpu = Games([game], 0, 'train', 0, args.seed)[0]['tensors']
        cpu = {k: v[:min(4, len(v))] for k, v in cpu.items()}
        # Verify the fresh residual heads preserve the base P/V before updates.
        b = move(cpu, device); model.eval()
        with torch.no_grad():
            actual = model(b['board'], b['globals'])
            expected = model.network.base(b['board'], b['globals'])
            if not torch.equal(actual['value'], expected[0]) or not torch.equal(actual['policy'], expected[1]):
                raise ValueError('Fresh route residual changed pretrained P/V')
        model.train(); optimizer.zero_grad(set_to_none=True)
        with autocast(device, dtype):
            o = model(b['board'], b['globals'])
        loss = objective(numerators(o, b), denominators(b)); loss.backward()
        if not torch.isfinite(loss) or any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
            raise FloatingPointError('GPU preflight loss/gradient is nonfinite')
        result = dict(status='PASS', device=str(device), gpu=torch.cuda.get_device_name() if device.type == 'cuda' else 'CPU',
            precision=dtype, dataset=catalog.totals, dataset_sha256=catalog.fingerprint, initialization_PV_identical=True,
            finite_real_label_backward=True, optimizer_updates=0, inference_parameters=sum(p.numel() for p in model.network.parameters()),
            all_parameters=sum(p.numel() for p in model.parameters()), max_memory_allocated=torch.cuda.max_memory_allocated() if device.type == 'cuda' else 0)
        save_json(out / 'preflight.json', result); publish('PREFLIGHT_PASS', result=result); return
    save_json(out / 'config.json', dict(**config, data=str(catalog.index), init=str(Path(args.init).resolve()),
        total_steps=total_steps, steps_per_epoch=steps_per_epoch, loader_workers=args.loader_workers,
        cpu_threads=args.cpu_threads, microbatch=args.microbatch))
    if not latest.exists():
        checkpoint()
    last_save = time.monotonic(); last_report = time.monotonic()
    while epoch < args.epochs:
        train_games = catalog.ordered('train', epoch, args.seed)
        row_offsets = np.r_[0, np.cumsum([g['rows'] for g in train_games])]
        model.train()
        loader = game_loader(train_games, cursor, 'train', epoch, args.seed, args.loader_workers, device.type == 'cuda')
        for parts, next_cursor in groups(loader, cursor, args.batch):
            if STOP or (out / 'STOP').exists() or (args.max_steps and step >= args.max_steps):
                checkpoint(); publish('STOPPED', step=step, epoch=epoch + 1, cursor=cursor, train_rows_seen=rows_seen); return
            warmup = min(args.warmup_steps, max(1, total_steps // 10))
            factor = (step + 1) / warmup if step < warmup else .1 + .9 * .5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total_steps - warmup)))
            for group, lr in zip(optimizer.param_groups, (args.lr_base, args.lr_head)):
                group['lr'] = lr * factor
            n, d, micro, grad = optimizer_group(model, optimizer, scaler, parts, device, dtype, micro)
            step += 1; rows_seen += sum(len(b['weight']) for b in parts); cursor = next_cursor
            info.update(step=step, total_steps=total_steps, epoch=epoch + 1, cursor=cursor,
                train_rows_seen=rows_seen, microbatch=micro, training_started=True,
                epoch_rows_done=int(row_offsets[cursor['game']]) + cursor['row'])
            if time.monotonic() - last_report >= 15 or step == 1:
                metrics = normalized(n, d)
                publish('TRAINING', losses=metrics, weighted_loss=sum(WEIGHTS[k] * metrics[k] for k in WEIGHTS),
                    grad_norm=grad, lr_base=optimizer.param_groups[0]['lr'], lr_head=optimizer.param_groups[1]['lr'])
                last_report = time.monotonic()
            if time.monotonic() - last_save >= args.checkpoint_seconds:
                checkpoint(); last_save = time.monotonic()
            if STOP or (out / 'STOP').exists() or (args.max_steps and step >= args.max_steps):
                checkpoint(); publish('STOPPED', step=step, epoch=epoch + 1, cursor=cursor, train_rows_seen=rows_seen); return
        checkpoint(); publish('VALIDATING', step=step, epoch=epoch + 1, validation_rows_done=0)
        if args.test_interrupt_during_validation:
            publish('STOPPED', step=step, epoch=epoch + 1, cursor=cursor); return
        args.microbatch = micro
        validation = evaluate(model, catalog, args, epoch, device, dtype, publish)
        if validation is None:
            checkpoint(); publish('STOPPED', step=step, epoch=epoch + 1, cursor=cursor); return
        history.append(dict(epoch=epoch + 1, step=step, validation=validation))
        improved = validation['weighted_loss'] < best
        if improved:
            best = validation['weighted_loss']
        inference = model.network.checkpoint(training_schema=SCHEMA, epoch=epoch + 1, step=step,
            dataset_sha256=catalog.fingerprint, validation=validation, initial_sha256=config['initial_sha256'])
        save_torch(out / f'network_epoch{epoch + 1:02}.pt', inference)
        if improved:
            save_torch(out / 'network_best.pt', inference)
        epoch += 1; cursor = dict(game=0, row=0); checkpoint()
        # Full resumable epoch snapshots are independent of the mutable latest.
        import shutil
        tmp = out / f'checkpoint_epoch{epoch:02}.pt.tmp'
        shutil.copyfile(latest, tmp); os.replace(tmp, out / f'checkpoint_epoch{epoch:02}.pt')
        save_json(out / 'history.json', history)
        publish('EPOCH_COMPLETE', epoch=epoch, step=step, validation=validation, best_validation_loss=best)
    publish('COMPLETE', epoch=epoch, step=step, cursor=cursor, train_rows_seen=rows_seen,
        best_validation_loss=best, checkpoint=str(latest), inference=str(out / 'network_best.pt'))


if __name__ == '__main__':
    args = arguments()
    # A separate process-level lock prevents a manual _run or direct train.py
    # invocation from overwriting an active trainer's checkpoints.
    Path(args.out).mkdir(parents=True, exist_ok=True)
    with file_lock(Path(args.out) / 'train.lock', blocking=False):
        try:
            run(args)
        except Exception as exc:
            traceback.print_exc()
            save_json(Path(args.out) / 'status.json', dict(state='FAILED_RESUMABLE', pid=os.getpid(),
                error=repr(exc), latest_checkpoint=str(Path(args.out) / 'latest.pt'), source_data_preserved=True))
            sys.exit(1)
