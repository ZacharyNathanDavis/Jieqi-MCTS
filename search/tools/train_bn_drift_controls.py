#!/usr/bin/env python3
"""Run matched BN-statistics versus weight fine-tuning controls."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from train_cnn_v2_candidate import (
    JieqiNet,
    evaluate,
    load_batch,
    mirror_batch,
    open_dataset,
    target_probabilities,
)


ARMS = ("bn_stats_only", "weights_only", "weights_and_bn")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save_json(path: Path, value: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def state_delta(before, model):
    after = model.state_dict()
    param_squares = 0.0
    param_max = 0.0
    param_count = 0
    bn_squares = 0.0
    bn_max = 0.0
    bn_count = 0
    bn_changed = 0
    tracked_batches = 0
    parameters = dict(model.named_parameters())
    for name, initial in before.items():
        final = after[name].detach().cpu()
        if name.endswith("running_mean") or name.endswith("running_var"):
            difference = (final.float() - initial.float()).abs()
            bn_squares += float((difference * difference).sum())
            bn_count += difference.numel()
            if difference.numel():
                bn_max = max(bn_max, float(difference.max()))
            bn_changed += int(torch.count_nonzero(difference).item())
        elif name.endswith("num_batches_tracked"):
            tracked_batches += int(final.item() - initial.item())
        elif name in parameters:
            difference = (final.float() - initial.float()).abs()
            param_squares += float((difference * difference).sum())
            param_count += difference.numel()
            if difference.numel():
                param_max = max(param_max, float(difference.max()))
    return {
        "parameter_rms_delta": math.sqrt(param_squares / max(1, param_count)),
        "parameter_max_abs_delta": param_max,
        "bn_running_rms_delta": math.sqrt(bn_squares / max(1, bn_count)),
        "bn_running_max_abs_delta": bn_max,
        "bn_running_elements_changed": bn_changed,
        "bn_batches_tracked_delta": tracked_batches,
    }


def load_model(checkpoint_path: Path, device: torch.device):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = JieqiNet(
        channels=checkpoint["channels"], blocks=checkpoint["blocks"],
        policy_dim=checkpoint["policy_dim"],
    )
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.to(device)
    if device.type == "cuda":
        model.to(memory_format=torch.channels_last)
    return checkpoint, model


def run_arm(name, *, rows, train_ids, val_ids, checkpoint_path, checkpoint,
            k, target_mix, args, device, out_dir):
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    _, model = load_model(checkpoint_path, device)
    initial = {key: value.detach().cpu().clone()
               for key, value in model.state_dict().items()}
    baseline_metrics = evaluate(
        model, rows, val_ids, device, args.eval_batch_size, k, target_mix
    )
    if name == "baseline":
        torch.save({"state_dict": initial, "source_checkpoint": str(checkpoint_path)},
                   out_dir / "baseline.pt")
        result = {"arm": name, "epochs": [], "metrics": baseline_metrics,
                  "deltas": state_delta(initial, model)}
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return result

    bn_only = name == "bn_stats_only"
    update_bn = name == "weights_and_bn" or bn_only
    trainable = []
    if bn_only:
        for parameter in model.parameters():
            parameter.requires_grad_(False)
    else:
        trainable = [parameter for parameter in model.parameters()]
    optimizer = (torch.optim.AdamW(
        trainable, lr=args.learning_rate, weight_decay=args.weight_decay
    ) if not bn_only else None)
    batches_per_epoch = math.ceil(len(train_ids) / args.batch_size)
    total_steps = args.epochs * batches_per_epoch
    scheduler = (torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.learning_rate, total_steps=total_steps,
        pct_start=0.05, anneal_strategy="cos",
    ) if optimizer is not None else None)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    rng = np.random.default_rng(args.seed + 17)
    history = []
    best_brier = float("inf")
    best_state = None

    for epoch in range(args.epochs):
        if update_bn:
            model.train()
        else:
            model.eval()
        order = rng.permutation(train_ids)
        started = time.perf_counter()
        value_loss_sum = 0.0
        seen = 0
        for step, start in enumerate(range(0, len(order), args.batch_size), 1):
            selected = order[start:start + args.batch_size]
            if len(selected) < 2:
                continue
            board, global_features, scores, outcomes, _ = load_batch(
                rows, selected, device
            )
            mirror_batch(board, torch.zeros(len(selected), device=device,
                                            dtype=torch.long), args.mirror)
            if device.type == "cuda":
                board = board.contiguous(memory_format=torch.channels_last)
            if bn_only:
                with torch.no_grad(), torch.autocast(
                    device_type=device.type, dtype=torch.float16,
                    enabled=device.type == "cuda",
                ):
                    model(board, global_features)
            else:
                target = target_probabilities(scores, outcomes, k, target_mix)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, dtype=torch.float16,
                                    enabled=device.type == "cuda"):
                    probability, _ = model(board, global_features)
                    loss = F.mse_loss(probability.float(), target.float())
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable, 5.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                value_loss_sum += float(loss.detach()) * len(selected)
                seen += len(selected)
            if args.log_every_batches and step % args.log_every_batches == 0:
                print(json.dumps({"arm": name, "epoch": epoch + 1,
                                  "step": step, "steps_per_epoch": batches_per_epoch,
                                  "elapsed_seconds": time.perf_counter() - started},
                                 ensure_ascii=True), flush=True)

        metrics = evaluate(model, rows, val_ids, device,
                           args.eval_batch_size, k, target_mix)
        metrics.update({
            "arm": name, "epoch": epoch + 1,
            "train_records_seen": len(train_ids),
            "train_value_mse": value_loss_sum / max(1, seen) if not bn_only else None,
            "steps": batches_per_epoch,
            "seconds": time.perf_counter() - started,
            "learning_rate_end": scheduler.get_last_lr()[0] if scheduler else None,
        })
        history.append(metrics)
        print(json.dumps(metrics, ensure_ascii=True), flush=True)
        if metrics["value_brier_result"] < best_brier:
            best_brier = metrics["value_brier_result"]
            best_state = {key: tensor.detach().cpu().clone()
                          for key, tensor in model.state_dict().items()}
            torch.save({
                "state_dict": best_state,
                "channels": checkpoint["channels"],
                "blocks": checkpoint["blocks"],
                "policy_dim": checkpoint["policy_dim"],
                "target_mix": target_mix,
                "policy_weight": 0.0,
                "score_scale_k": k,
                "epoch": epoch + 1,
                "metrics": metrics,
                "seed": args.seed,
                "source_checkpoint_sha256": sha256(checkpoint_path),
                "bn_control_arm": name,
            }, out_dir / f"{name}.pt")
        save_json(out_dir / f"{name}_history.json", history)

    if best_state is None:
        raise RuntimeError(f"no checkpoint saved for arm {name}")
    saved = model.state_dict()
    model.load_state_dict(best_state)
    result = {
        "arm": name,
        "baseline_metrics_on_validation": baseline_metrics,
        "best_metrics": history[min(range(len(history)),
                                    key=lambda i: history[i]["value_brier_result"])],
        "history": history,
        "deltas_from_initial": state_delta(initial, model),
        "checkpoint": f"{name}.pt",
        "checkpoint_bytes": (out_dir / f"{name}.pt").stat().st_size,
    }
    del saved, model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--eval-batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--cpu-threads", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20261114)
    parser.add_argument("--log-every-batches", type=int, default=250)
    parser.add_argument("--no-mirror", dest="mirror", action="store_false")
    parser.set_defaults(mirror=True)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.eval_batch_size, args.cpu_threads) <= 0:
        parser.error("epochs, batch sizes and cpu threads must be positive")
    dataset = args.dataset.resolve()
    checkpoint_path = args.checkpoint.resolve()
    out_dir = args.output_dir.resolve()
    if not dataset.is_file() or not checkpoint_path.is_file():
        raise FileNotFoundError("dataset and source checkpoint must exist")
    if out_dir.exists():
        raise FileExistsError(f"refusing to overwrite {out_dir}")
    checkpoint_meta = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    target_mix = float(checkpoint_meta["target_mix"])
    k = float(checkpoint_meta["score_scale_k"])
    if not math.isfinite(k) or k <= 0:
        raise ValueError("source checkpoint has invalid score scale")
    rows, train_ids, val_ids, dataset_info = open_dataset(dataset)
    out_dir.mkdir(parents=True)
    torch.set_num_threads(args.cpu_threads)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(0)
        torch.backends.cuda.matmul.allow_tf32 = True

    summary = {
        "status": "running",
        "dataset": str(dataset),
        "dataset_sha256": sha256(dataset),
        "dataset_info": dataset_info,
        "source_checkpoint": str(checkpoint_path),
        "source_checkpoint_sha256": sha256(checkpoint_path),
        "source_target_mix": target_mix,
        "locked_score_scale_k": k,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "torch": torch.__version__,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "seed": args.seed,
        "mirror_augmentation": args.mirror,
        "arms": {},
        "note": "Matched whole-game dataset and optimizer schedule; BN-stat-only arm performs forward passes without parameter updates.",
    }
    save_json(out_dir / "summary.json", summary)
    for arm in ("baseline", *ARMS):
        result = run_arm(
            arm, rows=rows, train_ids=train_ids, val_ids=val_ids,
            checkpoint_path=checkpoint_path, checkpoint=checkpoint_meta,
            k=k, target_mix=target_mix, args=args, device=device,
            out_dir=out_dir,
        )
        summary["arms"][arm] = result
        save_json(out_dir / "summary.json", summary)
    summary["status"] = "complete"
    summary["finished_unix"] = time.time()
    save_json(out_dir / "summary.json", summary)
    print(json.dumps({"training_complete": True,
                      "summary": str(out_dir / "summary.json"),
                      "arms": list(summary["arms"])}, ensure_ascii=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
