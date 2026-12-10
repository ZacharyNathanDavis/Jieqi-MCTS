#!/usr/bin/env python3
"""Train scalar-value and ABJ-move policy CNN candidates from JQ2D v3."""
import argparse
import json
import math
from pathlib import Path
import struct
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


HEADER = struct.Struct("<4s10IQQ")
META = struct.Struct("<QI HBB")
AUX = struct.Struct("<hBB")
BOARD_FLOATS = 18 * 10 * 9
GLOBAL_DIM = 20
INPUT_FLOATS = BOARD_FLOATS + GLOBAL_DIM
RECORD_BYTES = META.size + AUX.size + INPUT_FLOATS * 4
DTYPE = np.dtype([
    ("seed", "<u8"), ("gid", "<u4"), ("ply", "<u2"),
    ("side", "u1"), ("outcome", "u1"), ("score", "<i2"),
    ("source", "u1"), ("target", "u1"),
    ("features", "<f4", (INPUT_FLOATS,)),
], align=False)


class ResidualBlock(nn.Module):
    def __init__(self, channels: int, global_channels: int, global_pool: bool):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.global_pool = global_pool
        if global_pool:
            self.global_proj = nn.Linear(channels * 2, channels)
        self.film = nn.Linear(global_channels, channels * 2)

    def forward(self, x: torch.Tensor, global_features: torch.Tensor) -> torch.Tensor:
        y = F.relu(self.bn1(self.conv1(x)))
        y = self.bn2(self.conv2(y))
        if self.global_pool:
            pooled = torch.cat((x.mean((2, 3)), x.amax((2, 3))), dim=1)
            y = y + self.global_proj(pooled)[:, :, None, None]
        scale, bias = self.film(global_features).chunk(2, dim=1)
        y = y * (1.0 + scale[:, :, None, None]) + bias[:, :, None, None]
        return F.relu(x + y)


class JieqiNet(nn.Module):
    def __init__(self, channels: int = 128, blocks: int = 6, policy_dim: int = 32):
        super().__init__()
        self.policy_dim = policy_dim
        self.stem = nn.Conv2d(18, channels, 3, padding=1, bias=False)
        self.global_encoder = nn.Sequential(
            nn.Linear(GLOBAL_DIM, 128), nn.ReLU(),
            nn.Linear(128, 128), nn.ReLU(),
        )
        self.blocks = nn.ModuleList([
            ResidualBlock(channels, 128, global_pool=(i + 1) % 3 == 0)
            for i in range(blocks)
        ])
        self.value_head = nn.Sequential(
            nn.Linear(channels * 2 + 128, 128), nn.ReLU(), nn.Linear(128, 1)
        )
        self.policy_query = nn.Conv2d(channels, policy_dim, 1)
        self.policy_key = nn.Conv2d(channels, policy_dim, 1)
        self.policy_from_bias = nn.Parameter(torch.zeros(90))
        self.policy_to_bias = nn.Parameter(torch.zeros(90))

    def forward(self, board: torch.Tensor, global_input: torch.Tensor):
        global_features = self.global_encoder(global_input)
        x = F.relu(self.stem(board))
        for block in self.blocks:
            x = block(x, global_features)
        pooled = torch.cat((x.mean((2, 3)), x.amax((2, 3))), dim=1)
        value_probability = torch.sigmoid(self.value_head(
            torch.cat((pooled, global_features), dim=1)
        ).squeeze(1))
        query = self.policy_query(x).flatten(2).transpose(1, 2)
        key = self.policy_key(x).flatten(2).transpose(1, 2)
        logits = torch.bmm(query, key.transpose(1, 2)) / math.sqrt(self.policy_dim)
        logits = logits + self.policy_from_bias[None, :, None]
        logits = logits + self.policy_to_bias[None, None, :]
        return value_probability, logits.flatten(1)


def open_dataset(path: Path):
    if DTYPE.itemsize != RECORD_BYTES:
        raise AssertionError("JQ2D v3 record dtype does not match the schema")
    with path.open("rb") as f:
        raw = f.read(HEADER.size)
    if len(raw) != HEADER.size:
        raise ValueError("truncated JQ2D header")
    values = HEADER.unpack(raw)
    (magic, version, channels, height, width, global_dim, record_bytes,
     games, nodes, threads, max_ply, seed, count) = values
    if (magic != b"JQ2D" or version != 3 or channels != 18 or height != 10
            or width != 9 or global_dim != GLOBAL_DIM or record_bytes != RECORD_BYTES
            or games <= 1 or count <= 1):
        raise ValueError(f"unsupported or incomplete JQ2D v3 dataset: {values}")
    expected_bytes = HEADER.size + count * RECORD_BYTES
    if path.stat().st_size != expected_bytes:
        raise ValueError(f"JQ2D size mismatch: expected {expected_bytes}, got {path.stat().st_size}")
    rows = np.memmap(path, mode="r", dtype=DTYPE, offset=HEADER.size, shape=(count,))
    gids = np.asarray(rows["gid"], dtype=np.uint32)
    train_ids = np.flatnonzero(gids % 10 != 0)
    val_ids = np.flatnonzero(gids % 10 == 0)
    if not len(train_ids) or not len(val_ids):
        raise ValueError("game-group split produced an empty training or validation set")
    metadata = {
        "games": games, "records": count, "nodes": nodes,
        "threads": threads, "seed": seed, "train_records": int(len(train_ids)),
        "validation_records": int(len(val_ids)),
        "split": "gid % 10 == 0 held out; whole games stay together",
    }
    return rows, train_ids, val_ids, metadata


def fit_score_scale(rows, train_ids: np.ndarray, seed: int) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    sample_ids = train_ids
    if len(sample_ids) > 250_000:
        sample_ids = np.sort(rng.choice(sample_ids, size=250_000, replace=False))
    scores = rows["score"][sample_ids].astype(np.float64)
    outcome_code = rows["outcome"][sample_ids].astype(np.float64)
    result_probability = np.where(outcome_code == 1, 0.5, outcome_code / 2.0)
    best_k, best_mse = 430.0, float("inf")
    for k in np.geomspace(80.0, 6000.0, 120):
        z = np.clip(scores / k, -40.0, 40.0)
        score_probability = 1.0 / (1.0 + np.exp(-z))
        mse = float(np.mean((score_probability - result_probability) ** 2))
        if mse < best_mse:
            best_k, best_mse = float(k), mse
    return best_k, best_mse


def result_targets(outcome: torch.Tensor) -> torch.Tensor:
    return torch.where(outcome == 1, 0.5, outcome.float() / 2.0)


def load_batch(rows, indices: np.ndarray, device: torch.device):
    block = rows[indices]
    features = np.array(block["features"], dtype=np.float32, copy=True)
    board = torch.from_numpy(features[:, :BOARD_FLOATS].reshape(-1, 18, 10, 9)).to(device)
    global_features = torch.from_numpy(features[:, BOARD_FLOATS:]).to(device)
    scores = torch.from_numpy(block["score"].astype(np.float32, copy=True)).to(device)
    outcomes = torch.from_numpy(block["outcome"].astype(np.int64, copy=True)).to(device)
    actions = torch.from_numpy(
        block["source"].astype(np.int64, copy=True) * 90
        + block["target"].astype(np.int64, copy=True)
    ).to(device)
    return board, global_features, scores, outcomes, actions


def mirror_batch(board, actions, enabled: bool) -> torch.Tensor:
    if not enabled:
        return actions
    mirrored = torch.rand(board.shape[0], device=board.device) < 0.5
    if mirrored.any():
        board[mirrored] = board[mirrored].flip(-1)
        # Rebuild the coordinate plane in the reflected canonical view.
        col = torch.linspace(-1.0, 1.0, 9, device=board.device)
        board[mirrored, 17, :, :] = col[None, None, :].expand(
            int(mirrored.sum()), 10, 9
        )
        source = actions // 90
        target = actions % 90
        source = (source // 9) * 9 + (8 - source % 9)
        target = (target // 9) * 9 + (8 - target % 9)
        actions = torch.where(mirrored, source * 90 + target, actions)
    return actions


def target_probabilities(scores: torch.Tensor, outcome: torch.Tensor,
                         k: float, target_mix: float) -> torch.Tensor:
    result = result_targets(outcome)
    if target_mix == 0.0:
        return result
    score_probability = torch.sigmoid(scores / k)
    return target_mix * score_probability + (1.0 - target_mix) * result


def calibration_error(predictions: np.ndarray, outcomes: np.ndarray) -> float:
    bins = np.linspace(0.0, 1.0, 11)
    error = 0.0
    for index in range(10):
        mask = ((predictions >= bins[index]) &
                (predictions < bins[index + 1] if index < 9 else predictions <= bins[index + 1]))
        if mask.any():
            error += float(mask.mean()) * abs(
                float(predictions[mask].mean()) - float(outcomes[mask].mean())
            )
    return error


@torch.no_grad()
def evaluate(model, rows, indices, device, batch_size, k, target_mix):
    model.eval()
    predictions = []
    results = []
    mixed_targets = []
    actions = []
    policy_loss_sum = 0.0
    policy_correct = 0
    count = 0
    for start in range(0, len(indices), batch_size):
        selected = indices[start:start + batch_size]
        board, global_features, scores, outcome, action = load_batch(rows, selected, device)
        with torch.autocast(device_type=device.type, dtype=torch.float16,
                            enabled=device.type == "cuda"):
            probability, policy_logits = model(board, global_features)
        probability = probability.float()
        target = target_probabilities(scores, outcome, k, target_mix)
        n = len(selected)
        predictions.append(probability.cpu().numpy())
        results.append(result_targets(outcome).cpu().numpy())
        mixed_targets.append(target.cpu().numpy())
        actions.append(action.cpu().numpy())
        policy_loss_sum += float(F.cross_entropy(policy_logits.float(), action, reduction="sum"))
        policy_correct += int((policy_logits.argmax(dim=1) == action).sum().item())
        count += n
    pred = np.concatenate(predictions)
    result = np.concatenate(results)
    mixed = np.concatenate(mixed_targets)
    action = np.concatenate(actions)
    return {
        "value_brier_result": float(np.mean((pred - result) ** 2)),
        "value_brier_mixed": float(np.mean((pred - mixed) ** 2)),
        "value_ece_result": calibration_error(pred, result),
        "value_mean": float(pred.mean()),
        "result_mean": float(result.mean()),
        "policy_cross_entropy_8100_actions": policy_loss_sum / count,
        "policy_top1_accuracy": policy_correct / count,
        "validation_records": count,
    }


def train_variant(rows, train_ids, val_ids, *, name, target_mix, policy_weight,
                  k, args, device, out_dir):
    variant_dir = out_dir / name
    variant_dir.mkdir()
    torch.manual_seed(args.seed)
    model = JieqiNet().to(device)
    if args.init_checkpoint:
        checkpoint = torch.load(args.init_checkpoint, map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint["state_dict"])
    if args.freeze_value_trunk:
        if not args.init_checkpoint:
            raise ValueError("freeze-value-trunk requires --init-checkpoint")
        trainable_prefixes = (
            "policy_query.", "policy_key.", "policy_from_bias", "policy_to_bias",
        )
        for name_param, parameter in model.named_parameters():
            parameter.requires_grad = name_param.startswith(trainable_prefixes)
    if device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
    trainable_parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_parameters, lr=args.learning_rate,
                                  weight_decay=args.weight_decay)
    batches_per_epoch = math.ceil(len(train_ids) / args.batch_size)
    planned_steps = args.epochs * batches_per_epoch
    if args.max_train_batches:
        planned_steps = args.epochs * min(batches_per_epoch, args.max_train_batches)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.learning_rate, total_steps=planned_steps,
        pct_start=0.05, anneal_strategy="cos",
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    rng = np.random.default_rng(args.seed + 17)
    best_brier = float("inf")
    best_state = None
    history = []
    global_step = 0

    for epoch in range(args.epochs):
        model.train()
        if args.freeze_value_trunk:
            model.eval()  # Freeze BatchNorm running statistics with the value trunk.
        order = rng.permutation(train_ids)
        total_value_loss = 0.0
        total_policy_loss = 0.0
        seen = 0
        epoch_steps = 0
        started = time.perf_counter()
        for start in range(0, len(order), args.batch_size):
            if args.max_train_batches and epoch_steps >= args.max_train_batches:
                break
            selected = order[start:start + args.batch_size]
            if len(selected) < 2:
                continue
            board, global_features, scores, outcome, action = load_batch(rows, selected, device)
            action = mirror_batch(board, action, args.mirror)
            if device.type == "cuda":
                board = board.contiguous(memory_format=torch.channels_last)
            target = target_probabilities(scores, outcome, k, target_mix)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16,
                                enabled=device.type == "cuda"):
                probability, policy_logits = model(board, global_features)
                value_loss = F.mse_loss(probability.float(), target.float())
                if policy_weight:
                    policy_loss = F.cross_entropy(policy_logits.float(), action)
                    loss = value_loss + policy_weight * policy_loss
                else:
                    policy_loss = torch.zeros((), device=device)
                    loss = value_loss
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            n = len(selected)
            total_value_loss += float(value_loss.detach()) * n
            total_policy_loss += float(policy_loss.detach()) * n
            seen += n
            epoch_steps += 1
            global_step += 1
            if args.log_every_batches and epoch_steps % args.log_every_batches == 0:
                print(json.dumps({
                    "variant": name, "epoch": epoch + 1,
                    "step": epoch_steps, "steps_per_epoch": planned_steps // args.epochs,
                    "train_value_mse": total_value_loss / seen,
                    "train_policy_cross_entropy": total_policy_loss / seen,
                    "elapsed_seconds": time.perf_counter() - started,
                }), flush=True)
        metrics = ({
            "variant": name, "epoch": epoch + 1,
            "target_mix": target_mix, "policy_weight": policy_weight,
            "train_value_mse": total_value_loss / max(1, seen),
            "train_policy_cross_entropy": total_policy_loss / max(1, seen),
            "train_records_seen": seen, "steps": epoch_steps,
            "seconds": time.perf_counter() - started,
            "learning_rate_end": scheduler.get_last_lr()[0],
            "all_records_used_for_gradient": True,
        } if args.train_all_records else
            evaluate(model, rows, val_ids, device, args.eval_batch_size, k, target_mix))
        if not args.train_all_records:
            metrics.update({
                "variant": name, "epoch": epoch + 1,
                "target_mix": target_mix, "policy_weight": policy_weight,
                "train_value_mse": total_value_loss / max(1, seen),
                "train_policy_cross_entropy": total_policy_loss / max(1, seen),
                "train_records_seen": seen, "steps": epoch_steps,
                "seconds": time.perf_counter() - started,
                "learning_rate_end": scheduler.get_last_lr()[0],
            })
        history.append(metrics)
        print(json.dumps(metrics, ensure_ascii=True), flush=True)
        selection_metric = None if args.train_all_records else (
            metrics["policy_cross_entropy_8100_actions"]
            if args.freeze_value_trunk else metrics["value_brier_result"]
        )
        if args.train_all_records or selection_metric < best_brier:
            if selection_metric is not None:
                best_brier = selection_metric
            best_state = {key: tensor.detach().cpu().clone()
                          for key, tensor in model.state_dict().items()}
            checkpoint_data = {
                "state_dict": best_state,
                "channels": 128,
                "blocks": 6,
                "policy_dim": 32,
                "target_mix": target_mix,
                "policy_weight": policy_weight,
                "score_scale_k": k,
                "freeze_value_trunk": args.freeze_value_trunk,
                "epoch": epoch + 1,
                "metrics": metrics,
                "seed": args.seed,
                "selection": "final_epoch_all_records" if args.train_all_records
                             else "validation_metric",
            }
            if args.train_all_records:
                torch.save(checkpoint_data, variant_dir / f"epoch_{epoch + 1:02d}.pt")
            torch.save(checkpoint_data, variant_dir / "best.pt")

    if best_state is None:
        raise RuntimeError(f"no checkpoint was produced for {name}")
    (variant_dir / "history.json").write_text(
        json.dumps(history, indent=2), encoding="utf-8"
    )
    return model, history, variant_dir


def export_policy_onnx(model, output: Path, device: torch.device) -> None:
    model = model.to(device).eval()
    board = torch.zeros(1, 18, 10, 9, device=device)
    global_features = torch.zeros(1, GLOBAL_DIM, device=device)
    torch.onnx.export(
        model, (board, global_features), str(output),
        input_names=["board", "global_features"],
        output_names=["value_probability", "policy_logits"],
        dynamic_axes={
            "board": {0: "batch"}, "global_features": {0: "batch"},
            "value_probability": {0: "batch"}, "policy_logits": {0: "batch"},
        },
        opset_version=17, dynamo=False,
    )
    import onnx
    import onnxruntime as ort

    onnx.checker.check_model(onnx.load(str(output), load_external_data=False))
    providers = (["CUDAExecutionProvider", "CPUExecutionProvider"]
                 if device.type == "cuda" else ["CPUExecutionProvider"])
    session = ort.InferenceSession(str(output), providers=providers)
    if device.type == "cuda" and "CUDAExecutionProvider" not in session.get_providers():
        raise RuntimeError(f"candidate ONNX did not activate CUDA: {session.get_providers()}")
    sample = np.zeros((2, 18, 10, 9), dtype=np.float32)
    global_sample = np.zeros((2, GLOBAL_DIM), dtype=np.float32)
    outputs = session.run(None, {"board": sample, "global_features": global_sample})
    if outputs[0].shape != (2,) or outputs[1].shape != (2, 8100):
        raise RuntimeError(f"unexpected ONNX outputs: {[x.shape for x in outputs]}")
    if not all(np.isfinite(x).all() for x in outputs):
        raise RuntimeError("candidate ONNX returned non-finite values")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--eval-batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--policy-weight", type=float, default=0.01)
    parser.add_argument("--init-checkpoint", type=Path)
    parser.add_argument("--freeze-value-trunk", action="store_true")
    parser.add_argument("--cpu-threads", type=int, default=8)
    parser.add_argument("--log-every-batches", type=int, default=250)
    parser.add_argument("--seed", type=int, default=20261114)
    parser.add_argument("--max-train-batches", type=int, default=0)
    parser.add_argument("--train-all-records", action="store_true",
                        help="use every dataset row for gradients; disable validation holdout")
    parser.add_argument("--no-mirror", dest="mirror", action="store_false")
    parser.set_defaults(mirror=True)
    parser.add_argument("--variants", choices=("all", "lambda07_policy"), default="all")
    args = parser.parse_args()
    if args.epochs <= 0 or args.batch_size < 2 or args.cpu_threads <= 0:
        raise SystemExit("epochs, batch-size and cpu-threads must be positive")
    if not 0.0 <= args.policy_weight <= 1.0:
        raise SystemExit("policy-weight must be between 0 and 1")
    if args.freeze_value_trunk and not args.init_checkpoint:
        raise SystemExit("--freeze-value-trunk requires --init-checkpoint")
    rows, train_ids, val_ids, dataset_info = open_dataset(args.dataset)
    if args.train_all_records:
        train_ids = np.arange(dataset_info["records"], dtype=np.int64)
        val_ids = np.empty(0, dtype=np.int64)
        dataset_info.update({
            "train_records": int(len(train_ids)),
            "validation_records": 0,
            "split": "all records used for training; no validation holdout",
        })
    if args.output_dir.exists():
        raise SystemExit(f"refusing to overwrite {args.output_dir}")
    args.output_dir.mkdir(parents=True)
    torch.set_num_threads(args.cpu_threads)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(0)
        torch.backends.cuda.matmul.allow_tf32 = True
    k, calibration_mse = fit_score_scale(rows, train_ids, args.seed)
    print(json.dumps({
        "dataset": dataset_info, "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "torch": torch.__version__, "cuda_available": torch.cuda.is_available(),
        "score_scale_k": k, "score_calibration_mse": calibration_mse,
        "mirror_augmentation": args.mirror,
        "policy_training": "full 90x90 action CE; graph integration applies exact legal mask",
    }, ensure_ascii=True), flush=True)

    variants = [
        ("lambda0_value", 0.0, 0.0),
        ("lambda07_value", 0.7, 0.0),
        ("lambda07_policy", 0.7, args.policy_weight),
    ]
    if args.variants == "lambda07_policy":
        variants = [variants[-1]]
    summary = {
        "dataset": dataset_info, "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "torch": torch.__version__, "score_scale_k": k,
        "score_calibration_mse": calibration_mse,
        "epochs": args.epochs, "batch_size": args.batch_size,
        "mirror_augmentation": args.mirror,
        "freeze_value_trunk": args.freeze_value_trunk,
        "train_all_records": args.train_all_records,
        "init_checkpoint": str(args.init_checkpoint) if args.init_checkpoint else None,
        "variants": {},
    }
    export_model = None
    for name, target_mix, policy_weight in variants:
        model, history, variant_dir = train_variant(
            rows, train_ids, val_ids, name=name, target_mix=target_mix,
            policy_weight=policy_weight, k=k, args=args, device=device,
            out_dir=args.output_dir,
        )
        summary["variants"][name] = history
        if name == "lambda07_policy":
            checkpoint = torch.load(variant_dir / "best.pt", map_location=device,
                                    weights_only=False)
            export_model = JieqiNet().to(device)
            export_model.load_state_dict(checkpoint["state_dict"])
    if export_model is not None:
        export_path = args.output_dir / "cnn128x6_lambda07_policy.onnx"
        export_policy_onnx(export_model, export_path, device)
        summary["policy_onnx"] = {
            "path": export_path.name, "bytes": export_path.stat().st_size,
        }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps({"training_complete": True,
                      "summary": str(args.output_dir / "summary.json")}, ensure_ascii=True),
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
