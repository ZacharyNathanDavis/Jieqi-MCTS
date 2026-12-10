#!/usr/bin/env python3
"""Fine-tune candidate CNNs on Graph/Chance root visits and game outcomes."""
import argparse
import gzip
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from train_cnn_v2_candidate import JieqiNet, export_policy_onnx
from selfplay_runtime import verify_search_budget

BOARD_FLOATS = 18 * 10 * 9
GLOBAL_DIM = 20
INPUT_FLOATS = BOARD_FLOATS + GLOBAL_DIM
FEATURE_BYTES = 260
COORDS = np.zeros((2, 10, 9), dtype=np.float32)
COORDS[0] = np.linspace(-1.0, 1.0, 10, dtype=np.float32)[:, None]
COORDS[1] = np.linspace(-1.0, 1.0, 9, dtype=np.float32)[None, :]


def atomic_json(path: Path, value: object) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    os.replace(temp, path)


def decode_features(value: str) -> np.ndarray:
    raw = bytes.fromhex(value)
    if len(raw) != FEATURE_BYTES:
        raise ValueError("unexpected feature row size")
    pieces = np.unpackbits(np.frombuffer(raw[:180], dtype=np.uint8), bitorder="little")
    board = np.empty((18, 10, 9), dtype=np.float32)
    board[:16] = pieces.reshape(16, 10, 9)
    board[16:] = COORDS
    globals_ = np.frombuffer(raw[180:], dtype="<f4")
    if globals_.shape != (GLOBAL_DIM,) or not np.isfinite(globals_).all():
        raise ValueError("invalid global features")
    if np.any(globals_ < -1e-6) or np.any(globals_ > 1.00001):
        raise ValueError("global feature outside [0,1]")
    return np.concatenate((board.reshape(-1), globals_.astype(np.float32, copy=False)))


def read_dataset(path: Path) -> dict:
    plan_path = path / "plan.json"
    summary_path = path / "summary.json"
    if not plan_path.is_file() or not summary_path.is_file():
        raise ValueError("self-play plan or summary is missing")
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    timed_stop = summary.get("state") == "STOPPED_AT_DEADLINE"
    user_stopped_snapshot = (
        plan.get("schema") == "jieqi_graph_selfplay_snapshot_v1"
        and summary.get("state") == "COMPLETE"
        and summary.get("stop_reason") == "USER_REQUEST"
    )
    if plan.get("schema") not in (
            "jieqi_graph_selfplay_v1", "jieqi_graph_selfplay_snapshot_v1"):
        raise ValueError("unsupported self-play dataset schema")
    if plan.get("schema") == "jieqi_graph_selfplay_snapshot_v1" and not user_stopped_snapshot:
        raise ValueError("snapshot is not finalized as a user-stopped dataset")
    if (summary.get("state") not in ("COMPLETE", "STOPPED_AT_DEADLINE")
            or summary.get("failures")):
        raise ValueError("training requires a successfully finalized Graph/Chance dataset")
    target_games = int(plan["games"])
    expected_games = int(summary["games"])
    if not 0 < expected_games <= target_games or (
            not timed_stop and not user_stopped_snapshot and expected_games != target_games):
        raise ValueError("finalized game count disagrees with collection target")
    if timed_stop and (not plan.get("stop_at") or summary.get("stop_at") != plan["stop_at"]):
        raise ValueError("deadline receipt disagrees with collection plan")
    for key in ("model_sha256", "engine_sha256", "rulespec_sha256"):
        if plan.get(key) != summary.get(key):
            raise ValueError(f"finalized collection identity changed: {key}")
    explicit_game_ids = plan.get("game_ids")
    if explicit_game_ids is not None:
        explicit_game_ids = [int(gid) for gid in explicit_game_ids]
        if len(explicit_game_ids) != expected_games or len(set(explicit_game_ids)) != expected_games:
            raise ValueError("snapshot game ID manifest disagrees with finalized game count")
        expected_ids = set(explicit_game_ids)
    elif user_stopped_snapshot:
        raise ValueError("user-stopped snapshot is missing its game ID manifest")
    else:
        expected_ids = set(range(target_games))
    records = []
    observed_games = set()
    for shard in sorted(path.glob("game_*.jsonl.gz")):
        with gzip.open(shard, "rt", encoding="utf-8") as stream:
            header = json.loads(stream.readline())
            gid = int(header["gid"])
            if header.get("result") not in (1, 2, 3):
                raise ValueError(f"nonterminal game shard: {shard}")
            if gid in observed_games or gid not in expected_ids:
                raise ValueError(f"duplicate or out-of-range game id: {gid}")
            observed_games.add(gid)
            expected_plies = int(header["plies"])
            previous_side = None
            count = 0
            for line in stream:
                row = json.loads(line)
                if int(row["gid"]) != gid or int(row["ply"]) != count:
                    raise ValueError(f"game {gid} has a gap or wrong game id")
                side = int(row["side"])
                outcome = int(row["outcome"])
                if side not in (0, 1) or outcome not in (0, 1, 2):
                    raise ValueError(f"invalid side or outcome in game {gid}")
                expected_outcome = (1 if header["result"] == 3 else
                                    2 if (header["result"] == 1 and side == 0) or
                                    (header["result"] == 2 and side == 1) else 0)
                if outcome != expected_outcome:
                    raise ValueError(f"terminal result perspective mismatch in game {gid}")
                if previous_side is not None and side == previous_side:
                    raise ValueError(f"side did not alternate in game {gid}")
                previous_side = side
                legal = np.asarray(row["legal_actions"], dtype=np.int64)
                visits = np.asarray(row["visit_counts"], dtype=np.int64)
                if (legal.ndim != 1 or visits.shape != legal.shape or len(legal) == 0
                        or np.any(legal < 0) or np.any(legal >= 8100)
                        or len(np.unique(legal)) != len(legal)
                        or np.any(visits < 0) or int(visits.sum()) <= 0):
                    raise ValueError(f"invalid masked policy target in game {gid}, ply {count}")
                chosen = int(row["chosen_action"])
                root_value = float(row["root_value"])
                if chosen not in legal or not math.isfinite(root_value) or not -1.00001 <= root_value <= 1.00001:
                    raise ValueError(f"invalid chosen action/root value in game {gid}, ply {count}")
                if int(row["root_visit_total"]) != int(visits.sum()):
                    raise ValueError(f"root visit total mismatch in game {gid}, ply {count}")
                if int(plan.get("movetime_ms", 0)) > 0:
                    if int(row.get("movetime_ms", 0)) != int(plan["movetime_ms"]):
                        raise ValueError(f"move time budget mismatch in game {gid}, ply {count}")
                    verify_search_budget(plan, int(row["simulations"]), int(visits.sum()))
                elif int(plan.get("opening_budget_plies", 0)) > 0:
                    verify_search_budget(plan, int(row["simulations"]), int(visits.sum()), row["ply"])
                records.append({
                    "gid": gid, "side": side, "outcome": outcome,
                    "features": decode_features(row["features_hex"]),
                    "legal": legal.astype(np.int32), "visits": visits.astype(np.float32),
                    "root_value": root_value,
                })
                count += 1
            if count != expected_plies:
                raise ValueError(f"game {gid} record count mismatch: {count} != {expected_plies}")
    if observed_games != expected_ids:
        raise ValueError(f"game shard set incomplete: {len(observed_games)}/{expected_games}")
    if expected_games < 10 or len(records) < 100:
        raise ValueError("at least 10 games and 100 positions are required")
    return {"plan": plan, "summary": summary, "records": records}


def split_ids(records: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    gids = np.fromiter((row["gid"] for row in records), dtype=np.int64)
    unique_gids = np.unique(gids)
    validation_gids = set(unique_gids[::10].tolist())
    val_ids = np.flatnonzero(np.isin(gids, list(validation_gids)))
    train_ids = np.flatnonzero(~np.isin(gids, list(validation_gids)))
    if not len(train_ids) or not len(val_ids):
        raise ValueError("game-level validation split is empty")
    return train_ids, val_ids


def result_targets(outcomes: torch.Tensor) -> torch.Tensor:
    return torch.where(outcomes == 1, 0.5, outcomes.float() / 2.0)


def policy_top_visit_accuracy(policy_logits: torch.Tensor,
                              visit_counts: torch.Tensor) -> torch.Tensor:
    """Top legal-action accuracy against the MCTS visit distribution."""
    return (policy_logits.argmax(dim=1) == visit_counts.argmax(dim=1)).float().mean()


def masked_visit_policy_loss(policy_logits: torch.Tensor, action_ids: torch.Tensor,
                             counts: torch.Tensor, mask: torch.Tensor,
                             sample_weights: torch.Tensor | None = None) -> torch.Tensor:
    selected = policy_logits.gather(1, action_ids)
    selected = selected.masked_fill(~mask, torch.finfo(torch.float32).min)
    log_probs = F.log_softmax(selected.float(), dim=1)
    normalized = counts / counts.sum(dim=1, keepdim=True).clamp_min(1.0)
    per_row = -(normalized * log_probs).sum(dim=1)
    if sample_weights is None:
        return per_row.mean()
    return (per_row * sample_weights).sum() / sample_weights.sum().clamp_min(1.0)


def masked_policy_kl(candidate_logits: torch.Tensor, anchor_logits: torch.Tensor,
                     action_ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """KL(anchor || candidate) over the complete legal action set only."""
    candidate = candidate_logits.gather(1, action_ids)
    anchor = anchor_logits.gather(1, action_ids)
    candidate = candidate.masked_fill(~mask, torch.finfo(torch.float32).min)
    anchor = anchor.masked_fill(~mask, torch.finfo(torch.float32).min)
    anchor_prob = F.softmax(anchor.float(), dim=1)
    candidate_log_prob = F.log_softmax(candidate.float(), dim=1)
    return F.kl_div(candidate_log_prob, anchor_prob, reduction="none").sum(dim=1)


def reflect_actions(actions: np.ndarray) -> np.ndarray:
    source = actions // 90
    target = actions % 90
    source = (source // 9) * 9 + (8 - source % 9)
    target = (target // 9) * 9 + (8 - target % 9)
    return source * 90 + target


def make_batch(records: list[dict], indices: np.ndarray, device: torch.device,
               mirror: bool, rng: np.random.Generator,
               use_sample_weights: bool = False):
    size = len(indices)
    features = np.stack([records[int(i)]["features"] for i in indices])
    board_array = features[:, :BOARD_FLOATS].reshape(-1, 18, 10, 9).copy()
    global_array = features[:, BOARD_FLOATS:].copy()
    legal_rows = []
    visit_rows = []
    for row_index, source_id in enumerate(indices):
        row = records[int(source_id)]
        legal = row["legal"].copy()
        visits = row["visits"].copy()
        if mirror and rng.random() < 0.5:
            board_array[row_index] = board_array[row_index, :, :, ::-1]
            board_array[row_index, 17] = COORDS[1]
            legal = reflect_actions(legal)
        legal_rows.append(legal)
        visit_rows.append(visits)
    max_legal = max(len(row) for row in legal_rows)
    action_ids = np.zeros((size, max_legal), dtype=np.int64)
    target_counts = np.zeros((size, max_legal), dtype=np.float32)
    legal_mask = np.zeros((size, max_legal), dtype=np.bool_)
    for i, (legal, visits) in enumerate(zip(legal_rows, visit_rows)):
        action_ids[i, :len(legal)] = legal
        target_counts[i, :len(legal)] = visits
        legal_mask[i, :len(legal)] = True
    outcomes = np.fromiter((records[int(i)]["outcome"] for i in indices), dtype=np.int64)
    root_values = np.fromiter((records[int(i)]["root_value"] for i in indices), dtype=np.float32)
    sample_weights = np.fromiter(
        (records[int(i)].get("sample_weight", 1.0) if use_sample_weights else 1.0
         for i in indices), dtype=np.float32
    )
    board = torch.from_numpy(board_array).to(device)
    globals_ = torch.from_numpy(global_array).to(device)
    action_ids_t = torch.from_numpy(action_ids).to(device)
    target_counts_t = torch.from_numpy(target_counts).to(device)
    legal_mask_t = torch.from_numpy(legal_mask).to(device)
    outcome_t = torch.from_numpy(outcomes).to(device)
    root_values_t = torch.from_numpy(root_values).to(device)
    sample_weights_t = torch.from_numpy(sample_weights).to(device)
    return (board, globals_, action_ids_t, target_counts_t, legal_mask_t,
            outcome_t, root_values_t, sample_weights_t)


@torch.no_grad()
def compute_policy_surprise_weights(model, records: list[dict], indices: np.ndarray,
                                    device: torch.device, batch_size: int,
                                    cap: float) -> dict:
    """Approximate KataGo's surprise weighting from the frozen champion prior.

    The target is the root visit distribution and the prior is the champion's
    masked legal policy. Half of the frequency is uniform and half is
    proportional to KL(target || prior), then weights are capped and renormalized.
    Validation rows are deliberately excluded by the caller.
    """
    if cap < 1.0 or not math.isfinite(cap):
        raise ValueError("surprise weight cap must be finite and at least 1")
    model.eval()
    surprises = np.zeros(len(records), dtype=np.float32)
    for start in range(0, len(indices), batch_size):
        selected = indices[start:start + batch_size]
        batch = make_batch(records, selected, device, False,
                           np.random.default_rng(0), False)
        board, globals_, action_ids, counts, mask = batch[:5]
        _, anchor_logits = model(board, globals_)
        anchor = anchor_logits.gather(1, action_ids)
        anchor = anchor.masked_fill(~mask, torch.finfo(torch.float32).min)
        prior_log = F.log_softmax(anchor.float(), dim=1)
        target = counts / counts.sum(dim=1, keepdim=True).clamp_min(1.0)
        kl = (target * (target.clamp_min(1e-12).log() - prior_log)).sum(dim=1)
        surprises[selected] = kl.clamp_min(0.0).cpu().numpy()
    train_surprise = surprises[indices]
    mean_surprise = float(train_surprise.mean())
    if mean_surprise <= 1e-8:
        weights = np.ones_like(surprises)
    else:
        base = 0.5 + 0.5 * surprises / mean_surprise
        # Find the scale whose capped weights have mean exactly one. This
        # keeps the KataGo-style frequency normalization without allowing the
        # post-normalization step to exceed the configured cap.
        low, high = 0.0, max(1.0, cap * 2.0)
        for _ in range(48):
            scale = (low + high) * 0.5
            mean = float(np.minimum(base[indices] * scale, cap).mean())
            if mean < 1.0:
                low = scale
            else:
                high = scale
        weights = np.minimum(base * ((low + high) * 0.5), cap)
    for index, weight in enumerate(weights):
        records[index]["sample_weight"] = float(weight)
    train_weights = weights[indices]
    return {
        "enabled": True,
        "cap": cap,
        "mean_kl": mean_surprise,
        "max_kl": float(train_surprise.max(initial=0.0)),
        "mean_weight": float(train_weights.mean()),
        "max_weight": float(train_weights.max(initial=1.0)),
        "p95_weight": float(np.percentile(train_weights, 95)),
    }


def predict_loss(model, batch, target_mix: float, policy_weight: float):
    board, globals_, action_ids, counts, mask, outcome, root_values, sample_weights = batch
    probability, policy_logits = model(board, globals_)
    result = result_targets(outcome)
    teacher = (root_values + 1.0) * 0.5
    target = (1.0 - target_mix) * result + target_mix * teacher
    value_rows = (probability.float() - target).square()
    value_loss = (value_rows * sample_weights).sum() / sample_weights.sum().clamp_min(1.0)
    policy_loss = masked_visit_policy_loss(
        policy_logits, action_ids, counts, mask, sample_weights
    )
    selected_logits = policy_logits.float().gather(1, action_ids)
    selected_logits = selected_logits.masked_fill(~mask, torch.finfo(torch.float32).min)
    normalized = counts / counts.sum(dim=1, keepdim=True).clamp_min(1.0)
    return (value_loss + policy_weight * policy_loss, value_loss, policy_loss,
            result, normalized, selected_logits, probability.float())


def predict_guarded_loss(model, anchor_model, batch, target_mix: float,
                         policy_weight: float, anchor_value_weight: float,
                         anchor_policy_weight: float):
    """Train on search targets while regularizing against the incumbent."""
    board, globals_, action_ids, counts, mask, outcome, root_values, sample_weights = batch
    probability, policy_logits = model(board, globals_)
    result = result_targets(outcome)
    teacher = (root_values + 1.0) * 0.5
    target = (1.0 - target_mix) * result + target_mix * teacher
    value_rows = (probability.float() - target).square()
    value_loss = (value_rows * sample_weights).sum() / sample_weights.sum().clamp_min(1.0)
    policy_loss = masked_visit_policy_loss(
        policy_logits, action_ids, counts, mask, sample_weights
    )
    base_loss = value_loss + policy_weight * policy_loss
    selected_logits = policy_logits.float().gather(1, action_ids)
    selected_logits = selected_logits.masked_fill(~mask, torch.finfo(torch.float32).min)
    normalized = counts / counts.sum(dim=1, keepdim=True).clamp_min(1.0)
    with torch.no_grad():
        anchor_probability, anchor_logits = anchor_model(board, globals_)
    anchor_value_rows = (probability.float() - anchor_probability.float()).square()
    anchor_value_loss = (anchor_value_rows * sample_weights).sum() / sample_weights.sum().clamp_min(1.0)
    anchor_policy_rows = masked_policy_kl(candidate_logits=policy_logits,
                                          anchor_logits=anchor_logits,
                                          action_ids=action_ids, mask=mask)
    anchor_policy_loss = (anchor_policy_rows * sample_weights).sum() / sample_weights.sum().clamp_min(1.0)
    total = base_loss + anchor_value_weight * anchor_value_loss + anchor_policy_weight * anchor_policy_loss
    return (total, value_loss, policy_loss, anchor_value_loss, anchor_policy_loss,
            result, normalized, selected_logits, probability)


@torch.no_grad()
def evaluate(model, records, indices, device, batch_size, target_mix, policy_weight):
    model.eval()
    pred_rows, result_rows, target_rows = [], [], []
    policy_loss_sum = 0.0
    policy_correct = 0
    count = 0
    rng = np.random.default_rng(0)
    for start in range(0, len(indices), batch_size):
        selected = indices[start:start + batch_size]
        batch = make_batch(records, selected, device, False, rng)
        _, _, policy_loss, result, target, selected_logits, probabilities = predict_loss(
            model, batch, target_mix, policy_weight
        )
        pred_rows.append(probabilities.cpu().numpy())
        result_rows.append(result.cpu().numpy())
        teacher = (batch[6] + 1.0) * 0.5
        target_rows.append(((1.0 - target_mix) * result + target_mix * teacher).cpu().numpy())
        policy_loss_sum += float(policy_loss) * len(selected)
        policy_correct += int((
            selected_logits.argmax(dim=1) == batch[3].argmax(dim=1)
        ).sum().item())
        count += len(selected)
    pred = np.concatenate(pred_rows)
    result = np.concatenate(result_rows)
    target = np.concatenate(target_rows)
    bins = np.linspace(0.0, 1.0, 11)
    ece = 0.0
    for index in range(10):
        in_bin = ((pred >= bins[index]) &
                  (pred < bins[index + 1] if index < 9 else pred <= bins[index + 1]))
        if in_bin.any():
            ece += float(in_bin.mean()) * abs(float(pred[in_bin].mean() - result[in_bin].mean()))
    return {
        "value_brier_result": float(np.mean((pred - result) ** 2)),
        "value_brier_training_target": float(np.mean((pred - target) ** 2)),
        "value_ece_result": ece,
        "policy_cross_entropy_masked_visits": policy_loss_sum / count,
        "policy_top_visit_accuracy": policy_correct / count,
        "validation_records": count,
    }


def save_checkpoint(path: Path, model, epoch: int, metrics: dict,
                    init_checkpoint: Path, target_mix: float) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    torch.save({
        "state_dict": model.state_dict(), "epoch": epoch, "metrics": metrics,
        "target_mix": target_mix, "init_checkpoint": str(init_checkpoint),
        "optimizer_state_saved": False, "channels": 128, "blocks": 6,
        "policy_dim": 32,
    }, temp)
    os.replace(temp, path)


def train_variant(records, train_ids, val_ids, args, device, output_dir,
                  target_mix, anchor_model, surprise_info):
    name = f"lambda{int(round(target_mix * 100)):02d}"
    variant_dir = output_dir / name
    variant_dir.mkdir()
    checkpoint = torch.load(args.init_checkpoint, map_location="cpu", weights_only=False)
    model = JieqiNet(
        channels=checkpoint.get("channels", 128),
        blocks=checkpoint.get("blocks", 6),
        policy_dim=checkpoint.get("policy_dim", 32),
    ).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate,
                                  weight_decay=args.weight_decay)
    rng = np.random.default_rng(args.seed + int(target_mix * 1000))
    history = []
    best_brier = float("inf")
    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        if args.freeze_bn_statistics:
            for module in model.modules():
                if isinstance(module, nn.modules.batchnorm._BatchNorm):
                    module.eval()
        order = rng.permutation(train_ids)
        seen = 0
        losses = []
        anchor_value_losses = []
        anchor_policy_losses = []
        for offset in range(0, len(order), args.batch_size):
            batch_ids = order[offset:offset + args.batch_size]
            batch = make_batch(records, batch_ids, device, args.mirror, rng, True)
            optimizer.zero_grad(set_to_none=True)
            (loss, value_loss, policy_loss, anchor_value_loss,
             anchor_policy_loss, _, _, _, _) = predict_guarded_loss(
                model, anchor_model, batch, target_mix, args.policy_weight,
                args.anchor_value_weight, args.anchor_policy_weight
            )
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss in {name} epoch {epoch}")
            loss.backward()
            optimizer.step()
            seen += len(batch_ids)
            losses.append(float(loss.detach()))
            anchor_value_losses.append(float(anchor_value_loss.detach()))
            anchor_policy_losses.append(float(anchor_policy_loss.detach()))
        metrics = evaluate(model, records, val_ids, device, args.eval_batch_size,
                           target_mix, args.policy_weight)
        row = {
            "variant": name, "epoch": epoch, "target_mix": target_mix,
            "train_records_seen": seen, "train_loss": float(np.mean(losses)),
            "train_anchor_value_loss": float(np.mean(anchor_value_losses)),
            "train_anchor_policy_kl": float(np.mean(anchor_policy_losses)),
            "seconds": time.perf_counter() - started,
            "learning_rate": args.learning_rate,
            "bn_running_statistics_frozen": args.freeze_bn_statistics,
            "anchor_value_weight": args.anchor_value_weight,
            "anchor_policy_weight": args.anchor_policy_weight,
            "surprise_weighting": surprise_info,
            **metrics,
        }
        history.append(row)
        save_checkpoint(variant_dir / f"epoch_{epoch:02d}.pt", model, epoch,
                        row, args.init_checkpoint, target_mix)
        if row["value_brier_result"] < best_brier:
            best_brier = row["value_brier_result"]
            save_checkpoint(variant_dir / "best.pt", model, epoch,
                            row, args.init_checkpoint, target_mix)
        atomic_json(variant_dir / "history.json", history)
        print(json.dumps(row), flush=True)

    best = torch.load(variant_dir / "best.pt", map_location="cpu", weights_only=False)
    exported = JieqiNet().to(torch.device("cpu"))
    exported.load_state_dict(best["state_dict"])
    onnx_path = variant_dir / "candidate.onnx"
    export_policy_onnx(exported, onnx_path, torch.device("cpu"))
    return {"history": history, "best_epoch": best["epoch"],
            "best_metrics": best["metrics"], "onnx": str(onnx_path),
            "onnx_bytes": onnx_path.stat().st_size}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--init-checkpoint", type=Path,
                        default=Path(r"D:\JieqiCloudTraining_20261116\paused_epoch03_20261117\best.pt"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--eval-batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=0.0001)
    parser.add_argument("--weight-decay", type=float, default=0.0001)
    parser.add_argument("--policy-weight", type=float, default=0.01)
    parser.add_argument("--anchor-value-weight", type=float, default=0.05,
                        help="incumbent value distillation weight")
    parser.add_argument("--anchor-policy-weight", type=float, default=0.02,
                        help="incumbent legal-policy KL weight")
    parser.add_argument("--surprise-cap", type=float, default=4.0,
                        help="maximum normalized policy-surprise sample weight")
    parser.add_argument("--no-surprise-weighting", action="store_true",
                        help="disable KL-based policy-surprise weighting")
    parser.add_argument("--seed", type=int, default=20261117)
    parser.add_argument("--mirror", action="store_true")
    parser.add_argument("--freeze-bn-statistics", action="store_true", default=True)
    parser.add_argument("--update-bn-statistics", action="store_false", dest="freeze_bn_statistics")
    args = parser.parse_args()
    if args.epochs < 1 or args.epochs > 4 or args.batch_size < 1:
        parser.error("epochs must be 1..4 and batch size must be positive")
    if not args.dataset.is_dir() or not args.init_checkpoint.is_file():
        parser.error("dataset directory or starting checkpoint is missing")
    args.out = args.out.resolve()
    if args.out.exists():
        parser.error(f"output directory already exists: {args.out}")
    args.out.mkdir(parents=True)
    dataset = read_dataset(args.dataset)
    records = dataset["records"]
    train_ids, val_ids = split_ids(records)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        parser.error("CUDA is required for this training run")
    if torch.cuda.get_device_properties(0).total_memory < 8 * 1024**3:
        parser.error("GPU must have at least 8 GiB memory")
    torch.set_num_threads(8)
    torch.manual_seed(args.seed)
    checkpoint = torch.load(args.init_checkpoint, map_location="cpu", weights_only=False)
    anchor_model = JieqiNet(
        channels=checkpoint.get("channels", 128),
        blocks=checkpoint.get("blocks", 6),
        policy_dim=checkpoint.get("policy_dim", 32),
    ).to(device)
    anchor_model.load_state_dict(checkpoint["state_dict"], strict=True)
    anchor_model.eval()
    for parameter in anchor_model.parameters():
        parameter.requires_grad_(False)
    if args.no_surprise_weighting:
        for row in records:
            row["sample_weight"] = 1.0
        surprise_info = {"enabled": False, "cap": args.surprise_cap}
    else:
        surprise_info = compute_policy_surprise_weights(
            anchor_model, records, train_ids, device,
            args.eval_batch_size, args.surprise_cap
        )
    metadata = {
        "schema": "graph_selfplay_candidate_training_v1",
        "dataset": str(args.dataset.resolve()), "games": dataset["plan"]["games"],
        "records": len(records), "train_records": len(train_ids),
        "validation_records": len(val_ids),
        "split": "every tenth sorted complete game ID held out",
        "starting_checkpoint": str(args.init_checkpoint.resolve()),
        "optimizer": "fresh AdamW", "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay, "batch_size": args.batch_size,
        "max_record_exposures": args.epochs,
        "policy_loss": "visit-count cross entropy normalized over legal actions only",
        "device": torch.cuda.get_device_name(0), "seed": args.seed,
        "freeze_bn_statistics": args.freeze_bn_statistics,
        "anchor_value_weight": args.anchor_value_weight,
        "anchor_policy_weight": args.anchor_policy_weight,
        "policy_surprise_weighting": surprise_info,
    }
    atomic_json(args.out / "plan.json", metadata)
    summary = {"plan": metadata, "variants": {}}
    for target_mix in (0.0, 0.7):
        name = f"lambda{int(round(target_mix * 100)):02d}"
        summary["variants"][name] = train_variant(
            records, train_ids, val_ids, args, device, args.out, target_mix,
            anchor_model, surprise_info
        )
        atomic_json(args.out / "status.json", {
            "state": "RUNNING", "completed_variants": list(summary["variants"]),
        })
    summary["state"] = "COMPLETE"
    atomic_json(args.out / "summary.json", summary)
    atomic_json(args.out / "status.json", {"state": "COMPLETE"})
    print(json.dumps({"state": "COMPLETE", "summary": str(args.out / "summary.json")},
                     indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
