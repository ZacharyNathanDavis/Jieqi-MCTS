#!/usr/bin/env python3
"""Attach validation early stopping to an already-running cloud training job."""
import argparse
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time


def update(state, metric, epoch, min_delta, patience):
    if not math.isfinite(metric):
        return {**state, "stop": True, "reason": "non_finite_validation_metric"}
    improved = metric < state["anchor_brier"] - min_delta
    result = {**state, "last_epoch": epoch,
              "bad_epochs": 0 if improved else state["bad_epochs"] + 1}
    if improved:
        result["anchor_brier"] = metric
    if metric < state["best_brier"]:
        result.update(best_brier=metric, best_epoch=epoch)
    result["stop"] = result["bad_epochs"] >= patience
    result["reason"] = "validation_no_improvement" if result["stop"] else None
    return result


def save(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    temp.replace(path)


def alive(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().split()[2] != "Z"
    except FileNotFoundError:
        return False


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--patience", type=int, default=2)
    p.add_argument("--min-delta", type=float, default=0.0001)
    p.add_argument("--execute", action="store_true")
    args = p.parse_args()
    if args.patience < 1 or args.min_delta < 0:
        p.error("invalid early-stop parameters")
    directory = args.run / "early_stop"
    directory.mkdir(exist_ok=True)
    if not args.execute:
        with (directory / "watcher.log").open("ab") as log:
            child = subprocess.Popen(
                [sys.executable, "-u", str(Path(__file__).resolve()), "--run", str(args.run),
                 "--patience", str(args.patience), "--min-delta", str(args.min_delta), "--execute"],
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        print(json.dumps({"watcher_pid": child.pid, "status": str(directory / "status.json")}))
        return
    # The lock also prevents duplicate attachments from later reconnects.
    lock = directory / "watcher.lock"
    with lock.open("x") as f:
        f.write(str(os.getpid()))
    import torch
    from train_cnn_v2_candidate import JieqiNet, export_policy_onnx

    baseline = json.loads((args.run / "baseline.json").read_text())
    baseline_brier = baseline["metrics"]["value_brier_result"]
    selected = directory / "best.pt"
    shutil.copy2(args.run / "runner/best.pt", selected)
    status_path = directory / "status.json"
    run_status = json.loads((args.run / "status.json").read_text())
    expected_pid = run_status["child_pid"]
    supervisor_pid = run_status["supervisor_pid"]
    if run_status["status"] != "TRAINING":
        raise RuntimeError("attachment requires an active TRAINING phase")
    state = {"status": "MONITORING", "watcher_pid": os.getpid(),
             "training_pid": expected_pid, "patience": args.patience,
             "min_delta": args.min_delta, "metric": "value_brier_result",
             "best_brier": baseline_brier, "anchor_brier": baseline_brier,
             "best_epoch": 0, "last_epoch": 0, "bad_epochs": 0,
             "stop": False, "history": [], "selected_checkpoint": str(selected),
             "initial_plan_epoch_limit": 3, "continue_after_initial_plan": True,
             "continuation_learning_rate": 0.0001,
             "started_unix": time.time()}
    save(status_path, state)

    def snapshot(epoch, metric):
        source = args.run / "training/lambda07_policy/best.pt"
        deadline = time.monotonic() + 45
        while time.monotonic() < deadline:
            try:
                ckpt = torch.load(source, map_location="cpu", weights_only=False)
                if ckpt["epoch"] == epoch and ckpt["metrics"]["value_brier_result"] == metric:
                    temp = selected.with_suffix(".tmp")
                    torch.save(ckpt, temp)
                    temp.replace(selected)
                    return
            except (OSError, RuntimeError, EOFError):
                pass
            time.sleep(0.2)
        raise RuntimeError("could not snapshot the validated best checkpoint")

    def finalize():
        state["status"] = "EXPORTING_BEST"
        save(status_path, state)
        ckpt = torch.load(selected, map_location="cpu", weights_only=False)
        model = JieqiNet()
        model.load_state_dict(ckpt["state_dict"])
        export_policy_onnx(model, directory / "cnn128x6_lambda07_policy.onnx", torch.device("cpu"))
        state["selected_onnx"] = str(directory / "cnn128x6_lambda07_policy.onnx")
        state["status"] = "EARLY_STOPPED"
        state["finished_unix"] = time.time()
        save(status_path, state)

    def continuation():
        # The legacy trainer does not persist optimizer state. After its original
        # schedule ends, explicitly start a separate low-LR fine-tune stage.
        # Validation patience and best-model selection remain global across stages.
        import numpy as np
        import torch.nn.functional as F
        import train_cnn_v2_candidate as training
        from compact_cnn_dataset import open_dataset, load_batch
        training.load_batch = load_batch
        torch.set_num_threads(8)
        torch.backends.cudnn.benchmark = True
        device = torch.device("cuda")
        model = JieqiNet().to(device=device, memory_format=torch.channels_last)
        initial = torch.load(selected, map_location="cpu", weights_only=False)
        model.load_state_dict(initial["state_dict"])
        rows, train_ids, val_ids, metadata = open_dataset(args.run / "full_compact.bin")
        k = baseline["score_scale_k"]
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.0001, weight_decay=0.0001)
        scaler = torch.amp.GradScaler("cuda")
        rng = np.random.default_rng(20261116 + 1000)
        state.update(status="CONTINUING", continuation_optimizer="new AdamW; original optimizer was not saved",
                     continuation_initial_epoch=state["best_epoch"], continuation_dataset=metadata)
        save(status_path, state)
        main_state = json.loads((args.run / "status.json").read_text())
        main_state.update(status="TRAINING_CONTINUATION", child_pid=os.getpid(), early_stop=state)
        save(args.run / "status.json", main_state)
        with (directory / "continuation.log").open("a", buffering=1) as log:
            while not state["stop"]:
                epoch = state["last_epoch"] + 1
                model.train()
                order = rng.permutation(train_ids)
                value_sum = policy_sum = 0.0
                seen = 0
                started = time.monotonic()
                for step, start in enumerate(range(0, len(order), 256), 1):
                    ids = order[start:start + 256]
                    if len(ids) < 2:
                        continue
                    board, globals_, scores, outcome, action = load_batch(rows, ids, device)
                    action = training.mirror_batch(board, action, True)
                    board = board.contiguous(memory_format=torch.channels_last)
                    target = training.target_probabilities(scores, outcome, k, .7)
                    optimizer.zero_grad(set_to_none=True)
                    with torch.autocast(device_type="cuda", dtype=torch.float16):
                        probability, logits = model(board, globals_)
                        vloss = F.mse_loss(probability.float(), target.float())
                        ploss = F.cross_entropy(logits.float(), action)
                        loss = vloss + .01 * ploss
                    if not torch.isfinite(loss).item():
                        raise FloatingPointError("non-finite continuation training loss")
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                    scaler.step(optimizer)
                    scaler.update()
                    value_sum += float(vloss.detach()) * len(ids)
                    policy_sum += float(ploss.detach()) * len(ids)
                    seen += len(ids)
                    if step % 250 == 0:
                        log.write(json.dumps({"epoch": epoch, "step": step,
                                              "train_value_mse": value_sum / seen,
                                              "train_policy_cross_entropy": policy_sum / seen,
                                              "elapsed_seconds": time.monotonic() - started}) + "\n")
                metrics = training.evaluate(model, rows, val_ids, device, 256, k, .7)
                metrics.update(epoch=epoch, stage="low_lr_continuation",
                               train_value_mse=value_sum / seen,
                               train_policy_cross_entropy=policy_sum / seen,
                               train_records_seen=seen, seconds=time.monotonic() - started)
                ckpt = {"state_dict": {n: v.detach().cpu().clone() for n, v in model.state_dict().items()},
                        "channels": 128, "blocks": 6, "policy_dim": 32,
                        "epoch": epoch, "metrics": metrics, "target_mix": .7,
                        "policy_weight": .01, "score_scale_k": k, "seed": 20261116,
                        "selection": "full_validation_result_brier_with_early_stop"}
                # Last allows recovery without restarting a long running stage.
                last = {**ckpt, "optimizer": optimizer.state_dict(),
                        "scaler": scaler.state_dict(), "numpy_rng": rng.bit_generator.state,
                        "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all()}
                temp = directory / "last.tmp"
                torch.save(last, temp)
                temp.replace(directory / "last.pt")
                metric = metrics["value_brier_result"]
                if metric < state["best_brier"]:
                    torch.save(ckpt, selected.with_suffix(".tmp"))
                    selected.with_suffix(".tmp").replace(selected)
                next_state = update(state, metric, epoch, args.min_delta, args.patience)
                state.update(next_state)
                state["history"].append(metrics)
                state["updated_unix"] = time.time()
                save(status_path, state)
                log.write(json.dumps(metrics) + "\n")
        finalize()
        main_state.update(status="EARLY_STOPPED", early_stop=state, finished_unix=time.time())
        save(args.run / "status.json", main_state)

    try:
        while True:
            metrics = []
            for line in (args.run / "train.log").read_text().splitlines():
                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if "value_brier_result" in item and "epoch" in item:
                    metrics.append(item)
            for item in metrics:
                epoch, metric = item["epoch"], item["value_brier_result"]
                if epoch <= state["last_epoch"]:
                    continue
                if metric < state["best_brier"]:
                    snapshot(epoch, metric)
                state = update(state, metric, epoch, args.min_delta, args.patience)
                state["history"].append(item)
                state["updated_unix"] = time.time()
                save(status_path, state)
                print(json.dumps({k: state[k] for k in ("last_epoch", "best_epoch", "best_brier", "bad_epochs", "stop")}), flush=True)
                if state["stop"]:
                    # Only terminate the exact attached training process, never another job.
                    if alive(expected_pid):
                        command = Path(f"/proc/{expected_pid}/cmdline").read_bytes().split(b"\0")
                        if str(args.run / "runner/train_compact_cnn_candidate.py").encode() not in command:
                            raise RuntimeError("training PID identity changed; refusing termination")
                        os.kill(expected_pid, signal.SIGTERM)
                    deadline = time.monotonic() + 30
                    while (alive(expected_pid) or alive(supervisor_pid)) and time.monotonic() < deadline:
                        time.sleep(0.2)
                    if alive(expected_pid) or alive(supervisor_pid):
                        raise RuntimeError("training supervisor did not stop after SIGTERM")
                    finalize()
                    run_state = json.loads((args.run / "status.json").read_text())
                    run_state.update(status="EARLY_STOPPED", early_stop=state,
                                     finished_unix=time.time())
                    run_state.pop("error", None)
                    save(args.run / "status.json", run_state)
                    return
            run_status = json.loads((args.run / "status.json").read_text())
            if run_status["status"] == "COMPLETE":
                continuation()
                return
            if run_status["status"] == "FAILED" or not alive(supervisor_pid):
                raise RuntimeError(f"training ended unexpectedly: {run_status.get('error')}")
            time.sleep(5)
    except BaseException as exc:
        state.update(status="WATCHER_FAILED", error=repr(exc), updated_unix=time.time())
        save(status_path, state)
        raise


if __name__ == "__main__":
    main()
