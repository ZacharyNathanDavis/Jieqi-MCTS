#!/usr/bin/env python3
"""Supervise a full-data conversion and three-epoch candidate training run."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import traceback


def save(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2) + "\n")
    temp.replace(path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--package", type=Path, required=True)
    p.add_argument("--execute", action="store_true")
    args = p.parse_args()
    args.run.mkdir(exist_ok=True, parents=True)
    if not args.execute:
        with (args.run / "supervisor.log").open("ab") as log:
            child = subprocess.Popen(
                [sys.executable, "-u", str(Path(__file__).resolve()),
                 "--run", str(args.run), "--package", str(args.package), "--execute"],
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                start_new_session=True, cwd=args.run,
            )
        print(json.dumps({"supervisor_pid": child.pid, "run": str(args.run)}))
        return
    status_path = args.run / "status.json"
    state = {"status": "STARTING", "started_unix": time.time(),
             "supervisor_pid": __import__("os").getpid(),
             "scope": "422385 games, 32680197 records; old v3 plus four published policy batches",
             "policy_target": "played move one-hot; top-K scores retained as source only",
             "epochs": 3, "batch_size": 256, "learning_rate": 0.001,
             "validation": "whole games gid % 10 == 0; original legacy gids preserved"}
    save(status_path, state)
    runner = Path(__file__).resolve().parent
    dataset = args.run / "full_compact.bin"

    def phase(name, command, logfile):
        state.update({"status": name, "command": command, "phase_started_unix": time.time()})
        save(status_path, state)
        with (args.run / logfile).open("ab") as log:
            child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, cwd=runner)
            state["child_pid"] = child.pid
            save(status_path, state)
            code = child.wait()
        if code:
            raise RuntimeError(f"{name} failed with exit code {code}; see {logfile}")

    try:
        phase("CONVERTING", [sys.executable, "-u", str(runner / "prepare_compact_abj_dataset.py"),
                             str(args.package), str(dataset), "--workers", "6",
                             "--zstd", str(Path(sys.executable).parent / "zstd")], "convert.log")
        receipt = json.loads(dataset.with_suffix(".manifest.json").read_text())
        if (receipt["games"], receipt["records"]) != (422385, 32680197):
            raise ValueError("merged data differs from the agreed upload totals")
        state["dataset"] = receipt
        phase("BASELINE_EVALUATION", [sys.executable, "-u", str(runner / "evaluate_cloud_cnn_baseline.py"),
                                      str(dataset), str(runner / "best.pt"), str(args.run / "baseline.json")],
              "baseline.log")
        phase("TRAINING", [sys.executable, "-u", str(runner / "train_compact_cnn_candidate.py"),
                           str(dataset), str(args.run / "training"),
                           "--variants", "lambda07_policy", "--epochs", "3",
                           "--batch-size", "256", "--eval-batch-size", "256",
                           "--learning-rate", "0.001", "--cpu-threads", "8",
                           "--log-every-batches", "250", "--seed", "20261116",
                           "--init-checkpoint", str(runner / "best.pt")], "train.log")
        state.update({"status": "COMPLETE", "finished_unix": time.time()})
        save(status_path, state)
    except BaseException as exc:
        state.update({"status": "FAILED", "error": repr(exc), "finished_unix": time.time()})
        save(status_path, state)
        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()
