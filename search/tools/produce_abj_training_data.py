#!/usr/bin/env python3
"""Produce a finite, logged ABJ batch and validate its CNN v3 conversion."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import time

from convert_abj_records_to_network_v3 import convert_file
from validate_network_v3_dataset import validate
from abj_teacher_runtime import teacher_paths, weight_filename


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    default_engine, default_weights = teacher_paths(producer=True)
    parser.add_argument("--engine", type=Path, default=default_engine)
    parser.add_argument("--weights", type=Path, default=default_weights)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--games", type=int, default=10000)
    parser.add_argument("--nodes", type=int, default=5120)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--max-ply", type=int, default=400)
    args = parser.parse_args()
    if (min(args.games, args.nodes, args.threads, args.max_ply) <= 0
            or not 0 <= args.seed <= 0xffffffffffffffff):
        raise SystemExit("positive budgets and an unsigned 64-bit seed are required")
    source_engine, source_weights = args.engine.resolve(), args.weights.resolve()
    if not source_engine.is_file() or not source_weights.is_file():
        raise SystemExit("ABJ engine and network files must exist")
    run = args.output_dir.resolve()
    if run.exists():
        raise SystemExit(f"refusing to append to or overwrite existing run: {run}")
    run.mkdir(parents=True)
    engine = run / "abjchess.exe"
    weights = run / weight_filename(source_weights)
    shutil.copy2(source_engine, engine)
    shutil.copy2(source_weights, weights)
    raw, dataset = run / "records.bin", run / "samples_v3.bin"
    command = (
        f"selfplay games {args.games} nodes {args.nodes} threads {args.threads} "
        f"seed {args.seed} random 0 hash 1 maxply {args.max_ply} "
        f"evalfile {weights.name} out records.bin"
    )
    manifest = {
        "status": "running", "command": command, "games": args.games,
        "nodes": args.nodes, "threads": args.threads, "seed": args.seed,
        "max_ply": args.max_ply, "random_opening_plies": 0,
        "engine_sha256": sha256(engine), "weights_sha256": sha256(weights),
        "rules": "ABJ teacher rules; not certified equivalent to project rules",
    }
    receipt = run / "manifest.json"

    def save():
        receipt.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    save()
    started = time.perf_counter()
    try:
        # ABJ appends raw output, so a new run directory is mandatory.
        with (run / "selfplay.log").open("w", encoding="utf-8") as log:
            process = subprocess.Popen(
                [str(engine)], cwd=run, stdin=subprocess.PIPE,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding="utf-8", errors="replace",
            )
            process.stdin.write(command + "\nquit\n")
            process.stdin.close()
            completed_records = None
            loaded = False
            errors = []
            for line in process.stdout:
                log.write(line)
                log.flush()
                print(line.rstrip(), flush=True)
                loaded |= f"selfplay: loaded {weights.name}" in line
                if any(token in line.lower() for token in (
                    "apply failed", "cannot load", "cannot open", "error",
                )):
                    errors.append(line.strip())
                match = re.search(r"selfplay done (\d+) games, (\d+) records", line)
                if match:
                    if int(match[1]) != args.games:
                        raise RuntimeError("ABJ completed the wrong number of games")
                    completed_records = int(match[2])
            return_code = process.wait()
        if return_code or errors or not loaded or not completed_records:
            raise RuntimeError(
                f"ABJ production incomplete: code={return_code}, errors={errors}"
            )
        if raw.stat().st_size != completed_records * 112:
            raise ValueError("ABJ completion count disagrees with raw file size")
        manifest["production_seconds"] = time.perf_counter() - started
        manifest["status"] = "converting"
        save()
        manifest["conversion"] = convert_file(
            raw, dataset, seed=args.seed, nodes=args.nodes,
            threads=args.threads, max_ply=args.max_ply, expected_games=args.games,
        )
        manifest["validation"] = validate(dataset)
        manifest["raw_sha256"] = sha256(raw)
        manifest["dataset_sha256"] = sha256(dataset)
        manifest["status"] = "complete"
        manifest["total_seconds"] = time.perf_counter() - started
        save()
    except BaseException as exc:
        manifest["status"] = "failed"
        manifest["error"] = repr(exc)
        save()
        raise
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
