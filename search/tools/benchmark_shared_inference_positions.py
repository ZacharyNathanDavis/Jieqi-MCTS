#!/usr/bin/env python3
"""Compare shared and per-worker inference on identical recorded positions."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

from benchmark_shared_inference_selfplay import ResourceSampler, free_ram_gib, gpu_snapshot

ROOT = Path(__file__).resolve().parents[2]
BASELINE = ROOT / "baselines/B20261119_epoch03_graphchance"
MATCH = ROOT / "search/experiments/pika_idempotent_300_1s_legal_20261119"
DEFAULT_EXE = ROOT / "search/shared_inference_benchmark_build/shared_inference_positions_benchmark.exe"
DEFAULT_MODEL = BASELINE / "bundle/cnn128x6_lambda07_policy.onnx"
DEFAULT_RULES = BASELINE / "bundle/rulespec.yaml"
DEFAULT_SEED = BASELINE / "runtime_cache_seed"


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def positions():
    rows = []
    for gid in (0, 2, 5, 8):
        path = MATCH / f"game_{gid:03d}.json"
        game = json.loads(path.read_text(encoding="utf-8"))
        for phase, fraction in (("opening", 0.0), ("middlegame", 0.45), ("endgame", 0.85)):
            ply = int(game["plies"] * fraction)
            rows.append({"id": len(rows), "name": f"game{gid:03d}_{phase}_ply{ply}",
                         "seed": int(game["seed"]), "moves": game["moves"][:ply],
                         "phase": phase, "source": str(path),
                         "source_sha256": digest(path)})
    return rows


def prepare_cache(cache: Path, seed: Path):
    if cache.exists():
        return
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.mkdir()
    if seed.is_dir():
        shutil.copytree(seed, cache, dirs_exist_ok=True)
        for path in cache.rglob("*"):
            if path.is_file():
                path.chmod(0o666)
    (cache / "epoch03_b32").mkdir(exist_ok=True)


def run_case(args, out: Path, row_set, mode: str, wait_us: int,
             repeat: int, workers: int):
    name = f"workers{workers:02d}_{mode}_wait{wait_us}_repeat{repeat:02d}"
    case_dir = out / name
    case_dir.mkdir()
    workload_path = case_dir / "workload.tsv"
    with workload_path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in row_set:
            search_seed = row["seed"] + 100_000_000 + repeat * 1009
            moves = ",".join(row["moves"])
            stream.write(f"{row['id']}\t{row['name']}\t{row['seed']}\t{search_seed}\t{moves}\n")

    cache_root = out / "runtime_cache" / f"workers{workers:02d}" / mode
    sessions = 1 if mode == "shared" else workers
    for index in range(sessions):
        session = "shared" if mode == "shared" else f"worker_{index}"
        prepare_cache(cache_root / session, args.cache_seed)
    cache_arg = cache_root.relative_to(ROOT).as_posix()
    command = [str(args.exe), mode, str(args.model), str(args.rulespec), cache_arg,
               str(workers), str(args.simulations), str(wait_us if mode == "shared" else 0),
               str(workload_path.relative_to(ROOT).as_posix())]
    env = os.environ.copy()
    trt_lib = Path(os.environ.get("JIEQI_TENSORRT_LIB", r"D:\JieqiTensorRT_ort1202\runtime\tensorrt_libs"))
    cuda_lib = Path(os.environ.get("JIEQI_CUDA_LIB", r"D:\cuda_dll"))
    env["PATH"] = os.pathsep.join(map(str, [args.exe.parent, BASELINE / "bundle", trt_lib,
                                             cuda_lib, env.get("PATH", "")]))
    started = time.monotonic()
    with ResourceSampler() as sampler:
        proc = subprocess.run(command, cwd=ROOT, env=env, capture_output=True,
                              text=True, encoding="utf-8", errors="replace",
                              timeout=args.timeout_seconds)
    wall_seconds = time.monotonic() - started
    (case_dir / "stdout.log").write_text(proc.stdout, encoding="utf-8")
    (case_dir / "stderr.log").write_text(proc.stderr, encoding="utf-8")
    if proc.returncode != 0:
        raise RuntimeError(f"{name} failed ({proc.returncode}); see {case_dir}")
    result = json.loads(proc.stdout.strip().splitlines()[-1])
    result.update({"repeat": repeat, "wait_us": wait_us, "workers": workers,
                   "wall_seconds": wall_seconds,
                   "resource_samples": sampler.samples,
                   "minimum_free_ram_gib": min((x["free_ram_gib"] for x in sampler.samples
                                                 if x["free_ram_gib"] >= 0), default=None),
                   "maximum_gpu_memory_mib": max((int(x["gpu"][0].split(",")[1].strip())
                                                   for x in sampler.samples if x["gpu"]), default=None)})
    (case_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--exe", type=Path, default=DEFAULT_EXE)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--rulespec", type=Path, default=DEFAULT_RULES)
    parser.add_argument("--cache-seed", type=Path, default=DEFAULT_SEED)
    parser.add_argument("--workers", nargs="+", type=int, default=[4])
    parser.add_argument("--simulations", type=int, default=1024)
    parser.add_argument("--wait-us", nargs="*", type=int, default=[0, 250])
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--timeout-seconds", type=int, default=1800)
    args = parser.parse_args()
    if any(worker < 1 or worker > 4 for worker in args.workers):
        parser.error("local fixed-position benchmark is limited to 1..4 workers")
    if args.simulations < 1 or args.repeats < 1 or any(x < 0 for x in args.wait_us):
        parser.error("simulations/repeats must be positive and wait values nonnegative")
    for path in (args.exe, args.model, args.rulespec):
        if not path.is_file():
            parser.error(f"missing input: {path}")
    args.out = args.out.resolve()
    if args.out.exists():
        parser.error(f"output directory exists: {args.out}")
    args.out.mkdir(parents=True)
    cases = positions()
    plan = {"protocol": "shared_inference_fixed_positions_v1", "cases": cases,
            "workers": args.workers, "simulations": args.simulations,
            "graph_depth": 16, "batch_rounds": 32, "movetime_ms": 0,
            "wait_us": args.wait_us, "repeats": args.repeats,
            "engine_sha256": digest(args.exe), "model_sha256": digest(args.model),
            "rulespec_sha256": digest(args.rulespec), "production_baseline_modified": False}
    (args.out / "plan.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")

    runs = []
    for workers in args.workers:
        for repeat in range(args.repeats):
            order = [("independent", 0), *(('shared', wait) for wait in args.wait_us)]
            if repeat % 2:
                order.reverse()
            for mode, wait in order:
                runs.append(run_case(args, args.out, cases, mode, wait, repeat, workers))
    controls = {(r["workers"], r["repeat"]): r for r in runs if r["mode"] == "independent"}
    one_worker = {r["repeat"]: r for r in runs
                  if r["mode"] == "independent" and r["workers"] == 1}
    for row in runs:
        control = (controls[(row["workers"], row["repeat"])]
                   if row["mode"] == "shared" else one_worker[row["repeat"]])
        control_rows = {r["id"]: r for r in control["rows"]}
        candidate_rows = {r["id"]: r for r in row["rows"]}
        row["comparison_workers"] = control["workers"]
        row["same_bestmove_rate"] = sum(
            candidate_rows[k]["bestmove"] == v["bestmove"] for k, v in control_rows.items()
        ) / len(control_rows)
        row["throughput_ratio_to_independent"] = (
            row["positions_per_hour"] / control["positions_per_hour"]
            if control["positions_per_hour"] else None)
    summary = {"state": "COMPLETE", "plan": plan, "runs": runs,
               "results_path": str(args.out)}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"state": summary["state"], "runs": [{k: r.get(k) for k in
                      ("mode", "wait_us", "repeat", "positions", "run_seconds",
                       "positions_per_hour", "throughput_ratio_to_independent",
                       "mean_search_seconds", "same_bestmove_rate", "service")}
                      for r in runs]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
