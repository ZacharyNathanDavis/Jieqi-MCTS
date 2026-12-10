"""Compare persistent self-play sessions on the same timed position workload."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
import queue
import statistics
import threading
import time

from produce_graph_selfplay import GraphEngine, atomic_json, digest
from selfplay_runtime import inference_settings, writable_outside_baselines

ROOT = Path(__file__).resolve().parents[2]
BUNDLE = ROOT / "search/production_v2_20261114"
MATCH = ROOT / "search/experiments/pika_idempotent_300_1s_legal_20261119"


def cases():
    selected = []
    for gid in (0, 2, 5, 8):
        path = MATCH / f"game_{gid:03d}.json"
        row = json.loads(path.read_text(encoding="utf-8"))
        for phase, fraction in (("opening", 0), ("middlegame", .45), ("endgame", .85)):
            ply = int(row["plies"] * fraction)
            selected.append({"name": f"game{gid:03d}_{phase}_ply{ply}", "source": str(path),
                             "source_sha256": digest(path), "seed": row["seed"],
                             "moves": row["moves"][:ply], "phase": phase})
    return selected


def replay(engine, moves):
    for ply, move in enumerate(moves):
        rows = engine.uci.command("jqapply " + move, "apply ", timeout=30)
        if not rows[-1].startswith("apply ok ") or f"ply={ply + 1}" not in rows[-1].split():
            raise RuntimeError(f"benchmark replay failed at {ply}: {rows[-1]}")


def run_configuration(args, count, workload):
    destination = args.out / f"workers_{count:02d}"
    destination.mkdir(exist_ok=False)
    worker_args = argparse.Namespace(**vars(args))
    worker_args.out = destination
    # Separate cache files per session, reused across sequential benchmark configurations.
    worker_args.trt_cache_root = args.out / "runtime_cache"
    worker_args.inference = inference_settings(worker_args)
    engines, results, failures = [], [], []
    startup = time.perf_counter()
    try:
        for index in range(count):
            engines.append(GraphEngine(index, worker_args))
            print(json.dumps({"event": "worker_ready", "workers": count, "index": index,
                              "seconds": engines[-1].startup_seconds}), flush=True)
        startup_seconds = time.perf_counter() - startup
        pending = queue.Queue()
        for task in workload:
            pending.put(task)
        lock = threading.Lock()
        stop = threading.Event()
        def worker(index, engine):
            while not stop.is_set():
                try:
                    task = pending.get_nowait()
                except queue.Empty:
                    return
                try:
                    case = task["case"]
                    begin = time.perf_counter()
                    search_seed = case["seed"] + 100000000 + task["repeat"] * 1009
                    engine.reset(case["seed"], search_seed)
                    replay(engine, case["moves"])
                    replay_seconds = time.perf_counter() - begin
                    started = time.perf_counter()
                    row, move, result = engine.position_record(task["id"], case["seed"], search_seed,
                                                                len(case["moves"]), worker_args)
                    elapsed = time.perf_counter() - started
                    result_row = {"id": task["id"], "case": case["name"], "phase": case["phase"],
                        "worker": index, "repeat": task["repeat"], "simulations": row["simulations"],
                        "decision_seconds": row["decision_seconds"], "collector_step_seconds": elapsed,
                        "replay_seconds": replay_seconds, "move": move, "nn_evals": row.get("nn_evals"),
                        "nn_us": row.get("nn_us"), "root_visit_total": row["root_visit_total"]}
                    with lock:
                        results.append(result_row)
                        atomic_json(destination / "progress.json", {"completed": len(results), "target": len(workload)})
                except BaseException as exc:
                    failures.append({"worker": index, "task": task["id"], "error": repr(exc)})
                    stop.set()
                    return
        started = time.perf_counter()
        with ThreadPoolExecutor(max_workers=count) as pool:
            futures = [pool.submit(worker, index, engine) for index, engine in enumerate(engines)]
            for future in futures:
                future.result()
        wall = time.perf_counter() - started
        if failures or len(results) != len(workload):
            raise RuntimeError(f"incomplete parallel benchmark: {failures}")
        summary = {"workers": count, "passed": True, "steps": len(results),
            "startup_seconds": startup_seconds, "workload_wall_seconds": wall,
            "steps_per_second": len(results) / wall, "positions_per_hour": 3600 * len(results) / wall,
            "simulations_median": statistics.median(row["simulations"] for row in results),
            "simulations_mean": statistics.mean(row["simulations"] for row in results),
            "decision_seconds_median": statistics.median(row["decision_seconds"] for row in results),
            "decision_seconds_max": max(row["decision_seconds"] for row in results),
            "nn_evals_median": statistics.median(row["nn_evals"] for row in results),
            "total_simulations_per_second": sum(row["simulations"] for row in results) / wall,
            "inference": worker_args.inference, "failures": []}
        atomic_json(destination / "results.json", {"summary": summary, "rows": sorted(results, key=lambda r: r["id"])})
        print(json.dumps({"event": "configuration_complete", **summary}), flush=True)
        return summary
    finally:
        for engine in engines:
            engine.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", nargs="+", type=int, default=[1, 2, 4])
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument("--movetime-ms", type=int, default=1000)
    parser.add_argument("--engine", type=Path, default=BUNDLE / "jieqi_root_policy.exe")
    parser.add_argument("--model", type=Path, default=BUNDLE / "cnn128x6_lambda07_policy.onnx")
    parser.add_argument("--rulespec", type=Path, default=BUNDLE / "rulespec.yaml")
    args = parser.parse_args()
    if any(count <= 0 for count in args.workers) or args.repeats <= 0 or args.movetime_ms <= 0:
        parser.error("positive workers, repeats and movetime required")
    if any(count > 4 for count in args.workers):
        parser.error("this workstation is limited to 4 self-play workers by user request")
    args.out = writable_outside_baselines(args.out)
    args.out.mkdir(parents=True, exist_ok=False)
    args.device, args.gpu_backend = "cuda", "tensorrt"
    args.simulations, args.move_limit_plies, args.root_temperature = 10000000, 400, 0.0
    args.stop_at_epoch, args.trt_cache_root = None, None
    selected = cases()
    workload = [{"id": repeat * len(selected) + index, "repeat": repeat, "case": case}
                for repeat in range(args.repeats) for index, case in enumerate(selected)]
    pointer = json.loads((ROOT / "BASELINE.json").read_text(encoding="utf-8"))
    assert digest(args.engine) == pointer["search_sha256"]
    assert digest(args.model) == pointer["network_sha256"]
    plan = {"schema": "jieqi_selfplay_parallel_v1", "started_utc": datetime.now(timezone.utc).isoformat(),
            "baseline": pointer, "workers": args.workers, "movetime_ms": args.movetime_ms,
            "batch": 32, "steps_per_configuration": len(workload), "workload": workload,
            "note": "Fixed positions, not completed games. Wall throughput includes replay/setup CPU work; initialization and warmup excluded."}
    atomic_json(args.out / "plan.json", plan)
    summaries = []
    for count in args.workers:
        try:
            summaries.append(run_configuration(args, count, workload))
        except BaseException as exc:
            failure = {"workers": count, "error": repr(exc)}
            atomic_json(args.out / "failure.json", failure)
            atomic_json(args.out / "summary.json", {"state": "FAILED", "failure": failure,
                                                     "summaries": summaries})
            raise
        atomic_json(args.out / "summary.json", {"state": "RUNNING", "summaries": summaries})
    single = next((row for row in summaries if row["workers"] == 1), None)
    for row in summaries:
        if single:
            row["throughput_ratio_to_single"] = row["steps_per_second"] / single["steps_per_second"]
            row["median_simulations_ratio_to_single"] = row["simulations_median"] / single["simulations_median"]
    atomic_json(args.out / "summary.json", {"state": "COMPLETE", "summaries": summaries,
        "all_engine_model_hashes_unchanged": digest(args.engine) == pointer["search_sha256"] and digest(args.model) == pointer["network_sha256"]})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
