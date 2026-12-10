#!/usr/bin/env python3
"""Run paired network games concurrently with resumable per-game outputs."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import ctypes
import json
import math
import os
from pathlib import Path
import queue
import statistics
import threading
import time

from run_network_head_to_head import (
    DEFAULT_ENGINE, DEFAULT_RULES, EXPECTED_NEW, EXPECTED_OLD,
    NEW_MODEL, OLD_MODEL, ROOT, Engine, Referee, digest, run_game,
)


def atomic_json(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    os.replace(temp, path)


def available_ram_gib():
    class MemoryStatus(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

    status = MemoryStatus()
    status.dwLength = ctypes.sizeof(status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        raise OSError("GlobalMemoryStatusEx failed")
    return status.ullAvailPhys / (1024 ** 3)


class MatchWorker:
    def __init__(self, index, args):
        self.index = index
        self.new = Engine(f"new-parallel-{index}", args.new_model, args)
        try:
            self.old = Engine(f"old-parallel-{index}", args.old_model, args)
            self.referee = Referee(args.engine, args.rulespec)
        except BaseException:
            self.new.close()
            if getattr(self, "old", None):
                self.old.close()
            raise

    def warmup(self, args, seed):
        result = {}
        for name, engine in (("NEW", self.new), ("OLD", self.old)):
            engine.reset(seed, seed + 100_000_000)
            move, diag = engine.move(args.simulations)
            result[name] = {"move": move, **diag}
        return result

    def play(self, deal, seed, new_red, game_id, args):
        return run_game(game_id, deal, seed, new_red,
                        self.new, self.old, self.referee, args)

    def close(self):
        for engine in (self.new, getattr(self, "old", None), getattr(self, "referee", None)):
            if engine is not None:
                engine.close()


def score(row):
    return 1.0 if row["winner"] == "NEW" else 0.5 if row["winner"] == "DRAW" else 0.0


def make_summary(rows, args, plan, failures):
    rows = sorted(rows, key=lambda row: row["game_id"])
    wins = sum(row["winner"] == "NEW" for row in rows)
    losses = sum(row["winner"] == "OLD" for row in rows)
    draws = sum(row["winner"] == "DRAW" for row in rows)
    points = sum(score(row) for row in rows)
    rate = points / len(rows) if rows else 0.0
    elo = 400.0 * math.log10(rate / (1.0 - rate)) if 0 < rate < 1 else None
    paired_scores = []
    incomplete_pairs = []
    for deal in range(args.games // 2):
        deal_rows = [row for row in rows if row["deal"] == deal]
        if len(deal_rows) == 2:
            paired_scores.append((deal, sum(score(row) for row in deal_rows)))
        elif deal_rows:
            incomplete_pairs.append(deal)
    deal_scores = [value for _, value in paired_scores]
    return {
        "state": "COMPLETE" if len(rows) == args.games and not failures else "INCOMPLETE",
        "games": len(rows), "target_games": args.games,
        "new_wins": wins, "old_wins": losses, "draws": draws,
        "new_score_points": points, "new_score_rate": rate,
        "new_elo_estimate": elo,
        "by_new_color": {
            color: {"games": sum(row["new_color"] == color for row in rows),
                    "score_points": sum(score(row) for row in rows if row["new_color"] == color)}
            for color in ("red", "black")},
        "average_plies": statistics.mean(row["plies"] for row in rows) if rows else None,
        "average_game_seconds": statistics.mean(row["seconds"] for row in rows) if rows else None,
        "paired_deal_record": {
            "completed_pairs": len(paired_scores),
            "new_wins": sum(value > 1.0 for value in deal_scores),
            "old_wins": sum(value < 1.0 for value in deal_scores),
            "split": sum(value == 1.0 for value in deal_scores),
            "incomplete_pairs": incomplete_pairs,
            "unplayed_pairs": args.games // 2 - len(paired_scores) - len(incomplete_pairs),
            "scores": deal_scores,
        },
        "paired_deal_splits": [{"deal": deal, "new_score": value}
                                for deal, value in paired_scores],
        "completed_game_ids": [row["game_id"] for row in rows],
        "failures": failures,
        "models": {"new_sha256": plan["new_model_sha256"],
                   "old_sha256": plan["old_model_sha256"]},
        "fixed_simulations_per_move": args.simulations if not args.movetime_ms else None,
        "movetime_ms": args.movetime_ms or None,
        "simulation_ceiling": args.simulations if args.movetime_ms else None,
        "workers": args.workers,
        "mean_simulations_per_move": (
            sum(row.get("new_simulations", 0) + row.get("old_simulations", 0) for row in rows)
            / sum(row["plies"] for row in rows)
        ) if rows else None,
        "no_promotion": True,
        "limitations": [
            "This is a paired self-play strength sample; Elo is descriptive.",
            "The two networks share search code, compute budget, hidden-deal seeds and paired colors.",
            "All terminal outcomes count only after independent CPU-referee replay.",
        ],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--engine", type=Path, default=DEFAULT_ENGINE)
    parser.add_argument("--rulespec", type=Path, default=DEFAULT_RULES)
    parser.add_argument("--old-model", type=Path, default=OLD_MODEL)
    parser.add_argument("--new-model", type=Path, default=NEW_MODEL)
    parser.add_argument("--games", type=int, default=80)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--min-free-ram-gib", type=float, default=2.5)
    parser.add_argument("--simulations", type=int, default=941)
    parser.add_argument("--movetime-ms", type=int, default=0)
    parser.add_argument("--simulation-ceiling", type=int, default=10000000)
    parser.add_argument("--seed-base", type=int, default=420000000)
    parser.add_argument("--move-limit-plies", type=int, default=0)
    parser.add_argument("--expected-old-sha256", default=EXPECTED_OLD)
    parser.add_argument("--expected-new-sha256", default=EXPECTED_NEW)
    parser.add_argument("--production-inference", action="store_true")
    parser.add_argument("--cache-root", type=Path,
                        default=ROOT / "search/cache/candidate_head_to_head")
    parser.add_argument("--tensorrt-lib", type=Path,
                        default=Path(r"D:\JieqiTensorRT_ort1202\runtime\tensorrt_libs"))
    parser.add_argument("--cuda-lib", type=Path, default=Path(r"D:\cuda_dll"))
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.games < 2 or args.games % 2 or args.workers < 1 or args.workers > 4:
        parser.error("games must be even; workers must be between 1 and 4")
    if args.movetime_ms < 0 or args.simulation_ceiling < 1 or args.min_free_ram_gib <= 0:
        parser.error("invalid timed-search budget")
    if args.movetime_ms:
        args.simulations = args.simulation_ceiling
    for path in (args.engine, args.rulespec, args.old_model, args.new_model):
        if not path.is_file():
            parser.error(f"missing input: {path}")
    if args.production_inference:
        for path in (args.tensorrt_lib / "nvinfer_10.dll", args.cuda_lib / "cudart64_12.dll"):
            if not path.is_file():
                parser.error(f"missing inference runtime: {path}")
    old_hash, new_hash = digest(args.old_model), digest(args.new_model)
    if old_hash != args.expected_old_sha256 or new_hash != args.expected_new_sha256:
        parser.error(f"network identity mismatch: old={old_hash}, new={new_hash}")
    # One worker keeps two network sessions and a referee alive; prior measured
    # peak use was about 5.1 GiB per worker during a one-second search.
    required_ram = args.workers * 5.1 + args.min_free_ram_gib
    available_ram = available_ram_gib()
    if available_ram < required_ram:
        parser.error(f"estimated RAM {required_ram:.1f} GiB for {args.workers} workers exceeds "
                     f"available {available_ram:.1f} GiB; lower --workers")

    args.out = args.out.resolve()
    engine_hash = digest(args.engine)
    rules_hash = digest(args.rulespec)
    plan = {
        "protocol": "paired_network_vs_network_parallel_v1",
        "target_games": args.games, "paired_deals": args.games // 2,
        "same_hidden_deal_per_pair": True, "paired_colors": ["red", "black"],
        "new_model": str(args.new_model.resolve()), "new_model_sha256": new_hash,
        "old_model": str(args.old_model.resolve()), "old_model_sha256": old_hash,
        "engine": str(args.engine.resolve()), "engine_sha256": engine_hash,
        "rulespec": str(args.rulespec.resolve()), "rulespec_sha256": rules_hash,
        "fixed_simulations_per_move": args.simulations if not args.movetime_ms else None,
        "movetime_ms": args.movetime_ms or None,
        "simulation_ceiling": args.simulations if args.movetime_ms else None,
        "production_inference": args.production_inference,
        "runtime_cache_root": str(args.cache_root.resolve()),
        "worlds": 1, "batch_rounds": 32, "graph_depth": 16,
        "network_v2": True, "graph_chance": True, "graph_recursive_q": True,
        "workers": args.workers, "worker_history": [args.workers],
        "seed_base": args.seed_base,
        "min_free_ram_gib": args.min_free_ram_gib,
        "move_limit_plies": args.move_limit_plies,
        "production_files_modified": False,
    }
    if not args.resume:
        if args.out.exists():
            parser.error(f"output directory already exists: {args.out}")
        args.out.mkdir(parents=True)
        atomic_json(args.out / "plan.json", plan)
        rows = []
    else:
        if not args.out.is_dir():
            parser.error("--resume requires an existing output directory")
        saved_plan = json.loads((args.out / "plan.json").read_text(encoding="utf-8"))
        for key in ("target_games", "new_model_sha256", "old_model_sha256",
                    "engine_sha256", "rulespec_sha256", "fixed_simulations_per_move",
                    "movetime_ms", "simulation_ceiling", "production_inference",
                    "seed_base", "paired_deals", "min_free_ram_gib"):
            if saved_plan.get(key) != plan.get(key):
                parser.error(f"resume identity changed for {key}")
        worker_history = saved_plan.get("worker_history", [saved_plan.get("workers", args.workers)])
        if not worker_history or worker_history[-1] != args.workers:
            worker_history.append(args.workers)
        plan["worker_history"] = worker_history
        atomic_json(args.out / "plan.json", plan)
        rows = []
        for path in sorted(args.out.glob("game_*.json")):
            row = json.loads(path.read_text(encoding="utf-8"))
            if row.get("replay", {}).get("passed"):
                rows.append(row)
    completed = {row["game_id"] for row in rows}
    initial_wins = sum(row["winner"] == "NEW" for row in rows)
    initial_losses = sum(row["winner"] == "OLD" for row in rows)
    initial_draws = sum(row["winner"] == "DRAW" for row in rows)
    state_lock = threading.Lock()
    rows_lock = threading.Lock()
    failure_lock = threading.Lock()
    stop = threading.Event()
    failures = []
    atomic_json(args.out / "status.json", {
        "state": "RUNNING", "completed": len(completed), "target": args.games,
        "wins": initial_wins, "losses": initial_losses, "draws": initial_draws,
        "workers": args.workers,
    })

    workers = []
    try:
        for index in range(args.workers):
            workers.append(MatchWorker(index, args))
            available_after_start = available_ram_gib()
            if available_after_start < args.min_free_ram_gib:
                raise MemoryError(
                    f"less than {args.min_free_ram_gib:.1f} GiB physical RAM remains "
                    f"after worker startup ({available_after_start:.2f} GiB)"
                )
        warmups = {}
        for index, worker in enumerate(workers):
            warmups[str(index)] = worker.warmup(args, args.seed_base - 1 - index)
        atomic_json(args.out / "warmup.json", warmups)

        work = queue.Queue()
        for deal in range(args.games // 2):
            ids = (deal * 2, deal * 2 + 1)
            if not all(game_id in completed for game_id in ids):
                work.put(deal)

        def worker_loop(worker):
            while not stop.is_set():
                try:
                    deal = work.get_nowait()
                except queue.Empty:
                    return
                available_before_deal = available_ram_gib()
                if available_before_deal < args.min_free_ram_gib:
                    work.put(deal)
                    with failure_lock:
                        failures.append({
                            "resource": "physical_ram_below_minimum",
                            "available_gib": round(available_before_deal, 2),
                            "minimum_gib": args.min_free_ram_gib,
                            "stopped_between_paired_deals": True,
                        })
                    stop.set()
                    return
                seed = args.seed_base + 7919 * deal
                try:
                    for color_index, new_red in enumerate((True, False)):
                        game_id = deal * 2 + color_index
                        if game_id in completed:
                            continue
                        row = worker.play(deal, seed, new_red, game_id, args)
                        atomic_json(args.out / f"game_{game_id:03d}.json", row)
                        with rows_lock:
                            rows.append(row)
                            completed.add(game_id)
                            wins = sum(r["winner"] == "NEW" for r in rows)
                            losses = sum(r["winner"] == "OLD" for r in rows)
                            draws = sum(r["winner"] == "DRAW" for r in rows)
                            atomic_json(args.out / "status.json", {
                                "state": "RUNNING", "completed": len(rows),
                                "target": args.games, "wins": wins,
                                "losses": losses, "draws": draws,
                                "workers": args.workers, "last_game_id": game_id,
                            })
                            print(json.dumps({"completed": len(rows), "target": args.games,
                                              "game_id": game_id, "winner": row["winner"],
                                              "new_color": row["new_color"],
                                              "plies": row["plies"],
                                              "workers": args.workers}, ensure_ascii=False), flush=True)
                    work.task_done()
                except BaseException as exc:
                    with failure_lock:
                        failures.append({"deal": deal, "worker": worker.index,
                                         "error": repr(exc)})
                    atomic_json(args.out / f"failure_deal_{deal:03d}.json", {
                        "deal": deal, "seed": seed, "worker": worker.index,
                        "error": repr(exc), "scored": False,
                    })
                    stop.set()
                    return

        with ThreadPoolExecutor(max_workers=len(workers)) as pool:
            futures = [pool.submit(worker_loop, worker) for worker in workers]
            for future in as_completed(futures):
                future.result()
    except BaseException as exc:
        if not failures:
            failures.append({"setup": repr(exc)})
        atomic_json(args.out / "status.json", {
            "state": "FAILED", "completed": len(rows), "target": args.games,
            "failures": failures, "workers": args.workers,
        })
    finally:
        stop.set()
        for worker in workers:
            worker.close()

    summary = make_summary(rows, args, plan, failures)
    atomic_json(args.out / "summary.json", summary)
    atomic_json(args.out / "status.json", {
        "state": summary["state"], "completed": len(rows),
        "target": args.games,
        "wins": summary["new_wins"], "losses": summary["old_wins"],
        "draws": summary["draws"], "workers": args.workers,
        "failures": failures,
    })
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    if summary["state"] != "COMPLETE":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
