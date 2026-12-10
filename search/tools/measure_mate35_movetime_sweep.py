"""Measure completed Graph/Chance simulations over 1-12 second budgets."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import statistics
import time

from graph_runtime import UciProcess


ROOT = Path(__file__).resolve().parents[2]
GAME = ROOT / "search/experiments/cnn_v2_pika_screen_chancefix_20261113/game_017.json"
DEFAULT_ENGINE = ROOT / "search/io_binding_build_20261115/jieqi_root_policy.exe"
DEFAULT_MODEL = ROOT / "search/production_v2_20261114/cnn128x6_lambda07_policy.onnx"
DEFAULT_RULES = ROOT / "search/rulespec.yaml"


def parse_fields(line):
    return dict(token.split("=", 1) for token in line.split()[1:] if "=" in token)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def median(values):
    return statistics.median(values) if values else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--engine", type=Path, default=DEFAULT_ENGINE)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--rulespec", type=Path, default=DEFAULT_RULES)
    parser.add_argument("--durations", default=",".join(str(s * 1000) for s in range(1, 13)))
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--seed-offset", type=int, default=0)
    parser.add_argument("--max-sims", type=int, default=10_000_000)
    parser.add_argument("--timeout-slack", type=int, default=120)
    args = parser.parse_args()

    durations = [int(value) for value in args.durations.split(",")]
    if not durations or min(durations) < 1 or args.seeds < 1 or args.max_sims < 1:
        parser.error("durations, seeds, and max-sims must be positive")
    if len(set(durations)) != len(durations):
        parser.error("durations must be unique")

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    game = json.loads(GAME.read_text(encoding="utf-8"))
    if not game.get("replay", {}).get("passed") or len(game.get("moves", [])) != 136:
        raise ValueError("expected independently replayed game 17 with 136 plies")

    engine_path = args.engine.resolve()
    model_path = args.model.resolve()
    rules_path = args.rulespec.resolve()
    config = {
        "schema": "graph_mate35_movetime_sweep_v1",
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "position": {
            "game_id": game["game_id"],
            "game_seed": game["seed"],
            "source_ply": 69,
            "side_to_move": "black",
            "known_tactic": "e1e0",
        },
        "budget": {
            "durations_ms": durations,
            "seeds": args.seeds,
            "seed_values": [game["search_seed"] + args.seed_offset + i
                            for i in range(args.seeds)],
            "max_simulations": args.max_sims,
            "batch_rounds": 32,
            "joint_batch_buckets": True,
            "joint_batch_bucket_12": False,
            "exact_shape_warmup": True,
            "worlds": 1,
            "graph_depth": 16,
            "recursive_q": True,
            "network_v2": True,
        },
        "timed_region": "jqdecide only; excludes process/model startup, exact-shape warmup, and history replay",
        "inputs": {
            "engine": str(engine_path),
            "model": str(model_path),
            "rulespec": str(rules_path),
        },
        "hashes": {
            "engine": sha256(engine_path),
            "model": sha256(model_path),
            "rulespec": sha256(rules_path),
        },
    }
    (out / "config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    prefix = game["moves"][:69]
    rows = []
    failures = []
    try:
        for seed_index, search_seed in enumerate(config["budget"]["seed_values"]):
            # Reverse alternate seed sweeps to reduce duration/order bias.
            seed_durations = durations if seed_index % 2 == 0 else list(reversed(durations))
            for movetime_ms in seed_durations:
                engine_args = [
                    "--model", str(model_path), "--rulespec", str(rules_path),
                    "--graph-chance", "--worlds", "1", "--sims", str(args.max_sims),
                    "--graph-depth", "16", "--batch-rounds", "32", "--seed", "1",
                    "--network-v2", "--joint-batch-buckets",
                    "--warmup-joint-batches", "--movetime", str(movetime_ms),
                ]
                process = UciProcess(engine_path, engine_args, cwd=ROOT,
                                     name=f"mate35-time-{movetime_ms}-{search_seed}")
                try:
                    uci_lines = process.command("uci", "uciok", timeout=120)
                    backend = next((line for line in [*process.tail, *uci_lines]
                                    if "[jieqi_uci] cuda_ep=" in line), "")
                    if "cuda_ep=1" not in backend:
                        raise RuntimeError(f"expected CUDA inference: {backend}")
                    process.command("isready", "readyok", timeout=120)
                    contract_lines = process.command("jqconfig", "config ", timeout=30)
                    contract_line = next((line for line in contract_lines
                                          if line.startswith("config ")), None)
                    if contract_line is None:
                        raise RuntimeError("engine omitted effective search config")
                    effective = parse_fields(contract_line)
                    expected = {
                        "network_v2": "1", "graph_chance": "1", "worlds": "1",
                        "sims": str(args.max_sims), "graph_depth": "16",
                        "graph_recursive_q": "1", "truth_only": "0",
                        "joint_buckets": "1", "joint_bucket_12": "0",
                    }
                    if any(effective.get(key) != value for key, value in expected.items()):
                        raise RuntimeError(f"config mismatch: {effective}; expected {expected}")

                    process.command(f"jqseed {game['seed']}", "ok seed", timeout=30)
                    for ply, move in enumerate(prefix):
                        reply = process.command("jqapply " + move, "apply ", timeout=30)[-1]
                        if not reply.startswith("apply ok ") or f"ply={ply + 1}" not in reply.split():
                            raise ValueError(f"history replay failed at ply {ply}: {reply}")
                    fen = process.command("jqteacherfen black", "teacherfen ", timeout=30)[-1]
                    expected_fen = (
                        "5k2x/9/4b4/6x2/8p/6P2/3a3pX/4P2PP/4r4/1XXKBr2X "
                        "b C1P1N1B1c1n1 0 35"
                    )
                    if fen[len("teacherfen "):] != expected_fen:
                        raise ValueError(f"root observer mismatch: {fen}")
                    process.command(f"jqsearchseed {search_seed}", "ok searchseed", timeout=30)

                    started = time.monotonic()
                    lines = process.command(
                        "jqdecide", "bestmove ",
                        timeout=movetime_ms / 1000.0 + args.timeout_slack)
                    elapsed_ms = (time.monotonic() - started) * 1000.0
                    timing_line = next((line for line in lines
                                        if line.startswith("graphtiming ")), None)
                    stats_line = next((line for line in lines if line.startswith("stats ")), None)
                    if timing_line is None or stats_line is None:
                        raise RuntimeError("search omitted graph timing or stats")
                    timing, stats = parse_fields(timing_line), parse_fields(stats_line)
                    roots = [parse_fields(line) for line in lines
                             if line.startswith("rootstat ")]
                    bestmove = next(line.split()[1] for line in lines
                                    if line.startswith("bestmove "))
                    mate = next((row for row in roots if row.get("move") == "e1e0"), None)
                    row = {
                        "movetime_ms": movetime_ms,
                        "search_seed": search_seed,
                        "elapsed_ms": elapsed_ms,
                        "simulations": int(timing["simulations"]),
                        "sims_per_second": int(timing["simulations"]) / (elapsed_ms / 1000.0),
                        "nn_evals": int(stats.get("nn_evals", -1)),
                        "nn_us": int(stats.get("nn_us", -1)),
                        "batches": int(timing.get("batches", -1)),
                        "bestmove": bestmove,
                        "mate_visits": int(mate["visits"]) if mate else 0,
                        "mate_rank": (1 + sorted(roots, key=lambda x: -int(x["visits"]))
                                      .index(mate)) if mate else None,
                    }
                    rows.append(row)
                    (out / "results.json").write_text(
                        json.dumps(rows, ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8")
                    print(json.dumps(row, ensure_ascii=False), flush=True)
                except Exception as error:
                    failure = {
                        "movetime_ms": movetime_ms,
                        "search_seed": search_seed,
                        "error": repr(error),
                        "time_utc": datetime.now(timezone.utc).isoformat(),
                    }
                    failures.append(failure)
                    (out / "failures.json").write_text(
                        json.dumps(failures, ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8")
                    raise
                finally:
                    process.close()

        summary_rows = []
        for movetime_ms in durations:
            sample = [row for row in rows if row["movetime_ms"] == movetime_ms]
            counts = [row["simulations"] for row in sample]
            elapsed = [row["elapsed_ms"] for row in sample]
            summary_rows.append({
                "movetime_ms": movetime_ms,
                "trials": len(sample),
                "simulations_median": int(median(counts)),
                "simulations_min": min(counts),
                "simulations_max": max(counts),
                "elapsed_ms_median": median(elapsed),
                "sims_per_second_median": median(
                    [row["sims_per_second"] for row in sample]),
                "mate_selected": sum(row["bestmove"] == "e1e0" for row in sample),
                "mean_mate_visits": statistics.mean(row["mate_visits"] for row in sample),
            })
        summary = {
            "complete": True,
            "finished_utc": datetime.now(timezone.utc).isoformat(),
            "trials": len(rows),
            "failures": failures,
            "by_movetime": summary_rows,
            "interpretation": (
                "Fixed tactical-position throughput probe; not a strength test. "
                "The configured deadline is checked at graph batch boundaries, so "
                "elapsed search time can exceed movetime by setup or one in-flight batch."
            ),
        }
        (out / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    except BaseException as error:
        (out / "failure.json").write_text(json.dumps({
            "error": repr(error),
            "completed_rows": len(rows),
            "time_utc": datetime.now(timezone.utc).isoformat(),
        }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        raise


if __name__ == "__main__":
    main()
