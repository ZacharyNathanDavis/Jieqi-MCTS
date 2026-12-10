import argparse
import hashlib
import json
import math
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from graph_runtime import UciProcess


ROOT = Path(__file__).resolve().parents[2]


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def key_values(line):
    return dict(token.split("=", 1) for token in line.split()[1:] if "=" in token)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=ROOT / "network_epoch4_52p625.onnx")
    parser.add_argument("--rulespec", type=Path, default=ROOT / "search/rulespec.yaml")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--trials", type=int, default=8)
    parser.add_argument("--movetime-ms", type=int, default=1000)
    parser.add_argument("--network-v2", action="store_true")
    parsed = parser.parse_args()
    if parsed.trials < 3 or parsed.movetime_ms < 1:
        parser.error("calibration requires at least three trials and positive movetime")

    out = parsed.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    args = [
        "--model", parsed.model.resolve(), "--rulespec", parsed.rulespec.resolve(),
        "--graph-chance", "--worlds", "1", "--sims", "10000000",
        "--graph-depth", "16", "--batch-rounds", "32",
        "--movetime", str(parsed.movetime_ms), "--seed", "1",
    ]
    if parsed.network_v2:
        args.append("--network-v2")
    engine = UciProcess(parsed.exe.resolve(), args, cwd=ROOT, name="graph-calibration")
    rows = []
    try:
        uci_lines = engine.command("uci", "uciok", timeout=120)
        engine.command("isready", "readyok", timeout=120)
        backend = next((line for line in [*engine.tail, *uci_lines]
                        if "[jieqi_uci] cuda_ep=" in line), "")
        if "cuda_ep=1" not in backend:
            raise RuntimeError("CUDA EP was not active: " + (backend or "missing backend line"))

        config_lines = engine.command("jqconfig", "config ", timeout=30)
        config = next((line for line in config_lines if line.startswith("config ")), None)
        if not config:
            raise RuntimeError("missing effective search configuration")

        # Warm CUDA kernels and allocator before collecting timed trials.
        engine.command("jqseed 400000001", "ok seed", timeout=30)
        engine.command("jqsearchseed 400000101", "ok searchseed", timeout=30)
        warmup_start = time.perf_counter()
        warmup_lines = engine.command("jqdecide", "bestmove ", timeout=60)
        warmup_seconds = time.perf_counter() - warmup_start

        for index in range(parsed.trials):
            deal_seed = 410000000 + index * 7919
            search_seed = 420000000 + index * 104729
            engine.command(f"jqseed {deal_seed}", "ok seed", timeout=30)
            engine.command(f"jqsearchseed {search_seed}", "ok searchseed", timeout=30)
            fen_lines = engine.command("jieqifen red", "fen ", timeout=30)
            fen = next(line[4:] for line in fen_lines if line.startswith("fen "))
            started = time.perf_counter()
            lines = engine.command("jqdecide", "bestmove ", timeout=60)
            elapsed = time.perf_counter() - started
            timing_line = next((line for line in lines if line.startswith("graphtiming ")), None)
            stats_line = next((line for line in lines if line.startswith("stats ")), None)
            if timing_line is None or stats_line is None:
                raise RuntimeError("search omitted graph timing or stats: " + repr(lines[-12:]))
            timing = key_values(timing_line)
            stats = key_values(stats_line)
            rows.append({
                "trial": index,
                "deal_seed": deal_seed,
                "search_seed": search_seed,
                "public_fen": fen,
                "bestmove": lines[-1].split()[1],
                "elapsed_ms": elapsed * 1000.0,
                "simulations": int(timing["simulations"]),
                "nn_evals": int(stats["nn_evals"]),
                "nn_us": int(stats["nn_us"]),
            })

        counts = sorted(row["simulations"] for row in rows)
        median_count = int(statistics.median(counts))
        lower_quartile = counts[math.floor((len(counts) - 1) * 0.25)]
        fixed = max(1, median_count)
        if len({row["public_fen"] for row in rows}) != 1:
            raise RuntimeError("calibration seeds changed the public starting position")
        result = {
            "schema": "graph_simulation_calibration_v1",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "target_movetime_ms": parsed.movetime_ms,
            "trials": parsed.trials,
            "warmup_seconds": warmup_seconds,
            "warmup_bestmove": warmup_lines[-1].split()[1],
            "backend": backend,
            "config": key_values(config),
            "batch_rounds": 32,
            "network_v2": parsed.network_v2,
            "fixed_simulations": fixed,
            "count_min": min(counts),
            "count_p25": lower_quartile,
            "count_median": median_count,
            "count_max": max(counts),
            "elapsed_ms_median": statistics.median(row["elapsed_ms"] for row in rows),
            "trials_data": rows,
            "hashes": {
                "search_exe": sha256(parsed.exe),
                "model": sha256(parsed.model),
                "rulespec": sha256(parsed.rulespec),
            },
            "method": "Warm CUDA once, then run 1-second graph/chance searches on matched public start positions; fix tournament budget to the median completed simulation count.",
        }
        (out / "calibration.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
    finally:
        engine.close()


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"calibration failed: {exc}", file=sys.stderr)
        raise SystemExit(1)
