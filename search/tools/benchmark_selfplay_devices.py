#!/usr/bin/env python3
"""Compare CPU and CUDA self-play search throughput on fixed positions."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import statistics
import time

from graph_runtime import UciProcess

ROOT = Path(__file__).resolve().parents[2]
GAME17 = ROOT / "search/experiments/cnn_v2_pika_screen_chancefix_20261113/game_017.json"
BUNDLE = ROOT / "search/production_v2_20261114"


def fields(line: str) -> dict[str, str]:
    return dict(token.split("=", 1) for token in line.split()[1:] if "=" in token)


def one(lines, prefix: str):
    return next((line for line in lines if line.startswith(prefix)), None)


class SearchProcess:
    def __init__(self, args, device: str):
        options = [
            "--model", str(args.model), "--rulespec", str(args.rulespec),
            "--network-v2", "--graph-chance", "--worlds", "1",
            "--sims", str(args.simulations), "--graph-depth", "16",
            "--batch-rounds", "32", "--graph-recursive-q", "--seed", "1",
        ]
        if device == "cpu":
            options.append("--cpu")
        self.uci = UciProcess(args.engine, options, cwd=ROOT,
                              name=f"device-benchmark-{device}")
        try:
            startup = self.uci.command("uci", "uciok", timeout=120)
            ready = self.uci.command("isready", "readyok", timeout=120)
            backend = "\n".join([*self.uci.tail, *startup, *ready])
            expected = "cuda_ep=1" if device == "cuda" else "cuda_ep=0"
            if expected not in backend:
                raise RuntimeError(f"expected {expected}; startup was {backend[-1000:]}")
            self.uci.command("jqconfig", "config ", timeout=30)
        except BaseException:
            self.close()
            raise

    def reset(self, deal_seed: int, search_seed: int):
        self.uci.command(f"jqseed {deal_seed}", "ok seed", timeout=30)
        self.uci.command(f"jqsearchseed {search_seed}", "ok searchseed", timeout=30)

    def apply(self, moves: list[str]):
        for ply, move in enumerate(moves):
            rows = self.uci.command(f"jqapply {move}", "apply ", timeout=30)
            line = one(rows, "apply ") or ""
            if not line.startswith("apply ok ") or f"ply={ply + 1}" not in line.split():
                raise RuntimeError(f"failed to replay benchmark history at ply {ply}: {line}")

    def search(self, expected_sims: int) -> dict:
        started = time.perf_counter()
        rows = self.uci.command("jqdecide", "bestmove ", timeout=300)
        elapsed = time.perf_counter() - started
        best = one(rows, "bestmove ") or ""
        timing = one(rows, "graphtiming ") or ""
        if not best or not timing:
            raise RuntimeError(f"search diagnostics missing: {rows[-10:]}")
        sims = int(fields(timing).get("simulations", -1))
        if sims != expected_sims:
            raise RuntimeError(f"simulation count {sims} != {expected_sims}")
        visits = {}
        for line in rows:
            if line.startswith("rootstat "):
                item = fields(line)
                visits[item["move"]] = int(item["visits"])
        total = sum(visits.values())
        if total <= 0:
            raise RuntimeError("no root visits reported")
        entropy = -sum((n / total) * math.log(n / total) for n in visits.values() if n)
        return {"best_move": best.split()[1], "seconds": elapsed,
                "simulations": sims, "sims_per_second": sims / elapsed,
                "root_visit_total": total, "root_entropy": entropy,
                "root_visits": visits}

    def close(self):
        if getattr(self, "uci", None):
            self.uci.close()


def run_one(args, device: str, case: dict, repeat: int) -> dict:
    proc = SearchProcess(args, device)
    try:
        warm_seed = args.seed_base + 100_000 + repeat
        proc.reset(warm_seed, warm_seed + 20_000_000)
        proc.search(args.simulations)
        proc.reset(case["deal_seed"], args.seed_base + 30_000_000 + repeat)
        proc.apply(case["moves"])
        result = proc.search(args.simulations)
        return {"device": device, "case": case["name"], "repeat": repeat,
                "deal_seed": case["deal_seed"], **result}
    finally:
        proc.close()


def total_variation(a: dict[str, int], b: dict[str, int]) -> float:
    total_a, total_b = sum(a.values()), sum(b.values())
    keys = set(a) | set(b)
    return 0.5 * sum(abs(a.get(k, 0) / total_a - b.get(k, 0) / total_b)
                     for k in keys)


def summarize(rows: list[dict]) -> dict:
    groups = defaultdict(list)
    for row in rows:
        groups[(row["case"], row["device"])].append(row)
    by_case = {}
    for (case, device), values in sorted(groups.items()):
        times = [row["seconds"] for row in values]
        rates = [row["sims_per_second"] for row in values]
        by_case.setdefault(case, {})[device] = {
            "runs": len(values), "median_seconds": statistics.median(times),
            "median_sims_per_second": statistics.median(rates),
            "best_moves": [row["best_move"] for row in values],
            "root_entropies": [row["root_entropy"] for row in values],
        }
    pairs = {}
    for case in sorted({row["case"] for row in rows}):
        for repeat in sorted({row["repeat"] for row in rows if row["case"] == case}):
            cpu = next(row for row in rows if row["case"] == case and row["repeat"] == repeat and row["device"] == "cpu")
            cuda = next(row for row in rows if row["case"] == case and row["repeat"] == repeat and row["device"] == "cuda")
            pairs[f"{case}:{repeat}"] = {
                "best_move_agreement": cpu["best_move"] == cuda["best_move"],
                "root_visit_total_variation": total_variation(cpu["root_visits"], cuda["root_visits"]),
                "cuda_speedup": cpu["seconds"] / cuda["seconds"],
            }
    return {"by_case": by_case, "paired_comparisons": pairs}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--engine", type=Path, default=BUNDLE / "jieqi_root_policy.exe")
    parser.add_argument("--model", type=Path, default=BUNDLE / "cnn128x6_lambda07_policy.onnx")
    parser.add_argument("--rulespec", type=Path, default=BUNDLE / "rulespec.yaml")
    parser.add_argument("--simulations", type=int, default=941)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed-base", type=int, default=219353352)
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"output already exists: {args.out}")
    for path in (args.engine, args.model, args.rulespec, GAME17):
        if not path.is_file():
            parser.error(f"missing input: {path}")
    source_game = json.loads(GAME17.read_text(encoding="utf-8"))
    history = source_game["moves"]
    cases = [
        {"name": "opening", "moves": [], "deal_seed": args.seed_base},
        {"name": "game17_ply35", "moves": history[:35], "deal_seed": source_game["seed"]},
        {"name": "game17_ply69", "moves": history[:69], "deal_seed": source_game["seed"]},
    ]
    args.out.mkdir(parents=True)
    rows = []
    for repeat in range(args.repeats):
        devices = ("cuda", "cpu") if repeat % 2 == 0 else ("cpu", "cuda")
        for case in cases:
            for device in devices:
                result = run_one(args, device, case, repeat)
                rows.append(result)
                print(json.dumps({key: value for key, value in result.items()
                                  if key != "root_visits"}), flush=True)
                with (args.out / "samples.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(result, separators=(",", ":")) + "\n")
    report = {
        "schema": "selfplay_cpu_cuda_benchmark_v1",
        "gamesource": str(GAME17), "simulations": args.simulations,
        "repeats": args.repeats, "worlds": 1, "graph_depth": 16,
        "batch_rounds": 32, "summary": summarize(rows), "runs": rows,
    }
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n",
                                          encoding="utf-8")
    print(json.dumps(report["summary"], indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
