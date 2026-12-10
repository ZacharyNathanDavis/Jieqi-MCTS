"""Compare graph/chance builds on matched public game histories."""
import argparse
import hashlib
import json
import time
from pathlib import Path

from graph_runtime import UciProcess


ROOT = Path(__file__).resolve().parents[2]


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_decision(lines):
    best = next((line.split()[1] for line in lines if line.startswith("bestmove ")), None)
    roots = {}
    for line in lines:
        if not line.startswith("rootstat "):
            continue
        fields = dict(item.split("=", 1) for item in line.split()[1:] if "=" in item)
        roots[fields["move"]] = {
            key: fields[key] for key in ("visits", "mean", "stddev", "score")
        }
    if not best or not roots:
        raise RuntimeError("search returned incomplete root diagnostics")
    timing_line = next((line for line in lines if line.startswith("graphtiming ")), None)
    timing = (dict(item.split("=", 1) for item in timing_line.split()[1:] if "=" in item)
              if timing_line else {})
    return best, roots, timing


def run_build(exe, model, rulespec, cases, simulations):
    args = [
        "--model", str(model), "--rulespec", str(rulespec), "--graph-chance",
        "--worlds", "1", "--sims", str(simulations), "--graph-depth", "16",
        "--batch-rounds", "32", "--network-v2",
    ]
    engine = UciProcess(exe, args, cwd=ROOT, name=Path(exe).parent.name)
    results = []
    try:
        uci = engine.command("uci", "uciok", timeout=120)
        engine.command("isready", "readyok", timeout=120)
        backend = next((line for line in [*engine.tail, *uci]
                        if "[jieqi_uci] cuda_ep=" in line), "")
        if "cuda_ep=1" not in backend:
            raise RuntimeError(f"CUDA EP unavailable for {exe}: {backend}")
        for case in cases:
            engine.command(f"jqseed {case['game_seed']}", "ok seed")
            for ply, move in enumerate(case["moves"]):
                response = engine.command("jqapply " + move, "apply ")[-1]
                if not response.startswith("apply ok ") or f"ply={ply + 1}" not in response.split():
                    raise RuntimeError(f"history replay failed: case={case['id']} ply={ply} {response}")
            engine.command(f"jqsearchseed {case['search_seed']}", "ok searchseed")
            started = time.perf_counter()
            lines = engine.command("jqdecide", "bestmove ", timeout=180)
            wall_seconds = time.perf_counter() - started
            best, roots, timing = parse_decision(lines)
            results.append({"case_id": case["id"], "bestmove": best,
                            "wall_seconds": wall_seconds, "timing": timing,
                            "roots": roots})
    finally:
        engine.close()
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference-exe", type=Path, required=True)
    parser.add_argument("--candidate-exe", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--candidate-model", type=Path)
    parser.add_argument("--rulespec", type=Path, default=ROOT / "search/rulespec.yaml")
    parser.add_argument("--games-dir", type=Path, required=True)
    parser.add_argument("--game-ids", default="0,4,10,19")
    parser.add_argument("--plies", default="20,50")
    parser.add_argument("--seed-offsets", default="0,104729")
    parser.add_argument("--simulations", type=int, default=941)
    parser.add_argument("--min-cases", type=int, default=8)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.simulations < 1 or args.min_cases < 1:
        parser.error("simulations and minimum case count must be positive")

    games_dir = args.games_dir.resolve()
    positions = [int(value) for value in args.plies.split(",")]
    offsets = [int(value) for value in args.seed_offsets.split(",")]
    cases = []
    for game_id in [int(value) for value in args.game_ids.split(",")]:
        game_path = games_dir / f"game_{game_id:03d}.json"
        game = json.loads(game_path.read_text(encoding="utf-8"))
        if game.get("replay", {}).get("passed") is False:
            raise ValueError(f"source game failed independent replay: {game_path}")
        for ply in positions:
            if ply > len(game["moves"]):
                continue
            for offset in offsets:
                cases.append({
                    "id": f"game{game_id:03d}_ply{ply}_seed{offset}",
                    "game_seed": int(game["seed"]),
                    "search_seed": int(game.get("search_seed", game["seed"])) + offset,
                    "moves": game["moves"][:ply],
                })
    if len(cases) < args.min_cases:
        raise ValueError(f"expected at least {args.min_cases} matched history/seed cases, got {len(cases)}")

    reference = args.reference_exe.resolve()
    candidate = args.candidate_exe.resolve()
    model = args.model.resolve()
    candidate_model = (args.candidate_model or args.model).resolve()
    rulespec = args.rulespec.resolve()
    reference_rows = run_build(reference, model, rulespec, cases, args.simulations)
    candidate_rows = run_build(candidate, candidate_model, rulespec, cases, args.simulations)
    comparisons = []
    for old, new in zip(reference_rows, candidate_rows):
        same = old["bestmove"] == new["bestmove"] and old["roots"] == new["roots"]
        comparisons.append({"case_id": old["case_id"], "identical": same,
                            "reference_bestmove": old["bestmove"],
                            "candidate_bestmove": new["bestmove"],
                            "root_moves": len(old["roots"])})
    result = {
        "schema": "graph_build_equivalence_v1",
        "complete": all(item["identical"] for item in comparisons),
        "batch_rounds": 32,
        "simulations": args.simulations,
        "cases": len(cases),
        "hashes": {
            "reference_exe": sha256(reference), "candidate_exe": sha256(candidate),
            "model": sha256(model), "candidate_model": sha256(candidate_model),
            "rulespec": sha256(rulespec),
        },
        "comparisons": comparisons,
        "reference": reference_rows,
        "candidate": candidate_rows,
    }
    out = args.out.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: result[key] for key in ("complete", "batch_rounds", "simulations", "cases", "comparisons")},
                     ensure_ascii=False, indent=2))
    if not result["complete"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
