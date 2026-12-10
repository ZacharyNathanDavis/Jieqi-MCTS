"""Fixed-position search-parameter ablations for Graph/Chance search."""

import argparse
import hashlib
import json
import math
import statistics
import time
from pathlib import Path

from graph_runtime import UciProcess


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_GAME = ROOT / "search/experiments/cnn_v2_pika_screen_chancefix_20261113/game_017.json"
DEFAULT_ENGINE = ROOT / "search/experiments/search_quality_20261116/build/jieqi_root_policy.exe"
DEFAULT_MODEL = ROOT / "search/production_v2_20261114/cnn128x6_lambda07_policy.onnx"
DEFAULT_RULES = ROOT / "search/rulespec.yaml"
DEFAULT_REFEREE = ROOT / "search/formal_build/jieqi_root_policy.exe"
EXPECTED_ROOT_FEN = (
    "5k2x/9/4b4/6x2/8p/6P2/3a3pX/4P2PP/4r4/1XXKBr2X "
    "b C1P1N1B1c1n1 0 35"
)


def fields(line):
    return dict(item.split("=", 1) for item in line.split()[1:] if "=" in item)


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_decision(lines, target_move=None):
    roots = []
    root_diagnostics = []
    opponent_replies = []
    for line in lines:
        if line.startswith("rootstat "):
            row = fields(line)
            roots.append({
                "move": row["move"],
                "visits": int(row["visits"]),
                "mean": float(row["mean"]),
                "score": float(row["score"]),
            })
        elif line.startswith("rootdiag "):
            root_diagnostics.append(fields(line))
        elif line.startswith("rootreply "):
            opponent_replies.append(fields(line))
    best = next((line.split()[1] for line in lines if line.startswith("bestmove ")), None)
    timing_line = next((line for line in lines if line.startswith("graphtiming ")), None)
    if not best or not roots or not timing_line:
        raise RuntimeError("incomplete decision diagnostics")
    timing = fields(timing_line)
    total = sum(row["visits"] for row in roots)
    if total <= 0:
        raise RuntimeError("root visit total is empty")
    entropy = -sum((row["visits"] / total) * math.log(row["visits"] / total)
                   for row in roots if row["visits"] > 0)
    top_share = max(row["visits"] for row in roots) / total
    target = next((row for row in roots if row["move"] == target_move), None) if target_move else None
    rank = next((i + 1 for i, row in enumerate(
        sorted(roots, key=lambda item: (-item["visits"], item["move"])))
                 if row["move"] == target_move), None) if target_move else None
    return {
        "selected": best,
        "root_moves": int(timing.get("root_legal_moves", len(roots))),
        "visited_action_count": len(roots),
        "root_visit_entropy": entropy,
        "root_visit_top_share": top_share,
        "target_move": target_move,
        "target_selected": best == target_move if target_move else False,
        "target_visits": target["visits"] if target else 0,
        "target_rank": rank,
        # Keep the old field names so existing game17 reports remain readable.
        "mate_selected": best == "e1e0",
        "mate_visits": next((row["visits"] for row in roots if row["move"] == "e1e0"), 0),
        "mate_rank": next((i + 1 for i, row in enumerate(
            sorted(roots, key=lambda item: (-item["visits"], item["move"])))
                           if row["move"] == "e1e0"), None),
        "root_top": sorted(roots, key=lambda item: (-item["visits"], item["move"]))[:12],
        "root_diagnostics": root_diagnostics,
        "opponent_replies": opponent_replies,
        "graphtiming": timing,
    }


def run_case(engine, model, rulespec, game, config, search_seed, sims, graph_depth, timeout,
             target_ply, target_side, target_fen, target_move,
             joint_batch_buckets=False, require_cuda=False):
    args = [
        "--model", str(model), "--rulespec", str(rulespec), "--graph-chance",
        "--worlds", "1", "--sims", str(sims), "--graph-depth", str(graph_depth),
        "--batch-rounds", "32", "--network-v2", "--seed", "1",
        "--policy-temperature", str(config["temperature"]),
        "--policy-uniform-mix", str(config["uniform_mix"]),
        "--c-puct", str(config["c_puct"]),
    ]
    if config.get("root_temperature") is not None:
        args += ["--root-policy-temperature", str(config["root_temperature"])]
    if config.get("check_extensions", 0):
        args += ["--graph-check-extensions", str(config["check_extensions"])]
    if config.get("stratified_worlds"):
        args.append("--graph-stratified-worlds")
    if joint_batch_buckets:
        args.append("--joint-batch-buckets")
    process = UciProcess(engine, args, cwd=ROOT, name=f"prior-{config['name']}-{search_seed}")
    started = time.monotonic()
    try:
        uci_lines = process.command("uci", "uciok", timeout=120)
        if require_cuda and not any(
                "cuda_ep=1" in line for line in [*process.tail, *uci_lines]):
            raise RuntimeError("CUDA EP was required but not active")
        process.command("isready", "readyok", timeout=120)
        config_lines = process.command("jqconfig", "config ", timeout=30)
        config_line = next((line for line in config_lines if line.startswith("config ")), None)
        if config_line is None:
            raise RuntimeError("engine omitted effective search configuration")
        effective = fields(config_line)
        expected = {
            "worlds": "1", "sims": str(sims), "graph_chance": "1",
            "graph_depth": str(graph_depth), "network_v2": "1", "graph_recursive_q": "1",
            "joint_buckets": "1" if joint_batch_buckets else "0",
            "policy_temperature": str(config["temperature"]),
            "root_policy_temperature": str(config.get("root_temperature", 0.0)),
            "policy_uniform_mix": str(config["uniform_mix"]),
            "graph_check_extensions": str(config.get("check_extensions", 0)),
            "batch_rounds": "32", "c_puct": str(config["c_puct"]),
        }
        for key, expected_value in expected.items():
            actual_value = effective.get(key)
            if actual_value is None:
                raise RuntimeError(f"engine config omitted {key}: {effective}")
            if key in {"policy_temperature", "root_policy_temperature",
                       "policy_uniform_mix", "c_puct"}:
                if not math.isclose(float(actual_value), float(expected_value),
                                    rel_tol=0.0, abs_tol=1e-7):
                    raise RuntimeError(
                        f"engine config mismatch for {key}: {actual_value} != {expected_value}")
            elif actual_value != expected_value:
                raise RuntimeError(
                    f"engine config mismatch for {key}: {actual_value} != {expected_value}")
        process.command(f"jqseed {game['seed']}", "ok seed", timeout=30)
        for ply, move in enumerate(game["moves"][:target_ply]):
            reply = process.command("jqapply " + move, "apply ", timeout=30)[-1]
            if not reply.startswith("apply ok ") or f"ply={ply + 1}" not in reply.split():
                raise RuntimeError(f"history replay failed at ply {ply}: {reply}")
        fen_line = process.command(f"jqteacherfen {target_side}", "teacherfen ", timeout=30)[-1]
        if fen_line[len("teacherfen "):] != target_fen:
            raise RuntimeError(f"replayed root mismatch: {fen_line}")
        process.command(f"jqsearchseed {search_seed}", "ok searchseed", timeout=30)
        decision_started = time.monotonic()
        row = parse_decision(process.command("jqdecide", "bestmove ", timeout=timeout), target_move)
        row["decision_seconds"] = time.monotonic() - decision_started
        actual_sims = int(row["graphtiming"].get("simulations", -1))
        if actual_sims != sims:
            raise RuntimeError(f"simulation count mismatch: {actual_sims} != {sims}")
        row["check_extension_nodes"] = int(
            row["graphtiming"].get("check_extension_nodes", "0"))
        row["engine_config"] = effective
        row["search_seed"] = search_seed
        row["simulations"] = sims
        row["setup_and_decision_seconds"] = time.monotonic() - started
        row["setup_and_replay_seconds"] = (
            row["setup_and_decision_seconds"] - row["decision_seconds"])
        return row
    finally:
        process.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--engine", type=Path, default=DEFAULT_ENGINE)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--rulespec", type=Path, default=DEFAULT_RULES)
    parser.add_argument("--referee", type=Path, default=DEFAULT_REFEREE)
    parser.add_argument("--game", type=Path, default=DEFAULT_GAME)
    parser.add_argument("--target-ply", type=int, default=69,
                        help="zero-based root ply to replay to before searching")
    parser.add_argument("--target-move",
                        help="root move to track; defaults to the recorded move at target-ply")
    parser.add_argument("--sims", type=int, default=941)
    parser.add_argument("--graph-depth", type=int, default=16)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--seed-offset", type=int, default=0)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--include-stratified", action="store_true",
                        help="also screen balanced full-world batches")
    parser.add_argument("--root-only", action="store_true",
                        help="compare baseline with root-only policy temperatures")
    parser.add_argument("--check-extensions", action="store_true",
                        help="compare fixed depth with check-evasion extensions")
    parser.add_argument("--baseline-only", action="store_true",
                        help="run only the unchanged search parameters and collect diagnostics")
    parser.add_argument("--joint-batch-buckets", action="store_true",
                        help="pad network batches to the production bucket set")
    parser.add_argument("--require-cuda", action="store_true",
                        help="fail instead of silently benchmarking CPU fallback")
    args = parser.parse_args()
    if args.sims < 1 or args.seeds < 1 or args.graph_depth < 1:
        parser.error("sims, graph depth, and seeds must be positive")
    game = json.loads(args.game.resolve().read_text(encoding="utf-8"))
    if not game.get("replay", {}).get("passed"):
        raise ValueError("game must have passed independent replay")
    if args.target_ply < 0 or args.target_ply >= len(game.get("moves", [])):
        raise ValueError(f"target-ply out of range: {args.target_ply}")
    recorded_move = game["moves"][args.target_ply]
    if args.target_move:
        target_move = args.target_move
    elif args.game.resolve() == DEFAULT_GAME.resolve() and args.target_ply == 69:
        # Preserve the original game17 mate3 screen when old commands omit --target-move.
        target_move = "e1e0"
    else:
        target_move = recorded_move
    target_side = "red" if args.target_ply % 2 == 0 else "black"
    target_trace = game.get("trace", [])[args.target_ply]
    if target_trace.get("ply") != args.target_ply or target_trace.get("move") != recorded_move:
        raise ValueError("target trace does not match target-ply/target-move")
    referee = UciProcess(args.referee.resolve(), [
        "--rulespec", str(args.rulespec.resolve()), "--truth-only", "--cpu", "--seed", "1",
    ], cwd=ROOT, name="ablation-target-ref")
    try:
        referee.command("uci", "uciok", timeout=30)
        referee.command("isready", "readyok", timeout=30)
        referee.command(f"jqseed {game['seed']}", "ok seed", timeout=30)
        for ply, move in enumerate(game["moves"][:args.target_ply]):
            reply = referee.command("jqapply " + move, "apply ", timeout=30)[-1]
            if not reply.startswith("apply ok ") or f"ply={ply + 1}" not in reply.split():
                raise RuntimeError(f"referee replay failed at ply {ply}: {reply}")
        target_fen = referee.command(f"jqteacherfen {target_side}", "teacherfen ", timeout=30)[-1]
        target_fen = target_fen[len("teacherfen "):]
    finally:
        referee.close()
    if sum((args.root_only, args.check_extensions, args.baseline_only)) > 1:
        parser.error("choose only one of --root-only, --check-extensions, --baseline-only")
    if args.baseline_only:
        configs = [
            {"name": "baseline", "temperature": 1.0, "uniform_mix": 0.0,
             "c_puct": 1.5, "check_extensions": 0},
        ]
    elif args.root_only:
        configs = [
            {"name": "baseline", "temperature": 1.0, "uniform_mix": 0.0, "c_puct": 1.5,
             "check_extensions": 0},
            {"name": "root_hot_1p1", "temperature": 1.0, "root_temperature": 1.1,
             "uniform_mix": 0.0, "c_puct": 1.5, "check_extensions": 0},
            {"name": "root_hot_1p2", "temperature": 1.0, "root_temperature": 1.2,
             "uniform_mix": 0.0, "c_puct": 1.5, "check_extensions": 0},
            {"name": "root_hot_1p5", "temperature": 1.0, "root_temperature": 1.5,
             "uniform_mix": 0.0, "c_puct": 1.5, "check_extensions": 0},
        ]
    elif args.check_extensions:
        configs = [
            {"name": "baseline", "temperature": 1.0, "uniform_mix": 0.0,
             "c_puct": 1.5, "check_extensions": 0},
            {"name": "check_extend_2", "temperature": 1.0, "uniform_mix": 0.0,
             "c_puct": 1.5, "check_extensions": 2},
            {"name": "check_extend_4", "temperature": 1.0, "uniform_mix": 0.0,
             "c_puct": 1.5, "check_extensions": 4},
        ]
    else:
        configs = [
            {"name": "baseline", "temperature": 1.0, "uniform_mix": 0.0,
             "c_puct": 1.5, "check_extensions": 0},
            {"name": "hot_prior", "temperature": 1.5, "uniform_mix": 0.0,
             "c_puct": 1.5, "check_extensions": 0},
            {"name": "uniform25", "temperature": 1.0, "uniform_mix": 0.25,
             "c_puct": 1.5, "check_extensions": 0},
            {"name": "lower_cpuct", "temperature": 1.0, "uniform_mix": 0.0,
             "c_puct": 1.0, "check_extensions": 0},
        ]
    if args.include_stratified and not args.root_only:
        configs.append({"name": "stratified_worlds", "temperature": 1.0,
                        "uniform_mix": 0.0, "c_puct": 1.5, "check_extensions": 0,
                        "stratified_worlds": True})
    seeds = [int(game["search_seed"]) + args.seed_offset + i for i in range(args.seeds)]
    rows = []
    out = args.out.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=False)
    progress_path = out / "progress.jsonl"
    for config in configs:
        for seed in seeds:
            row = run_case(args.engine.resolve(), args.model.resolve(), args.rulespec.resolve(),
                           game, config, seed, args.sims, args.graph_depth, args.timeout,
                           args.target_ply, target_side, target_fen, target_move,
                           args.joint_batch_buckets, args.require_cuda)
            rows.append({"config": config, **row})
            with progress_path.open("a", encoding="utf-8") as progress:
                progress.write(json.dumps(rows[-1], ensure_ascii=False) + "\n")
            print(json.dumps({"config": config["name"], "seed": seed,
                              "selected": row["selected"], "target_move": row["target_move"],
                              "target_selected": row["target_selected"],
                              "target_visits": row["target_visits"],
                              "target_rank": row["target_rank"],
                              "prior_entropy": row["graphtiming"].get("root_prior_entropy"),
                              "prior_max": row["graphtiming"].get("root_prior_max"),
                              "decision_seconds": row["decision_seconds"],
                              "check_extension_nodes": row["check_extension_nodes"]},
                             ensure_ascii=False), flush=True)
    summary = []
    for config in configs:
        group = [row for row in rows if row["config"]["name"] == config["name"]]
        ranks = [row["mate_rank"] for row in group if row["mate_rank"] is not None]
        summary.append({
            **config,
            "trials": len(group),
            "target_move": group[0]["target_move"],
            "target_selected": sum(row["target_selected"] for row in group),
            "target_selected_rate": sum(row["target_selected"] for row in group) / len(group),
            "mean_target_visits": statistics.mean(row["target_visits"] for row in group),
            "mean_target_rank": statistics.mean(
                [row["target_rank"] for row in group if row["target_rank"] is not None]
            ) if any(row["target_rank"] is not None for row in group) else None,
            "target_unvisited_trials": sum(row["target_rank"] is None for row in group),
            "mate_selected": sum(row["mate_selected"] for row in group),
            "mate_selected_rate": sum(row["mate_selected"] for row in group) / len(group),
            "mean_mate_visits": statistics.mean(row["mate_visits"] for row in group),
            "mean_mate_rank": statistics.mean(ranks) if ranks else None,
            "mate_unvisited_trials": len(group) - len(ranks),
            "mean_root_visit_entropy": statistics.mean(row["root_visit_entropy"] for row in group),
            "mean_root_visit_top_share": statistics.mean(row["root_visit_top_share"] for row in group),
            "mean_prior_entropy": statistics.mean(float(row["graphtiming"].get("root_prior_entropy", "nan")) for row in group),
            "mean_prior_max": statistics.mean(float(row["graphtiming"].get("root_prior_max", "nan")) for row in group),
            "mean_decision_seconds": statistics.mean(row["decision_seconds"] for row in group),
            "selected_moves": {move: sum(row["selected"] == move for row in group)
                               for move in sorted({row["selected"] for row in group})},
        })
    source_files = [
        ROOT / "search/source/engine/belief_mcts.h",
        ROOT / "search/source/engine/is_mcts.cpp",
        ROOT / "search/source/engine/is_mcts.h",
        ROOT / "search/source/selfplay/jieqi_uci.cpp",
        Path(__file__).resolve(),
    ]
    result = {
        "schema": "graph_search_ablation_v2",
        "complete": True,
        "position": {"game": str(args.game.resolve()), "game_id": game["game_id"],
                     "target_ply": args.target_ply, "target_side": target_side,
                     "target_move": target_move, "root_fen": target_fen},
        "engine": str(args.engine.resolve()), "model": str(args.model.resolve()),
        "hashes": {
            "engine_sha256": sha256_file(args.engine.resolve()),
            "model_sha256": sha256_file(args.model.resolve()),
            "source_sha256": {
                str(path.relative_to(ROOT)): sha256_file(path)
                for path in source_files
            },
        },
        "simulations": args.sims, "graph_depth": args.graph_depth,
        "batch_rounds": 32, "seeds": seeds,
        "joint_batch_buckets": args.joint_batch_buckets,
        "summary": summary, "rows": rows,
        "interpretation": "Single fixed tactical position; this is a search screen, not a strength gate.",
        "limitations": ["One position and three deterministic search seeds per configuration.",
                        "All configurations use the same current-source candidate and model.",
                        "Pika paired games are required before any production promotion."],
    }
    (out / "report.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"complete": True, "summary": summary}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
