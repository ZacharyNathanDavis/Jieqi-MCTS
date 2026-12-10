#!/usr/bin/env python3
"""Paired 20-game comparison of two networks under an identical graph search."""
import argparse
import hashlib
import json
import math
import os
import statistics
import sys
import time
from pathlib import Path

from graph_runtime import UciProcess
from rule_runtime import game_plies, verify_rule_profile

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ENGINE = ROOT / "search/production_v2_20261114/jieqi_root_policy.exe"
DEFAULT_RULES = ROOT / "search/production_v2_20261114/rulespec.yaml"
OLD_MODEL = ROOT / "search/production_v2_20261114/cnn128x6_lambda07_policy.onnx"
NEW_MODEL = Path(r"D:\JieqiCloudTraining_20261116\paused_epoch03_20261117\cnn128x6_lambda07_policy.onnx")
EXPECTED_OLD = "4b5df2c4089f7987450d1a3553d9bce24657cfa7f1d19bdf80f2039fed0107d9"
EXPECTED_NEW = "f48941a940e460ce03c8660f73344a635900540add081f9aaae3ecd67fe1bc4a"


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def fields(line):
    return dict(token.split("=", 1) for token in line.split()[1:] if "=" in token)


def one(lines, prefix):
    return next((line for line in lines if line.startswith(prefix)), None)


class Engine:
    def __init__(self, name, model, args):
        self.name = name
        self.movetime_ms = getattr(args, "movetime_ms", 0)
        options = [
            "--model", str(model), "--rulespec", str(args.rulespec),
            "--network-v2", "--graph-chance", "--worlds", "1",
            "--sims", str(args.simulations), "--graph-depth", "16",
            "--batch-rounds", "32", "--graph-recursive-q", "--seed", "1",
        ]
        if getattr(args, "movetime_ms", 0) > 0:
            options.extend(["--movetime", str(args.movetime_ms)])
        env = None
        if getattr(args, "production_inference", False):
            options.extend(["--tensorrt-fixed-batch", "32", "--ort-io-binding",
                            "--warmup-joint-batches"])
            env = os.environ.copy()
            trt_lib = Path(args.tensorrt_lib)
            cuda_lib = Path(args.cuda_lib)
            env["PATH"] = os.pathsep.join(
                map(str, [Path(args.engine).resolve().parent, trt_lib, cuda_lib,
                          env.get("PATH", "")]))
            cache_dir = Path(args.cache_root) / name
            engine_cache = cache_dir / "epoch03_b32"
            engine_cache.mkdir(parents=True, exist_ok=True)
            env["JIEQI_TRT_ENGINE_CACHE_PATH"] = str(engine_cache.resolve())
            env["JIEQI_TRT_TIMING_CACHE_PATH"] = str((cache_dir / "timing.cache").resolve())
        self.uci = UciProcess(args.engine, options, cwd=ROOT, name=name, env=env)
        try:
            startup = self.uci.command("uci", "uciok", timeout=240)
            ready = self.uci.command("isready", "readyok", timeout=240)
            backend_line = next((line for line in [*self.uci.tail, *startup, *ready]
                                 if "[jieqi_uci] cuda_ep=" in line), "")
            if "cuda_ep=1" not in backend_line:
                raise RuntimeError(f"{name}: CUDA EP unavailable: {backend_line}")
            if getattr(args, "production_inference", False):
                backend = fields(backend_line)
                required = {"tensorrt_ep": "1", "trt_fixed_batch": "32", "io_binding": "1"}
                if any(backend.get(key) != value for key, value in required.items()):
                    raise RuntimeError(f"{name}: production inference path unavailable: {backend_line}")
            config_lines = self.uci.command("jqconfig", "config ", timeout=30)
            config_line = one(config_lines, "config ")
            rule_line = one(config_lines, "ruleprofile ")
            if not config_line or not rule_line:
                raise RuntimeError(f"{name}: missing engine contract")
            config = fields(config_line)
            profile = fields(rule_line)
            expected = {"worlds": "1", "sims": str(args.simulations),
                        "graph_chance": "1", "graph_depth": "16",
                        "truth_only": "0", "network_v2": "1",
                        "graph_recursive_q": "1"}
            if any(config.get(key) != value for key, value in expected.items()):
                raise RuntimeError(f"{name}: config mismatch: {config}")
            verify_rule_profile(profile, config)
            self.config = config
        except BaseException:
            self.close()
            raise

    def reset(self, seed, search_seed):
        self.uci.command(f"jqseed {seed}", "ok seed", timeout=30)
        self.uci.command(f"jqsearchseed {search_seed}", "ok searchseed", timeout=30)

    def move(self, expected_sims):
        started = time.perf_counter()
        lines = self.uci.command("jqdecide", "bestmove ", timeout=90)
        elapsed = time.perf_counter() - started
        best = one(lines, "bestmove ")
        timing = one(lines, "graphtiming ")
        if not best or len(best.split()) < 2:
            raise RuntimeError(f"{self.name}: missing bestmove")
        move = best.split()[1]
        if len(move) != 4 or move[0] not in "abcdefghi" or move[2] not in "abcdefghi" or move[1] not in "0123456789" or move[3] not in "0123456789":
            raise RuntimeError(f"{self.name}: invalid move {move}")
        simulations = int(fields(timing).get("simulations", -1)) if timing else -1
        timed = getattr(self, "movetime_ms", 0) > 0
        if not timing or (timed and not 1 <= simulations <= expected_sims) or (
                not timed and simulations != expected_sims):
            raise RuntimeError(f"{self.name}: fixed simulation budget changed: {timing}")
        return move, {"seconds": elapsed, "simulations": simulations}

    def apply(self, move, ply):
        lines = self.uci.command("jqapply " + move, "apply ", timeout=30)
        reply = one(lines, "apply ")
        if not reply or not reply.startswith("apply ok ") or f"ply={ply + 1}" not in reply.split():
            raise RuntimeError(f"{self.name}: rejected {move} at ply {ply}: {reply}")
        result_lines = self.uci.command("jqresult", "result ", timeout=30)
        result_line = one(result_lines, "result ")
        if not result_line or int(result_line.split()[1]) not in (0, 1, 2, 3):
            raise RuntimeError(f"{self.name}: invalid game result: {result_line}")
        return int(result_line.split()[1])

    def close(self):
        if getattr(self, "uci", None):
            self.uci.close()


class Referee:
    def __init__(self, exe, rulespec):
        self.uci = UciProcess(exe, ["--rulespec", str(rulespec), "--truth-only", "--cpu", "--seed", "1"],
                              cwd=ROOT, name="cpu-truth-referee")
        self.uci.command("uci", "uciok", timeout=60)
        self.uci.command("isready", "readyok", timeout=60)

    def reset(self, seed):
        self.uci.command(f"jqseed {seed}", "ok seed", timeout=30)

    def apply(self, move, ply):
        lines = self.uci.command("jqapply " + move, "apply ", timeout=30)
        reply = one(lines, "apply ")
        if not reply or not reply.startswith("apply ok ") or f"ply={ply + 1}" not in reply.split():
            raise RuntimeError(f"CPU referee rejected {move} at ply {ply}: {reply}")
        result_lines = self.uci.command("jqresult", "result ", timeout=30)
        result_line = one(result_lines, "result ")
        if not result_line:
            raise RuntimeError("CPU referee omitted game result")
        return int(result_line.split()[1])

    def replay(self, seed, moves, expected):
        self.reset(seed)
        result = 0
        for ply, move in enumerate(moves):
            result = self.apply(move, ply)
            if result and ply != len(moves) - 1:
                raise RuntimeError(f"CPU referee ended before last move at ply {ply + 1}")
        if result != expected:
            raise RuntimeError(f"CPU replay result mismatch: {result} != {expected}")
        return {"passed": True, "plies": len(moves), "terminal_result": result}

    def close(self):
        self.uci.close()


def game_result(result, new_red):
    if result not in (1, 2, 3):
        raise RuntimeError(f"game has no terminal result: {result}")
    new_won = (result == 1) == new_red
    return "DRAW" if result == 3 else ("NEW" if new_won else "OLD")


def run_game(game_id, deal, seed, new_red, new, old, referee, args):
    search_seed = seed + 100_000_000
    new.reset(seed, search_seed)
    old.reset(seed, search_seed)
    referee.reset(seed)
    moves = []
    decisions = {"NEW": [], "OLD": []}
    simulations = {"NEW": [], "OLD": []}
    started = time.perf_counter()
    for ply in game_plies(args.move_limit_plies):
        red_to_move = ply % 2 == 0
        is_new = red_to_move == new_red
        actor = new if is_new else old
        actor_name = "NEW" if is_new else "OLD"
        move, diag = actor.move(args.simulations)
        moves.append(move)
        decisions[actor_name].append(diag["seconds"])
        simulations[actor_name].append(diag["simulations"])
        results = [new.apply(move, ply), old.apply(move, ply), referee.apply(move, ply)]
        if len(set(results)) != 1:
            raise RuntimeError(f"result divergence at game {game_id}, ply {ply + 1}: {results}")
        result = results[0]
        if result:
            winner = game_result(result, new_red)
            replay = referee.replay(seed, moves, result)
            return {
                "game_id": game_id, "deal": deal, "seed": seed,
                "search_seed": search_seed,
                "new_color": "red" if new_red else "black",
                "winner": winner, "terminal_result": result,
                "plies": len(moves), "moves": moves,
                "new_search_seconds": sum(decisions["NEW"]),
                "old_search_seconds": sum(decisions["OLD"]),
                "new_simulations": sum(simulations["NEW"]),
                "old_simulations": sum(simulations["OLD"]),
                "new_mean_decision_seconds": statistics.mean(decisions["NEW"]),
                "old_mean_decision_seconds": statistics.mean(decisions["OLD"]),
                "new_mean_simulations_per_move": statistics.mean(simulations["NEW"]),
                "old_mean_simulations_per_move": statistics.mean(simulations["OLD"]),
                "seconds": time.perf_counter() - started, "replay": replay,
            }
    raise RuntimeError(f"game {game_id} exceeded {args.move_limit_plies} plies")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--engine", type=Path, default=DEFAULT_ENGINE)
    p.add_argument("--rulespec", type=Path, default=DEFAULT_RULES)
    p.add_argument("--old-model", type=Path, default=OLD_MODEL)
    p.add_argument("--new-model", type=Path, default=NEW_MODEL)
    p.add_argument("--games", type=int, default=20)
    p.add_argument("--simulations", type=int, default=941)
    p.add_argument("--seed-base", type=int, default=319170000)
    p.add_argument("--move-limit-plies", type=int, default=0)
    args = p.parse_args()
    if args.games != 20:
        p.error("this locked run is configured for exactly 20 games")
    for path in (args.engine, args.rulespec, args.old_model, args.new_model):
        if not path.is_file():
            p.error(f"missing input: {path}")
    old_hash, new_hash = digest(args.old_model), digest(args.new_model)
    if old_hash != EXPECTED_OLD or new_hash != EXPECTED_NEW:
        p.error(f"network identity mismatch: old={old_hash}, new={new_hash}")
    if args.out.exists():
        p.error(f"output directory already exists: {args.out}")
    args.out.mkdir(parents=True)
    plan = {
        "protocol": "paired_network_vs_network_v1",
        "target_games": 20, "paired_deals": 10,
        "same_hidden_deal_per_pair": True, "paired_colors": True,
        "old_model": str(args.old_model.resolve()), "old_model_sha256": old_hash,
        "new_model": str(args.new_model.resolve()), "new_model_sha256": new_hash,
        "engine": str(args.engine.resolve()), "engine_sha256": digest(args.engine),
        "rulespec": str(args.rulespec.resolve()), "rulespec_sha256": digest(args.rulespec),
        "fixed_simulations_per_move": args.simulations, "worlds": 1,
        "batch_rounds": 32, "graph_depth": 16,
        "network_v2": True, "graph_chance": True,
        "graph_recursive_q": True, "move_limit_plies": args.move_limit_plies,
        "seed_base": args.seed_base,
        "production_files_modified": False,
    }
    (args.out / "plan.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    (args.out / "status.json").write_text(
        json.dumps({"state": "RUNNING", "completed": 0, "target": 20,
                    "wins": 0, "losses": 0, "draws": 0}, indent=2) + "\n",
        encoding="utf-8")
    new = old = referee = None
    rows = []
    failure = None
    try:
        new = Engine("new-epoch03", args.new_model, args)
        old = Engine("old-production", args.old_model, args)
        referee = Referee(args.engine, args.rulespec)
        warm_seed = args.seed_base - 1
        for engine in (new, old):
            engine.reset(warm_seed, warm_seed + 100_000_000)
            move, diag = engine.move(args.simulations)
            (args.out / f"warmup_{engine.name}.json").write_text(
                json.dumps({"move": move, **diag}, indent=2) + "\n", encoding="utf-8")
        for deal in range(10):
            seed = args.seed_base + 7919 * deal
            for color_index, new_red in enumerate((True, False)):
                game_id = deal * 2 + color_index
                row = run_game(game_id, deal, seed, new_red, new, old, referee, args)
                rows.append(row)
                (args.out / f"game_{game_id:02d}.json").write_text(
                    json.dumps(row, indent=2) + "\n", encoding="utf-8")
                wins = sum(r["winner"] == "NEW" for r in rows)
                losses = sum(r["winner"] == "OLD" for r in rows)
                draws = sum(r["winner"] == "DRAW" for r in rows)
                (args.out / "status.json").write_text(
                    json.dumps({"state": "RUNNING", "completed": len(rows), "target": 20,
                                "wins": wins, "losses": losses, "draws": draws,
                                "last_game_id": game_id}, indent=2) + "\n",
                    encoding="utf-8")
                print(json.dumps({"completed": len(rows), "target": 20,
                                  "game_id": game_id, "winner": row["winner"],
                                  "new_color": row["new_color"], "plies": row["plies"],
                                  "record": f"{wins}-{losses}-{draws}"}), flush=True)
        score = sum(1.0 if r["winner"] == "NEW" else 0.5 if r["winner"] == "DRAW" else 0.0 for r in rows)
        n = len(rows)
        rate = score / n
        elo = 400.0 * math.log10(rate / (1.0 - rate)) if 0 < rate < 1 else None
        summary = {
            "state": "COMPLETE", "games": n,
            "new_wins": sum(r["winner"] == "NEW" for r in rows),
            "old_wins": sum(r["winner"] == "OLD" for r in rows),
            "draws": sum(r["winner"] == "DRAW" for r in rows),
            "new_score_points": score, "new_score_rate": rate,
            "new_elo_estimate": elo,
            "by_new_color": {
                color: {"games": sum(r["new_color"] == color for r in rows),
                        "score_points": sum((1.0 if r["winner"] == "NEW" else 0.5 if r["winner"] == "DRAW" else 0.0)
                                             for r in rows if r["new_color"] == color)}
                for color in ("red", "black")
            },
            "average_plies": statistics.mean(r["plies"] for r in rows),
            "average_game_seconds": statistics.mean(r["seconds"] for r in rows),
            "paired_deal_splits": [
                {"deal": deal,
                 "new_score": sum((1.0 if r["winner"] == "NEW" else 0.5 if r["winner"] == "DRAW" else 0.0)
                                  for r in rows if r["deal"] == deal)}
                for deal in range(10)],
            "limitations": [
                "20 games is a small strength sample; Elo is descriptive and highly uncertain.",
                "The two networks share the same search code, fixed budget, hidden-deal seeds and paired colors.",
                "A CPU referee replays every terminal game; results follow the frozen local rulespec.",
            ],
            "no_promotion": True,
        }
        (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(summary, indent=2), flush=True)
    except BaseException as exc:
        failure = repr(exc)
        state = {"state": "FAILED", "completed": len(rows), "target": 20,
                 "error": failure, "completed_game_ids": [r["game_id"] for r in rows]}
        (args.out / "status.json").write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
        raise
    finally:
        for engine in (new, old, referee):
            if engine is not None:
                engine.close()
    if failure:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
