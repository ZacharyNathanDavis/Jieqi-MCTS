#!/usr/bin/env python3
"""Collect resumable observer-only Graph/Chance self-play records."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import queue
import re
import secrets
import threading
import time

import numpy as np

from graph_runtime import UciProcess
from selfplay_runtime import (engine_runtime, inference_settings, verify_backend,
                              verify_search_budget, writable_outside_baselines,
                              verify_worker_count)
from selfplay_runtime import simulations_for_ply
from rule_runtime import game_plies, verify_rule_profile

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BUNDLE = ROOT / "search/production_v2_20261114"
UCI_MOVE = re.compile(r"^[a-i][0-9][a-i][0-9]$")
FEATURE_BYTES = 260


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def fields(line: str) -> dict[str, str]:
    return dict(token.split("=", 1) for token in line.split()[1:] if "=" in token)


def action_q_record(decision, legal_ids, side, feature_hex, simulations, search_seed, identity):
    """Optional training labels, aligned to the complete legal list.

    These are recursive edge utilities, not independent Monte Carlo estimates.
    Graph stddev is currently zero-filled; preserve it without treating it as SE.
    Caller must explicitly disable transposition catch-up stops.
    """
    values = {}
    for line in decision:
        if not line.startswith('rootstat '):
            continue
        stat = fields(line)
        action = action_id(stat['move'], side)
        if action not in legal_ids or action in values:
            raise ValueError('Invalid or duplicate action-Q root statistic')
        visits, mean, sd = int(stat['visits']), float(stat['mean']), float(stat['stddev'])
        if visits < 0 or not math.isfinite(mean) or not -1 <= mean <= 1 or not math.isfinite(sd) or sd < 0:
            raise ValueError('Invalid action-Q root statistic')
        values[action] = (mean, visits, sd)
    return dict(action_q=[values[a][0] if a in values and values[a][1] else None for a in legal_ids],
        action_q_visits=[values[a][1] if a in values else 0 for a in legal_ids],
        action_q_stddev=[values[a][2] if a in values else None for a in legal_ids],
        action_q_provenance=dict(schema='root_action_q_v1', perspective='side_to_move',
            utility='minus1_plus1', source='recursive_root_edge_q',
            support_semantics='root_edge_visits_correlated_not_iid',
            stddev_semantics='graph_placeholder_not_standard_error',
            graph_transposition_stop=False, simulations=simulations, search_seed=search_seed,
            observation_sha256=hashlib.sha256(bytes.fromhex(feature_hex)).hexdigest(), **identity))


def one(lines: list[str], prefix: str) -> str | None:
    return next((line for line in lines if line.startswith(prefix)), None)


def atomic_json(path: Path, value: object) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    os.replace(temp, path)


def stop_requested(args: argparse.Namespace, stop: threading.Event | None = None) -> bool:
    return (stop is not None and stop.is_set()) or (
        args.stop_at_epoch is not None and time.time() >= args.stop_at_epoch
    )


def action_id(move: str, side: int) -> int:
    if not UCI_MOVE.fullmatch(move) or side not in (0, 1):
        raise ValueError(f"invalid move or side: {move}, {side}")
    source_row = int(move[1])
    target_row = int(move[3])
    if side == 0:
        source_row = 9 - source_row
        target_row = 9 - target_row
    source = source_row * 9 + ord(move[0]) - ord("a")
    target = target_row * 9 + ord(move[2]) - ord("a")
    return source * 90 + target


def sample_root_visit_action(legal_actions: list[int], visit_counts: list[int],
                             temperature: float,
                             rng: np.random.Generator) -> tuple[int, float]:
    """Sample a legal move with probability proportional to visits**(1/tau)."""
    visits = np.asarray(visit_counts, dtype=np.float64)
    if (len(legal_actions) == 0 or visits.shape != (len(legal_actions),)
            or not np.isfinite(visits).all() or np.any(visits < 0)
            or not math.isfinite(temperature) or temperature < 0):
        raise ValueError("invalid legal actions, root visits, or move temperature")
    positive = np.flatnonzero(visits > 0)
    if len(positive) == 0:
        raise ValueError("root visit distribution has no visited legal action")
    if temperature == 0:
        best = int(positive[np.argmax(visits[positive])])
        return int(legal_actions[best]), 1.0
    log_weights = np.log(visits[positive]) / temperature
    log_weights -= log_weights.max()
    probabilities = np.exp(log_weights)
    probabilities /= probabilities.sum()
    selected = int(rng.choice(len(positive), p=probabilities))
    return int(legal_actions[positive[selected]]), float(probabilities[selected])


def decode_compact_features(value: str) -> tuple[np.ndarray, np.ndarray]:
    raw = bytes.fromhex(value)
    if len(raw) != FEATURE_BYTES:
        raise ValueError(f"compact feature row has {len(raw)} bytes, expected {FEATURE_BYTES}")
    pieces = np.unpackbits(np.frombuffer(raw[:180], dtype=np.uint8), bitorder="little")
    if pieces.size != 16 * 90:
        raise AssertionError("packed piece plane size changed")
    globals_ = np.frombuffer(raw[180:], dtype="<f4")
    if globals_.shape != (20,) or not np.isfinite(globals_).all():
        raise ValueError("invalid global feature vector")
    if np.any(globals_ < -1e-6) or np.any(globals_ > 1.00001):
        raise ValueError("global features outside [0,1]")
    return pieces.reshape(16, 90), globals_.copy()


class GraphEngine:
    def __init__(self, index: int, args: argparse.Namespace):
        self.name = f"graph-selfplay-{index}"
        self.active_budget = args.simulations
        started = time.perf_counter()
        options = [
            "--model", str(args.model), "--rulespec", str(args.rulespec),
            "--network-v2", "--graph-chance", "--worlds", "1",
            "--sims", str(args.simulations), "--graph-depth", "16",
            "--batch-rounds", "32", "--graph-recursive-q", "--seed", "1",
        ]
        if args.movetime_ms > 0:
            options += ["--movetime", str(args.movetime_ms)]
        if getattr(args, 'no_graph_transposition_stop', True):
            options += ['--no-graph-transposition-stop']
        else:
            options += ['--graph-transposition-stop']
        runtime_options, env, cache = engine_runtime(args, index)
        options += runtime_options
        if args.root_policy_temperature > 0:
            options += ["--root-policy-temperature", str(args.root_policy_temperature)]
        self.uci = UciProcess(args.engine, options, cwd=ROOT, env=env, name=self.name)
        try:
            startup = self.uci.command("uci", "uciok", timeout=240)
            ready = self.uci.command("isready", "readyok", timeout=240)
            self.backend = verify_backend(
                [*startup, *ready], args.inference["backend"],
                require_trt_diagnostics=(os.name == "nt"),
                require_io_binding=args.inference["io_binding"],
                require_cuda_warmup=(args.inference["backend"] == "cuda"
                                     and args.inference["warmup_batches"]))
            caps = self.uci.command("jqcapabilities", "capabilities ", timeout=30)
            cap = one(caps, "capabilities ") or ""
            for name in ("observer_input_v3=1", "legal_moves=1", "root_visits=1"):
                if name not in cap:
                    raise RuntimeError(f"engine lacks {name}: {cap}")
            config_lines = self.uci.command("jqconfig", "config ", timeout=30)
            config = fields(one(config_lines, "config ") or "")
            profile = fields(one(config_lines, "ruleprofile ") or "")
            expected = {
                "worlds": "1", "sims": str(args.simulations),
                "graph_chance": "1", "graph_depth": "16",
                "network_v2": "1", "graph_recursive_q": "1",
                "truth_only": "0",
                "batch_rounds": "32",
                "joint_buckets": "1" if args.inference["backend"] == "cuda" else "0",
            }
            if any(config.get(key) != value for key, value in expected.items()):
                raise RuntimeError(f"engine configuration mismatch: {config}")
            verify_rule_profile(profile, config)
            self.reset(530000000 + index, 630000000 + index)
            warm = self.uci.command("jqdecide", "bestmove ", timeout=300)
            timing = fields(one(warm, "graphtiming ") or "")
            simulations = int(timing.get("simulations", 0))
            visits = sum(int(fields(row)["visits"]) for row in warm if row.startswith("rootstat "))
            verify_search_budget(vars(args), simulations, visits)
            trt_engine_files = []
            if args.inference["backend"] == "tensorrt":
                engine_dir = Path(cache) / "epoch03_b32"
                trt_engine_files = sorted(
                    str(path.relative_to(cache))
                    for path in engine_dir.rglob("*.engine")
                    if path.is_file() and path.stat().st_size > 0
                )
                if not trt_engine_files:
                    raise RuntimeError(
                        f"TensorRT initialized without creating an engine cache: {engine_dir}")
            self.startup_seconds = time.perf_counter() - started
            self.startup_record = {"name": self.name, "pid": self.uci.process.pid,
                "options": options, "inference": args.inference, "worker_cache": cache,
                "tensorrt_engine_files": trt_engine_files,
                "backend": self.backend, "config": config, "ruleprofile": profile,
                "startup_seconds": self.startup_seconds, "startup": startup + ready + config_lines,
                "warmup_decision": warm}
            if args.out.is_dir():
                atomic_json(args.out / f"worker_{index:02d}_startup.json", self.startup_record)
        except BaseException:
            self.close()
            raise

    def reset(self, seed: int, search_seed: int) -> None:
        self.uci.command(f"jqseed {seed}", "ok seed", timeout=30)
        self.uci.command(f"jqsearchseed {search_seed}", "ok searchseed", timeout=30)

    def position_record(self, gid: int, seed: int, search_seed: int,
                        expected_ply: int, args: argparse.Namespace,
                        move_rng: np.random.Generator) -> tuple[dict, str, int]:
        desired_budget = simulations_for_ply(vars(args), expected_ply)
        if desired_budget != self.active_budget:
            response = one(self.uci.command(f"jqbudget {desired_budget} 0", "budget ", timeout=30), "budget ")
            if response != f"budget ok sims={desired_budget} movetime_ms=0":
                raise RuntimeError(f"engine did not switch simulation budget: {response}")
            self.active_budget = desired_budget
        feature_lines = self.uci.command("jqfeaturesv2", "featuresv2 ", timeout=30)
        feature_line = one(feature_lines, "featuresv2 ") or ""
        feature_meta = fields(feature_line)
        side = int(feature_meta["side"])
        if int(feature_meta["ply"]) != expected_ply:
            raise RuntimeError(f"feature ply mismatch at {expected_ply}: {feature_line[:100]}")
        feature_hex = feature_meta["hex"]
        decode_compact_features(feature_hex)

        legal_lines = self.uci.command("jqlegal", "legal ", timeout=30)
        legal_line = one(legal_lines, "legal ") or ""
        legal_meta = fields(legal_line)
        if int(legal_meta["ply"]) != expected_ply or int(legal_meta["side"]) != side:
            raise RuntimeError(f"legal move state mismatch: {legal_line[:200]}")
        legal_moves = legal_meta.get("moves", "")
        legal_ids = [action_id(move, side) for move in legal_moves.split(",") if move]
        if len(legal_ids) != int(legal_meta["count"]) or len(set(legal_ids)) != len(legal_ids):
            raise RuntimeError(f"legal move list is incomplete or duplicated: {legal_line[:300]}")

        started = time.perf_counter()
        decision = self.uci.command("jqdecide", "bestmove ", timeout=300)
        seconds = time.perf_counter() - started
        best_line = one(decision, "bestmove ") or ""
        timing_line = one(decision, "graphtiming ") or ""
        root_value_line = one(decision, "rootvalue ") or ""
        if not best_line or not timing_line or not root_value_line:
            raise RuntimeError(f"search omitted training diagnostics: {decision[-12:]}")
        best = best_line.split()[1]
        best_id = action_id(best, side)
        if best_id not in legal_ids:
            raise RuntimeError(f"search selected non-legal action {best}")
        timing = fields(timing_line)
        simulations = int(timing.get("simulations", -1))
        root_visits = {}
        for line in decision:
            if not line.startswith("rootstat "):
                continue
            values = fields(line)
            move = values["move"]
            visits = int(values["visits"])
            if visits <= 0:
                continue
            action = action_id(move, side)
            if action not in legal_ids:
                raise RuntimeError(f"root visit action {move} is absent from legal set")
            root_visits[action] = visits
        visit_sum = sum(root_visits.values())
        verify_search_budget(vars(args), simulations, visit_sum, expected_ply)
        recent_line = one(decision, "rootrecent ")
        recent = json.loads(recent_line[len("rootrecent "):]) if recent_line else None
        if recent is not None:
            completed = recent["verify_candidate"] + recent["verify_incumbent"]
            if (completed != recent["issued"] or not 0 <= completed <= 128
                    or recent["normal_n"] + completed != simulations):
                raise RuntimeError("root-recent verification work does not match real visits")
            if recent["override"]:
                internal = recent["candidate"]
                external = internal[0] + str(9 - int(internal[1])) + internal[2] + str(9 - int(internal[3]))
                if (recent["mode"] != "apply" or not recent["passed"] or external != best
                        or recent["verify_candidate"] != recent["verify_incumbent"]
                        or recent["verify_candidate"] < 32 or recent["checkpoints"] < 2
                        or recent["final_gap"] < .01):
                    raise RuntimeError("root-recent recommendation lacks its paired verification")
        root_value = float(root_value_line.split()[1])
        if not math.isfinite(root_value) or not -1.00001 <= root_value <= 1.00001:
            raise RuntimeError(f"invalid root value: {root_value}")

        move_temperature = (args.move_temperature
                           if expected_ply < args.temperature_plies else 0.0)
        if move_temperature > 0:
            aligned_visits = [root_visits.get(action, 0) for action in legal_ids]
            chosen_id, sampling_probability = sample_root_visit_action(
                legal_ids, aligned_visits, move_temperature, move_rng)
            legal_move_by_id = dict(zip(legal_ids, legal_moves.split(",")))
            chosen_move = legal_move_by_id[chosen_id]
            move_selection = "visit_temperature"
        else:
            chosen_id, chosen_move = best_id, best
            sampling_probability = None
            move_selection = ("root_recent_verified" if recent and recent["override"]
                              else "search_argmax")

        record = {
            "gid": gid, "seed": seed, "search_seed": search_seed,
            "ply": expected_ply, "side": side, "features_hex": feature_hex,
            "legal_actions": legal_ids,
            "visit_counts": [root_visits.get(action, 0) for action in legal_ids],
            "chosen_action": chosen_id, "search_best_action": best_id,
            "move_selection": move_selection,
            "move_temperature": move_temperature,
            "move_sampling_probability": sampling_probability,
            "root_value": root_value,
            "simulations": simulations, "root_visit_total": visit_sum,
            "movetime_ms": args.movetime_ms,
            "root_entropy": -sum(
                (count / visit_sum) * math.log(count / visit_sum)
                for count in root_visits.values() if count > 0
            ),
            "decision_seconds": seconds,
        }
        if recent is not None:
            # Keep the actual visit target; never relabel N to justify bestmove.
            record["root_recent"] = recent
            record["root_recent_coordinate_system"] = "internal_rank0_top"
        stat = fields(one(decision, "stats ") or "")
        if getattr(args, 'record_action_q', False):
            label_identity = dict(args.label_identity,
                search_settings=dict(self.startup_record['config'],
                    sims=str(desired_budget), movetime_ms=str(args.movetime_ms),
                    graph_transposition_stop='0'),
                inference_backend=args.inference['backend'])
            record.update(action_q_record(decision, legal_ids, side, feature_hex,
                simulations, search_seed, label_identity))
        if stat:
            record["nn_evals"] = int(stat["nn_evals"])
            record["nn_us"] = int(stat["nn_us"])
        apply_lines = self.uci.command(f"jqapply {chosen_move}", "apply ", timeout=30)
        apply_line = one(apply_lines, "apply ") or ""
        if not apply_line.startswith("apply ok ") or f"ply={expected_ply + 1}" not in apply_line.split():
            raise RuntimeError(f"referee rejected {chosen_move}: {apply_line}")
        result = int(fields(apply_line).get("res", -1))
        return record, chosen_move, result

    def play_game(self, gid: int, args: argparse.Namespace,
                  stop: threading.Event) -> dict | None:
        seed = args.seed_base + 7919 * gid
        search_seed = seed + 100_000_000
        move_rng = np.random.default_rng(seed ^ 0xD1B54A32D192ED03)
        self.reset(seed, search_seed)
        positions = []
        moves = []
        result = 0
        started = time.perf_counter()
        for ply in game_plies(args.move_limit_plies):
            if stop_requested(args, stop):
                return None
            record, move, result = self.position_record(
                gid, seed, search_seed, ply, args, move_rng
            )
            positions.append(record)
            moves.append(move)
            if result != 0:
                break
        if result not in (1, 2, 3):
            raise RuntimeError(f"game {gid} did not reach a terminal result")
        for row in positions:
            if result == 3:
                row["outcome"] = 1
            else:
                won = (result == 1 and row["side"] == 0) or (result == 2 and row["side"] == 1)
                row["outcome"] = 2 if won else 0
        return {
            "type": "game", "gid": gid, "seed": seed,
            "search_seed": search_seed, "result": result,
            "plies": len(moves), "moves": moves,
            "positions": positions, "seconds": time.perf_counter() - started,
        }

    def close(self) -> None:
        if getattr(self, "uci", None):
            self.uci.close()


def write_game(path: Path, game: dict) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as stream:
            header = {key: value for key, value in game.items() if key != "positions"}
            stream.write((json.dumps(header, separators=(",", ":")) + "\n").encode())
            for row in game["positions"]:
                stream.write((json.dumps(row, separators=(",", ":")) + "\n").encode())
    os.replace(temp, path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--engine", type=Path, default=DEFAULT_BUNDLE / "jieqi_root_policy.exe")
    parser.add_argument("--model", type=Path, default=DEFAULT_BUNDLE / "cnn128x6_lambda07_policy.onnx")
    parser.add_argument("--rulespec", type=Path, default=DEFAULT_BUNDLE / "rulespec.yaml")
    parser.add_argument("--games", type=int, default=100)
    parser.add_argument("--opening-budget-plies", type=int, default=0)
    parser.add_argument("--opening-simulations", type=int, default=2048)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--cloud-workers", action="store_true",
                        help="explicit Linux cloud-package worker limit of 10; local limit stays 4")
    parser.add_argument("--simulation-limit-mode", choices=("safety", "cap"), default="safety",
                        help="cap allows a timed search to complete at the simulation limit")
    parser.add_argument("--simulations", type=int, default=None,
                        help="fixed count with --movetime-ms 0; otherwise a safety ceiling (default 10000000)")
    parser.add_argument("--movetime-ms", type=int, default=1000,
                        help="per-move budget; 0 selects fixed simulations")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--gpu-backend", choices=("tensorrt", "cuda"), default="tensorrt")
    parser.add_argument("--trt-cache-root", type=Path,
                        help="writable cache outside baselines; workers get separate subdirectories")
    parser.add_argument("--move-limit-plies", type=int, default=0,
                        help="optional collection guard; default plays to the referee's verdict")
    parser.add_argument("--seed-base", type=int, default=None,
                        help="reproducible base seed; omitted means a fresh random seed per run")
    parser.add_argument("--root-policy-temperature", "--root-temperature",
                        dest="root_policy_temperature", type=float, default=0.0,
                        help="temperature for the root policy prior; 0 inherits the regular policy temperature")
    parser.add_argument("--move-temperature", type=float, default=1.0,
                        help="sample root visits with N^(1/tau) during the opening; 0 is greedy")
    parser.add_argument("--temperature-plies", type=int, default=8,
                        help="number of initial half-moves using --move-temperature")
    parser.add_argument(
        "--stop-at", type=str, default=None,
        help="stop at an ISO-8601 timestamp with timezone; incomplete games are discarded",
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument('--record-action-q', action='store_true',
                        help='save actor-relative root Q and provenance; opt-in only')
    stop_group = parser.add_mutually_exclusive_group()
    stop_group.add_argument('--no-graph-transposition-stop', dest='no_graph_transposition_stop', action='store_true',
                           help='disable shared-value catch-up stops (live default)')
    stop_group.add_argument('--graph-transposition-stop', dest='no_graph_transposition_stop', action='store_false',
                           help='explicit historical catch-up comparison / resume only')
    parser.set_defaults(no_graph_transposition_stop=True)
    args = parser.parse_args()
    if args.record_action_q and not args.no_graph_transposition_stop:
        parser.error('--record-action-q requires --no-graph-transposition-stop')
    if args.opening_budget_plies < 0 or args.opening_simulations < 1 or (args.opening_budget_plies > 0 and args.movetime_ms != 0):
        parser.error("opening simulation schedule requires nonnegative plies, positive simulations and movetime-ms=0")
    if args.simulations is None:
        args.simulations = 10000000 if args.movetime_ms > 0 else 941
    if (args.games < 1 or args.workers < 1 or args.simulations < 1
            or args.movetime_ms < 0 or args.temperature_plies < 0
            or not math.isfinite(args.root_policy_temperature)
            or args.root_policy_temperature < 0
            or not math.isfinite(args.move_temperature)
            or args.move_temperature < 0):
        parser.error("game, worker, simulation, and temperature arguments are invalid")
    try:
        verify_worker_count(args.workers, args.cloud_workers)
    except ValueError as exc:
        parser.error(str(exc))
    args.stop_at_epoch = None
    if args.stop_at is not None:
        try:
            deadline = datetime.fromisoformat(args.stop_at)
        except ValueError as exc:
            parser.error(f"invalid --stop-at timestamp: {exc}")
        if deadline.tzinfo is None:
            parser.error("--stop-at must include a timezone offset")
        args.stop_at_epoch = deadline.timestamp()
    for path in (args.engine, args.model, args.rulespec):
        if not path.is_file():
            parser.error(f"missing input: {path}")
    try:
        args.out = writable_outside_baselines(args.out)
        args.inference = inference_settings(args)
    except ValueError as exc:
        parser.error(str(exc))
    saved_plan = None
    if args.resume:
        if not args.out.is_dir() or not (args.out / "plan.json").is_file():
            parser.error("--resume requires an existing output directory with plan.json")
        saved_plan = json.loads((args.out / "plan.json").read_text(encoding="utf-8"))
        if args.seed_base is None:
            args.seed_base = saved_plan.get("seed_base")
        if args.seed_base is None:
            parser.error("resume plan is missing seed_base; pass the original --seed-base")
    elif args.seed_base is None:
        max_seed_base = (1 << 64) - 1 - 100_000_000 - 7919 * (args.games - 1)
        if max_seed_base < 0:
            parser.error("game count leaves no valid 64-bit seed range")
        args.seed_base = secrets.randbelow(max_seed_base + 1)
    max_game_seed = args.seed_base + 7919 * (args.games - 1)
    if (args.seed_base < 0 or max_game_seed + 100_000_000 >= 1 << 64):
        parser.error("seed range overflows the engine's unsigned 64-bit seed")

    hashes = {
        "engine_sha256": digest(args.engine), "model_sha256": digest(args.model),
        "rulespec_sha256": digest(args.rulespec),
    }
    args.label_identity = hashes
    plan = {
        "schema": "jieqi_graph_selfplay_v1", "games": args.games,
        "workers": args.workers, "simulations": args.simulations,
        "opening_budget_plies": args.opening_budget_plies, "opening_simulations": args.opening_simulations,
        "device": args.device,
        "movetime_ms": args.movetime_ms,
        "budget_mode": ("movetime_or_simulations" if args.movetime_ms > 0
                        and args.simulation_limit_mode == "cap" else
                        "movetime" if args.movetime_ms > 0 else "fixed_simulations"),
        "simulation_limit_mode": args.simulation_limit_mode,
        "simulation_cap": args.simulations if args.simulation_limit_mode == "cap" else None,
        "cloud_workers": args.cloud_workers,
        "simulation_ceiling": (args.simulations if args.movetime_ms > 0
                               and args.simulation_limit_mode == "safety" else None),
        "fixed_simulations": args.simulations if args.movetime_ms == 0 else None,
        "inference": args.inference,
        "worlds": 1, "graph_depth": 16, "batch_rounds": 32,
        "graph_recursive_q": True,
        'record_action_q': args.record_action_q,
        'graph_transposition_stop': not args.no_graph_transposition_stop,
        "root_policy_temperature": args.root_policy_temperature,
        "move_temperature": args.move_temperature,
        "temperature_plies": args.temperature_plies,
        "move_sampling": "root_visit_count_power_law",
        "stop_at": args.stop_at,
        "move_limit_plies": args.move_limit_plies, "seed_base": args.seed_base,
        "engine": str(args.engine.resolve()), "model": str(args.model.resolve()),
        "rulespec": str(args.rulespec.resolve()), **hashes,
        "feature_encoding": "180-byte-pack16-lsb-first + 20 little-endian float32 globals",
        "policy_target": "root decision-edge visit counts over complete legal set",
        "value_target": "terminal WDL plus selected-root-action value in side-to-move perspective",
        "production_files_modified": False,
    }
    if args.resume:
        saved = saved_plan
        if saved.get('record_action_q', False) != args.record_action_q or saved.get('graph_transposition_stop', True) != (not args.no_graph_transposition_stop):
            parser.error('resume identity changed for action Q / transposition stops')
        if saved.get("opening_budget_plies", 0) != args.opening_budget_plies or (args.opening_budget_plies and saved.get("opening_simulations") != args.opening_simulations):
            parser.error("resume identity changed for opening simulation schedule")
        if saved.get("simulation_limit_mode", "safety") != args.simulation_limit_mode:
            parser.error("resume identity changed for simulation_limit_mode")
        if saved.get("cloud_workers", False) != args.cloud_workers:
            parser.error("resume identity changed for cloud_workers")
        for key in ("schema", "games", "simulations", "seed_base", "device", "engine_sha256",
                    "model_sha256", "rulespec_sha256", "root_policy_temperature",
                    "move_temperature", "temperature_plies", "stop_at"):
            if saved.get(key) != plan.get(key):
                parser.error(f"resume identity changed for {key}")
        if int(saved.get("movetime_ms", 0)) != args.movetime_ms:
            parser.error("resume identity changed for movetime_ms")
        old_backend = saved.get("inference", {}).get("backend", saved["device"])
        if old_backend != args.inference["backend"]:
            parser.error("resume identity changed for inference backend")
        if "inference" in saved and saved["inference"] != args.inference:
            parser.error("resume identity changed for inference configuration")
    else:
        if args.out.exists():
            parser.error(f"output directory already exists: {args.out}")
        args.out.mkdir(parents=True)
        atomic_json(args.out / "plan.json", plan)

    completed = set()
    for path in args.out.glob("game_*.jsonl.gz"):
        try:
            with gzip.open(path, "rt", encoding="utf-8") as stream:
                header = json.loads(stream.readline())
            gid = int(header["gid"])
            if path.name != f"game_{gid:06d}.jsonl.gz":
                raise ValueError("file name does not match game id")
            if header.get("result") not in (1, 2, 3) or header.get("plies", 0) < 1:
                raise ValueError("game shard is not terminal")
            completed.add(gid)
        except Exception as exc:
            parser.error(f"invalid completed game shard {path}: {exc}")
    if any(gid < 0 or gid >= args.games for gid in completed):
        parser.error("completed shard id exceeds requested game count")
    if args.resume and len(completed) == args.games:
        print(json.dumps({"state": "ALREADY_COMPLETE", "games": len(completed),
                          "out": str(args.out)}), flush=True)
        return 0

    work = queue.Queue()
    completed_before_run = sorted(completed)
    for gid in range(args.games):
        if gid not in completed:
            work.put(gid)
    lock = threading.Lock()
    failures = []
    stop = threading.Event()
    started = time.time()
    collection_started = None
    engines = []

    def status(state: str) -> None:
        with lock:
            atomic_json(args.out / "status.json", {
                "state": state, "completed": len(completed), "target": args.games,
                "completed_before_run": completed_before_run,
                "workers": args.workers, "device": args.device, "failures": failures,
                "stop_at": args.stop_at,
                "elapsed_seconds": time.time() - started,
                "engine_sha256": hashes["engine_sha256"],
                "model_sha256": hashes["model_sha256"],
            })

    status("STARTING")

    def worker(index: int, engine: GraphEngine) -> None:
        try:
            while not stop_requested(args, stop):
                try:
                    gid = work.get_nowait()
                except queue.Empty:
                    return
                try:
                    game = engine.play_game(gid, args, stop)
                    if game is None:
                        stop.set()
                        return
                    write_game(args.out / f"game_{gid:06d}.jsonl.gz", game)
                    with lock:
                        completed.add(gid)
                        atomic_json(args.out / "status.json", {
                            "state": "RUNNING", "completed": len(completed),
                            "completed_before_run": completed_before_run,
                            "target": args.games, "workers": args.workers,
                            "device": args.device,
                            "stop_at": args.stop_at,
                            "failures": failures, "last_game": {
                                "gid": gid, "plies": game["plies"],
                                "result": game["result"], "seconds": game["seconds"],
                            }, "elapsed_seconds": time.time() - started,
                            "engine_sha256": hashes["engine_sha256"],
                            "model_sha256": hashes["model_sha256"],
                        })
                except BaseException as exc:
                    with lock:
                        failures.append({"gid": gid, "worker": index,
                                         "error": f"{type(exc).__name__}: {exc}"})
                        atomic_json(args.out / "status.json", {
                            "state": "FAILED", "completed": len(completed),
                            "completed_before_run": completed_before_run,
                            "target": args.games, "workers": args.workers,
                            "failures": failures, "elapsed_seconds": time.time() - started,
                        })
                    stop.set()
                    return
        finally:
            engine.close()

    try:
        # Persistent sessions are initialized serially, before throughput timing.
        for index in range(min(args.workers, work.qsize())):
            if stop_requested(args):
                break
            engines.append(GraphEngine(index, args))
            print(json.dumps({"event": "worker_ready", "worker": index,
                  "backend": engines[-1].backend,
                  "startup_seconds": engines[-1].startup_seconds}), flush=True)
        collection_started = time.time()
        status("RUNNING")
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(worker, i, engine) for i, engine in enumerate(engines)]
            for future in futures:
                future.result()
    except BaseException as exc:
        failures.append({"error": f"{type(exc).__name__}: {exc}"})
    finally:
        for engine in engines:
            engine.close()

    if failures:
        final_state = "INCOMPLETE"
    elif len(completed) == args.games:
        final_state = "COMPLETE"
    elif args.stop_at_epoch is not None and time.time() >= args.stop_at_epoch:
        final_state = "STOPPED_AT_DEADLINE"
    else:
        final_state = "INCOMPLETE"
    summary = {
        "state": final_state, "games": len(completed), "target_games": args.games,
        "completed_before_run": completed_before_run,
        "workers": args.workers, "device": args.device, "stop_at": args.stop_at,
        "failures": failures, "elapsed_seconds": time.time() - started,
        "movetime_ms": args.movetime_ms, "inference": args.inference,
        "budget_mode": plan["budget_mode"],
        "simulation_limit_mode": args.simulation_limit_mode,
        "simulation_cap": plan["simulation_cap"],
        "startup_seconds": (collection_started or time.time()) - started,
        "collection_seconds": time.time() - collection_started if collection_started else 0.0,
        **hashes,
    }
    atomic_json(args.out / "summary.json", summary)
    atomic_json(args.out / "status.json", summary)
    print(json.dumps(summary, indent=2), flush=True)
    return 0 if final_state == "COMPLETE" else 1


if __name__ == "__main__":
    raise SystemExit(main())
