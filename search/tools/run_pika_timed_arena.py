"""Paired PikaJieQi arena with actual one-second deadlines on both engines."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import gzip
import json
import os
from pathlib import Path
import queue
import subprocess
import threading
import time

from graph_runtime import UciProcess
from rule_runtime import verify_rule_profile
from run_pika_graph_arena import (ArenaError, ArenaWorker, Progress, ROOT, UCI_MOVE,
                                 fields, one_line, sha256, summarize, write_json)

PRODUCTION = ROOT / "search/production_v2_20261114"
PIKA = ROOT / "search/pikafish-jieqi-bcc83f88/src/PikaJieQi.exe"
PIKA_COMMIT = "bcc83f88ee18760e60903d1a3aaa61ef6f70f2c9"
PIKA_SHA = "28cca63405a7ea069359c19dd1a9885851ccf2e0b6543a12ea8ca61a27586452"


def utc():
    return datetime.now(timezone.utc).isoformat()


class TimedWorker(ArenaWorker):
    def __init__(self, index, config, gate, progress):
        self.out = config["out"]
        self.current_game = None
        self.current_moves = []
        self.raw_log = gzip.open(self.out / f"worker_{index}_decisions.log.gz", "at", encoding="utf-8")
        try:
            super().__init__(index, config, gate, progress)
        except BaseException:
            self.close()
            raise

    def _start_search(self):
        cfg = self.config
        args = ["--model", cfg["model"], "--rulespec", cfg["rulespec"], "--network-v2",
                "--graph-chance", "--worlds", "1", "--sims", "10000000", "--movetime", "1000",
                "--graph-depth", "16", "--batch-rounds", "32", "--graph-recursive-q", "--no-graph-transposition-stop",
                "--tensorrt-fixed-batch", "32", "--ort-io-binding", "--warmup-joint-batches"]
        env = os.environ.copy()
        env.pop("JIEQI_ORT_PROFILE_PREFIX", None)
        env["PATH"] = os.pathsep.join([str(PRODUCTION), r"D:\JieqiTensorRT_ort1202\runtime\tensorrt_libs",
                                     r"D:\cuda_dll", env.get("PATH", "")])
        cache_root = cfg.get("trt_cache_root", PRODUCTION / "tensorrt_cache")
        cache_name = cfg.get("trt_cache_name", "epoch03_b32")
        (cache_root / cache_name).mkdir(parents=True, exist_ok=True)
        env["JIEQI_TRT_ENGINE_CACHE_PATH"] = str(cache_root / cache_name)
        env["JIEQI_TRT_TIMING_CACHE_PATH"] = str(cache_root / "timing.cache")
        self.search = UciProcess(cfg["search_exe"], args, cwd=ROOT, env=env, name=f"timed-search-{self.index}")
        lines = self.search.command("isready", "readyok", timeout=240)
        self.backend = one_line(lines, "[jieqi_uci] cuda_ep=")
        if not self.backend or any(fields(self.backend).get(k) != v for k, v in
                {"tensorrt_ep": "1", "trt_fixed_batch": "32", "io_binding": "1"}.items()):
            raise ArenaError("wrong timed production backend")
        lines += self.search.command("jqconfig", "config ")
        self.effective_config = fields(one_line(lines, "config "))
        self.rule_profile = fields(one_line(lines, "ruleprofile "))
        expected = {"worlds": "1", "sims": "10000000", "graph_chance": "1", "graph_depth": "16",
                    "network_v2": "1", "graph_recursive_q": "1", "batch_rounds": "32",
                    "truth_only": "0"}
        if any(self.effective_config.get(k) != v for k, v in expected.items()):
            raise ArenaError("wrong timed search configuration")
        verify_rule_profile(self.rule_profile, self.effective_config)
        write_json(self.out / f"worker_{self.index}_startup.json", {
            "utc": utc(), "args": list(map(str, args)), "startup": lines,
            "effective_config": self.effective_config, "movetime_ms": 1000})
        self.search.command(f"jqseed {530000000 + self.index}", "ok seed")
        self._search_move()

    def _start_pika(self):
        super()._start_pika()
        # This pinned Mistboard jieqi executable retains the Chinese upstream
        # UCI name. Its executable hash and source commit establish identity.
        if self.pika_id != "id name 皮卡鱼 2026-11-13":
            raise ArenaError("opponent UCI name differs from the pinned jieqi build")

    def _reset_game(self, seed):
        super()._reset_game(seed)
        self.truth.command(f"jqseed {seed}", "ok seed")
        self.current_moves = []

    def _search_move(self):
        with self.gpu_gate:
            begin = time.perf_counter()
            lines = self.search.command("jqdecide", "bestmove ", timeout=60)
            elapsed = time.perf_counter() - begin
        self.raw_log.write(json.dumps({"utc": utc(), "game": self.current_game, "ply": len(self.current_moves),
                                      "actor": "search", "seconds": elapsed}) + "\n" + "\n".join(lines) + "\n")
        self.raw_log.flush()
        best, timing, stats = (one_line(lines, prefix) for prefix in ["bestmove ", "graphtiming ", "stats "])
        if not best or not UCI_MOVE.fullmatch(best.split()[1]) or not timing or not stats:
            raise ArenaError("invalid timed search response")
        graph, stat = fields(timing), fields(stats)
        sims = int(graph["simulations"])
        if not 0 < sims < 10000000:
            raise ArenaError("timed search reached the simulation ceiling or did no work")
        if int(graph["node_visit_leaves"]) + int(graph["transposition_reused_leaves"]) != sims:
            raise ArenaError("search leaf accounting failed")
        if graph["transposition_reused_leaves"] != graph["transposition_stops"]:
            raise ArenaError("catch-up accounting failed")
        roots = [fields(line) for line in lines if line.startswith("rootstat ")]
        if sum(int(row["visits"]) for row in roots) != sims:
            raise ArenaError("root visits do not match simulations")
        roots.sort(key=lambda row: (-int(row["visits"]), -float(row["score"])))
        return best.split()[1], {"decision_seconds": elapsed, "movetime_ms": 1000, "simulations": sims,
            "nn_evals": int(stat["nn_evals"]), "nn_us": int(stat["nn_us"]),
            "node_visit_leaves": int(graph["node_visit_leaves"]),
            "transposition_stops": int(graph["transposition_stops"]),
            "top_root": roots[:5]}

    def _pika_move(self, side):
        legal_line = one_line(self.search.command("jqlegal", "legal "), "legal ")
        legal = fields(legal_line)["moves"].split(",") if legal_line else []
        if not legal or not all(UCI_MOVE.fullmatch(move) for move in legal):
            raise ArenaError("missing local-rule legal root moves")
        line = one_line(self.search.command(f"jqteacherfen {side}", "teacherfen "), "teacherfen ")
        if not line:
            raise ArenaError("missing observer-view FEN")
        fen = line[len("teacherfen "):]
        parts = fen.split()
        if len(parts) != 5 or parts[1] != ("w" if side == "red" else "b"):
            raise ArenaError("invalid Pika observer-view FEN")
        self.pika.send("position fen " + fen)
        begin = time.perf_counter()
        # The FEN snapshot omits repetition history. Give the opponent the same
        # legal root choices as our search; this conveys public rule legality.
        command = "go movetime 1000 searchmoves " + " ".join(legal)
        lines = self.pika.command(command, "bestmove ", timeout=30)
        elapsed = time.perf_counter() - begin
        self.raw_log.write(json.dumps({"utc": utc(), "game": self.current_game, "ply": len(self.current_moves),
            "actor": "pika", "seconds": elapsed, "fen": fen, "command": command}) + "\n" + "\n".join(lines) + "\n")
        self.raw_log.flush()
        best = one_line(lines, "bestmove ")
        if not best or len(best.split()) < 2 or not UCI_MOVE.fullmatch(best.split()[1]):
            raise ArenaError("invalid Pika response")
        if best.split()[1] not in legal:
            raise ArenaError("Pika ignored the supplied local legal root choices")
        info = next((line for line in reversed(lines) if line.startswith("info depth ")), None)
        return best.split()[1], {"decision_seconds": elapsed, "movetime_ms": 1000, "fen": fen,
                                "legal_searchmoves": legal, "last_info": info}

    def _apply(self, move, ply):
        result = super()._apply(move, ply)
        reply = self.truth.command("jqapply " + move, "apply ")[-1]
        if not reply.startswith("apply ok ") or fields(reply).get("ply") != str(ply + 1):
            raise ArenaError("independent CPU referee rejected live move")
        truth_result = int(self.truth.command("jqresult", "result ")[-1].split()[1])
        if truth_result != result:
            raise ArenaError("live terminal result differs from CPU referee")
        self.current_moves.append(move)
        write_json(self.out / f"worker_{self.index}_progress.json", {"utc": utc(), "state": "PLAYING",
            "game_id": self.current_game, "plies": len(self.current_moves), "last_move": move, "result": result,
            "moves": self.current_moves})
        return result

    def play_game(self, deal, our_red):
        self.current_game = 2 * deal + int(not our_red)
        return super().play_game(deal, our_red)

    def close(self):
        super().close()
        if hasattr(self, "raw_log") and not self.raw_log.closed:
            self.raw_log.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--deals", type=int, default=50)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed-base", type=int, default=419180000)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--model", type=Path, help="Independent candidate ONNX; production files are not replaced")
    parser.add_argument("--model-sha256", help="Required exact SHA256 when --model is supplied")
    parser.add_argument("--network-label", help="Recorded identity of an explicit candidate")
    parser.add_argument("--trt-cache-root", type=Path, help="Independent writable runtime cache")
    args = parser.parse_args()
    if args.deals < 1 or not 1 <= args.workers <= 4:
        parser.error("positive deals and 1..4 local workers required")
    if bool(args.model) != bool(args.model_sha256):
        parser.error("--model and --model-sha256 must be supplied together")
    search = PRODUCTION / "jieqi_root_policy.exe"
    model = args.model.resolve() if args.model else PRODUCTION / "cnn128x6_lambda07_policy.onnx"
    rules = PRODUCTION / "rulespec.yaml"
    hashes = {"search_exe": sha256(search), "model": sha256(model), "rulespec": sha256(rules), "pika_exe": sha256(PIKA)}
    profile = json.loads((PRODUCTION / "profile.json").read_text(encoding="utf-8"))
    expected_model = args.model_sha256.lower() if args.model else profile["network"]["sha256"]
    if hashes["search_exe"] != profile["search"]["sha256"] or hashes["model"] != expected_model or hashes["pika_exe"] != PIKA_SHA:
        raise ArenaError("engine or model differs from pinned match identity")
    commit = subprocess.check_output(["git", "-C", str(PIKA.parents[1]), "rev-parse", "HEAD"], text=True).strip()
    if commit != PIKA_COMMIT:
        raise ArenaError("wrong opponent source commit")
    paths = {"search_exe": search, "model": model, "rulespec": rules, "pika_exe": PIKA}
    if profile["rulespec"]["sha256"] != hashes["rulespec"]:
        raise ArenaError("production profile does not match tested files")
    out = args.out.resolve()
    cache_root = args.trt_cache_root.resolve() if args.trt_cache_root else out / "tensorrt_cache"
    # Explicit checkpoints get their own cache. Historical default invocations
    # retain the previous engine-cache identity for resumability.
    cache_config = {"trt_cache_root": cache_root, "trt_cache_name": hashes["model"] + "_b32"}
    plan = {"protocol": "graph_chance_vs_mistboard_pikajieqi_actual_movetime_legal_roots_v2",
        "target_games": 2 * args.deals, "deals": args.deals, "workers": args.workers,
        "seed_base": args.seed_base, "paired_colors": True, "search_movetime_ms": 1000,
        "pika_movetime_ms": 1000, "simulation_ceiling": 10000000, "fixed_simulations": None,
        "network": args.network_label or model.stem, "hashes": hashes,
        "paths": {k: str(v) for k, v in paths.items()}, "pika_source_commit": commit,
        "pika_source_repository": "https://github.com/brianhliou/pikafish-jieqi-wasm",
        "pika_source_branch": "jieqi_old-mistboard", "pika_threads": 1, "pika_hash_mb": 16,
        "pika_ponder": False, "worlds": 1, "graph_depth": 16, "batch_rounds": 32,
        "pika_root_searchmoves": "all current local-rule legal moves on every opponent turn",
        "graph_prepare_threads": 8, "inference": "TensorRT FP16 + CUDA Graph + fixed batch32",
        "simultaneous_searches": args.workers, "live_cpu_referee": True, "terminal_replay_required": True,
        "limitations": ["Pika receives observer-view FEN snapshots, without synchronized complete repetition history.",
            "Scoring uses the production rulespec identified by its recorded hash.",
            "Deadline checks occur between batches; final batch and cleanup can exceed nominal one second.",
            "Parallel games share CPU/GPU resources; fixed-time simulation counts are recorded per decision."]}
    if args.model:
        plan["candidate_runtime_cache"] = str(cache_root / cache_config["trt_cache_name"])
    existing = []
    if args.resume:
        if json.loads((out / "plan.json").read_text(encoding="utf-8")) != plan:
            raise ArenaError("resume match identity differs")
        for path in sorted(out.glob("game_???.json")):
            row = json.loads(path.read_text(encoding="utf-8"))
            if not row.get("replay", {}).get("passed"):
                raise ArenaError("cannot score a game without replay")
            existing.append(row)
    else:
        out.mkdir(parents=True, exist_ok=False)
        write_json(out / "plan.json", plan)
    progress = Progress(out, 2 * args.deals, existing)
    done = {row["game_id"] for row in existing}
    deals = queue.Queue()
    for deal in range(args.deals):
        if 2 * deal not in done or 2 * deal + 1 not in done:
            deals.put(deal)
    cfg = {**paths, **cache_config, "out": out, "simulations": 10000000, "pika_movetime_ms": 1000,
           "seed_base": args.seed_base, "move_limit_plies": 0, "network_v2": True}
    workers, failures = [], []
    gate = threading.Semaphore(args.workers)
    stop = threading.Event()
    write_json(out / "run.json", {"utc": utc(), "pid": os.getpid(), "resume": args.resume})

    def loop(worker):
        while not stop.is_set():
            try:
                deal = deals.get_nowait()
            except queue.Empty:
                return
            try:
                for our_red in (True, False):
                    game_id = 2 * deal + int(not our_red)
                    if game_id in done:
                        continue
                    if stop.is_set():
                        return
                    row = worker.play_game(deal, our_red)
                    write_json(out / f"game_{game_id:03d}.json", row)
                    progress.complete(row)
                deals.task_done()
            except BaseException as exc:
                failure = {"utc": utc(), "worker": worker.index, "deal": deal,
                           "game_id": worker.current_game, "moves": worker.current_moves,
                           "error": repr(exc), "scored": False}
                failures.append(failure)
                write_json(out / f"failure_{worker.current_game:03d}.json", failure)
                progress.failed(exc)
                stop.set()

    try:
        for index in range(args.workers):
            workers.append(TimedWorker(index, cfg, gate, progress))
        smokes = workers[0].smoke()
        write_json(out / "smoke.json", {"passed": True, "utc": utc(), "pika_id": workers[0].pika_id,
                                       "both_movetime_ms": 1000, "records": smokes})
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(loop, worker) for worker in workers]
            for future in futures:
                future.result()
    except BaseException as exc:
        stop.set()
        failures.append({"utc": utc(), "setup_or_run_error": repr(exc)})
        progress.failed(exc)
        write_json(out / "failure_setup.json", failures[-1])
    finally:
        for worker in workers:
            worker.close()
    rows = progress.finish("FAILED" if failures else "COMPLETE")
    summary = summarize(rows, 2 * args.deals)
    files_unchanged = all(sha256(paths[key]) == value for key, value in hashes.items())
    summary.update({"utc": utc(), "target_games": 2 * args.deals, "failures": failures,
                    "files_unchanged": files_unchanged, "all_replayed": all(row["replay"]["passed"] for row in rows),
                    "complete": len(rows) == 2 * args.deals and not failures and files_unchanged,
                    "search_movetime_ms": 1000, "pika_movetime_ms": 1000, "workers": args.workers})
    write_json(out / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    if not summary["complete"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
