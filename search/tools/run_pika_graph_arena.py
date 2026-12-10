import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import queue
import re
import shutil
import statistics
import sys
import threading
import time
from pathlib import Path

from graph_runtime import UciProcess
from rule_runtime import game_plies, verify_rule_profile


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SEARCH = ROOT / "search/graph_calibration_build/jieqi_root_policy.exe"
DEFAULT_PIKA = ROOT / "search/pikafish-jieqi-bcc83f88/src/PikaJieQi.exe"
DEFAULT_MODEL = ROOT / "network_epoch4_52p625.onnx"
DEFAULT_RULES = ROOT / "search/rulespec.yaml"
DEFAULT_CALIBRATION = ROOT / "search/experiments/pika_graph_calibration_20261113/calibration.json"
UCI_MOVE = re.compile(r"[a-i][0-9][a-i][0-9]\Z")


class ArenaError(RuntimeError):
    pass


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def fields(line):
    return dict(token.split("=", 1) for token in line.split()[1:] if "=" in token)


def one_line(lines, prefix):
    return next((line for line in lines if line.startswith(prefix)), None)


def terminal_score(result, our_red):
    if result not in (1, 2, 3):
        raise ArenaError(f"cannot score nonterminal result {result}")
    return 0.5 if result == 3 else float((result == 1) == our_red)


class ArenaWorker:
    def __init__(self, index, config, gpu_gate, progress):
        self.index = index
        self.config = config
        self.gpu_gate = gpu_gate
        self.progress = progress
        self.search = None
        self.truth = None
        self.pika = None
        self.limit = config["move_limit_plies"]
        self._start_search()
        try:
            self._start_truth()
            self._start_pika()
        except BaseException:
            self.close()
            raise

    def _start_search(self):
        cfg = self.config
        args = [
            "--model", cfg["model"], "--rulespec", cfg["rulespec"],
            "--graph-chance", "--worlds", "1", "--sims", str(cfg["simulations"]),
            "--graph-depth", "16", "--batch-rounds", "32", "--seed", "1",
        ]
        if cfg.get("network_v2"):
            args.append("--network-v2")
        with self.gpu_gate:
            self.search = UciProcess(cfg["search_exe"], args, cwd=ROOT,
                                     name=f"graph-search-{self.index}")
            uci_lines = self.search.command("uci", "uciok", timeout=120)
            self.search.command("isready", "readyok", timeout=120)
            backend = next((line for line in [*self.search.tail, *uci_lines]
                            if "[jieqi_uci] cuda_ep=" in line), "")
            if "cuda_ep=1" not in backend:
                raise ArenaError(f"worker {self.index}: CUDA unavailable: {backend}")
            self.backend = backend
            config_lines = self.search.command("jqconfig", "config ", timeout=30)
            rule_line = one_line(config_lines, "ruleprofile ")
            config_line = one_line(config_lines, "config ")
            if not rule_line or not config_line:
                raise ArenaError(f"worker {self.index}: incomplete search contract")
            effective = fields(config_line)
            profile = fields(rule_line)
            expected = {
                "worlds": "1", "sims": str(cfg["simulations"]),
                "graph_chance": "1", "graph_depth": "16", "truth_only": "0",
            }
            if cfg.get("network_v2"):
                expected.update(network_v2="1", graph_recursive_q="1")
            if any(effective.get(key) != value for key, value in expected.items()):
                raise ArenaError(f"worker {self.index}: search configuration mismatch: {effective}")
            verify_rule_profile(profile, effective)
            self.effective_config = effective
            self.rule_profile = profile

            warm_seed = 500000000 + self.index
            self.search.command(f"jqseed {warm_seed}", "ok seed", timeout=30)
            self.search.command(f"jqsearchseed {warm_seed + 1}", "ok searchseed", timeout=30)
            warm = self.search.command("jqdecide", "bestmove ", timeout=60)
            timing = one_line(warm, "graphtiming ")
            bestmove = one_line(warm, "bestmove ")
            if not timing or int(fields(timing).get("simulations", -1)) != cfg["simulations"]:
                raise ArenaError(f"worker {self.index}: fixed-budget warmup mismatch")
            if not bestmove or not UCI_MOVE.fullmatch(bestmove.split()[1]):
                raise ArenaError(f"worker {self.index}: invalid warmup move: {bestmove}")
            self.warmup_seconds = 0.0

    def _start_truth(self):
        self.truth = UciProcess(
            self.config["search_exe"],
            ["--rulespec", self.config["rulespec"], "--truth-only", "--cpu", "--seed", "1"],
            cwd=ROOT, name=f"truth-referee-{self.index}",
        )
        self.truth.command("uci", "uciok", timeout=60)
        self.truth.command("isready", "readyok", timeout=60)
        contract = self.truth.command("jqconfig", "config ", timeout=30)
        config_line = one_line(contract, "config ")
        profile_line = one_line(contract, "ruleprofile ")
        if not config_line or not profile_line:
            raise ArenaError(f"worker {self.index}: referee contract missing")
        if fields(config_line).get("truth_only") != "1" or fields(profile_line).get("native_abj") != "0":
            raise ArenaError(f"worker {self.index}: referee is not the expected CPU rules engine")

    def _start_pika(self):
        self.pika = UciProcess(self.config["pika_exe"], cwd=ROOT,
                               name=f"pika-jieqi-{self.index}")
        uci_lines = self.pika.command("uci", "uciok", timeout=60)
        advertised = "\n".join(uci_lines)
        for option, value in (("Threads", "1"), ("Hash", "16"), ("Ponder", "false")):
            if f"option name {option} " not in advertised:
                raise ArenaError(f"Pika lacks expected UCI option {option}")
            self.pika.send(f"setoption name {option} value {value}")
        self.pika.command("isready", "readyok", timeout=60)
        self.pika_id = next((line for line in uci_lines if line.startswith("id name ")), "")
        if not self.pika_id:
            raise ArenaError("Pika did not identify itself over UCI")

    def _reset_game(self, seed):
        self.search.command(f"jqseed {seed}", "ok seed", timeout=30)
        self.search.command(f"jqsearchseed {seed}", "ok searchseed", timeout=30)
        self.pika.send("ucinewgame")
        self.pika.command("isready", "readyok", timeout=30)

    def _search_move(self):
        started = time.perf_counter()
        with self.gpu_gate:
            lines = self.search.command("jqdecide", "bestmove ", timeout=60)
        elapsed = time.perf_counter() - started
        best = one_line(lines, "bestmove ")
        timing = one_line(lines, "graphtiming ")
        stats = one_line(lines, "stats ")
        if not best or not UCI_MOVE.fullmatch(best.split()[1]):
            raise ArenaError(f"graph search returned an invalid move: {best}")
        if not timing or not stats:
            raise ArenaError("graph search omitted decision diagnostics")
        metrics = fields(timing)
        if int(metrics.get("simulations", -1)) != self.config["simulations"]:
            raise ArenaError(f"fixed simulation count changed: {metrics}")
        stat = fields(stats)
        roots = []
        for line in lines:
            if line.startswith("rootstat "):
                values = fields(line)
                roots.append({
                    "move": values["move"], "visits": int(values["visits"]),
                    "mean": float(values["mean"]), "score": float(values["score"]),
                })
        roots.sort(key=lambda item: (-item["visits"], -item["score"]))
        return best.split()[1], {
            "decision_seconds": elapsed,
            "simulations": int(metrics["simulations"]),
            "nn_evals": int(stat["nn_evals"]),
            "nn_us": int(stat["nn_us"]),
            "top_root": roots[:5],
        }

    def _pika_move(self, side):
        fen_lines = self.search.command(f"jqteacherfen {side}", "teacherfen ", timeout=30)
        line = one_line(fen_lines, "teacherfen ")
        if not line:
            raise ArenaError("search engine did not provide Pika viewer FEN")
        fen = line[len("teacherfen "):]
        parts = fen.split()
        if len(parts) != 5 or parts[1] != ("w" if side == "red" else "b"):
            raise ArenaError(f"invalid Pika FEN snapshot: {fen}")
        self.pika.send("position fen " + fen)
        started = time.perf_counter()
        lines = self.pika.command(
            f"go movetime {self.config['pika_movetime_ms']}", "bestmove ", timeout=30
        )
        elapsed = time.perf_counter() - started
        best = one_line(lines, "bestmove ")
        if not best or len(best.split()) < 2 or not UCI_MOVE.fullmatch(best.split()[1]):
            raise ArenaError(f"Pika returned an invalid move: {best}; fen={fen}")
        return best.split()[1], {"decision_seconds": elapsed, "fen": fen}

    def _apply(self, move, ply):
        lines = self.search.command("jqapply " + move, "apply ", timeout=30)
        reply = one_line(lines, "apply ")
        if not reply or not reply.startswith("apply ok ") or f"ply={ply + 1}" not in reply.split():
            raise ArenaError(f"referee rejected {move} at ply {ply}: {reply}")
        result_lines = self.search.command("jqresult", "result ", timeout=30)
        result_line = one_line(result_lines, "result ")
        if not result_line:
            raise ArenaError("referee omitted game result")
        result_fields = result_line.split()
        if int(result_fields[2].split("=", 1)[1]) != ply + 1:
            raise ArenaError("referee ply count changed unexpectedly")
        return int(result_fields[1])

    def _replay(self, seed, moves, expected_result):
        self.truth.command(f"jqseed {seed}", "ok seed", timeout=30)
        result = 0
        for ply, move in enumerate(moves):
            lines = self.truth.command("jqapply " + move, "apply ", timeout=30)
            reply = one_line(lines, "apply ")
            if not reply or not reply.startswith("apply ok ") or f"ply={ply + 1}" not in reply.split():
                raise ArenaError(f"independent replay rejected ply {ply + 1}: {reply}")
            result_lines = self.truth.command("jqresult", "result ", timeout=30)
            result_line = one_line(result_lines, "result ")
            result = int(result_line.split()[1])
            if result and ply != len(moves) - 1:
                raise ArenaError("independent referee found an earlier terminal position")
        if result != expected_result:
            raise ArenaError(f"terminal result differs on independent replay: {result} vs {expected_result}")
        return {"passed": True, "plies": len(moves), "terminal_result": result}

    def smoke(self):
        seed = 530000000 + self.index
        records = []
        for our_red in (True, False):
            self._reset_game(seed)
            moves = []
            for ply in range(2):
                our_turn = ((ply % 2 == 0) == our_red)
                side = "red" if ply % 2 == 0 else "black"
                if our_turn:
                    move, diag = self._search_move()
                    actor = "search"
                else:
                    move, diag = self._pika_move(side)
                    actor = "pika"
                result = self._apply(move, ply)
                if result:
                    raise ArenaError("opening preflight unexpectedly ended the game")
                moves.append(move)
                records.append({"our_red": our_red, "ply": ply, "actor": actor,
                                "move": move, **diag})
            records[-1]["replay"] = self._replay(seed, moves, 0)
        return records

    def play_game(self, deal, our_red):
        seed = self.config["seed_base"] + 7919 * deal
        search_seed = seed
        self._reset_game(seed)
        moves = []
        trace = []
        started = time.perf_counter()
        for ply in game_plies(self.limit):
            our_turn = ((ply % 2 == 0) == our_red)
            side = "red" if ply % 2 == 0 else "black"
            if our_turn:
                move, diag = self._search_move()
                actor = "search"
            else:
                move, diag = self._pika_move(side)
                actor = "pika"
            result = self._apply(move, ply)
            moves.append(move)
            trace.append({"ply": ply, "side": side, "actor": actor,
                          "move": move, **diag})
            if result:
                score = terminal_score(result, our_red)
                replay = self._replay(seed, moves, result)
                return {
                    "deal": deal, "game_id": 2 * deal + int(not our_red),
                    "seed": seed, "search_seed": search_seed,
                    "our_color": "red" if our_red else "black",
                    "winner": "OUR" if score == 1.0 else "PIKA" if score == 0.0 else "DRAW",
                    "score": score, "terminal_result": result, "plies": len(moves),
                    "moves": moves, "trace": trace, "replay": replay,
                    "seconds": time.perf_counter() - started,
                }
        raise ArenaError(f"game {deal}/{our_red} still ongoing at configured {self.limit}-ply limit")

    def close(self):
        for process in (self.pika, self.truth, self.search):
            if process is not None:
                process.close()


class Progress:
    def __init__(self, out, target, initial_rows):
        self.out = out
        self.target = target
        self.lock = threading.Lock()
        self.rows = {row["game_id"]: row for row in initial_rows}
        self.failures = 0
        self._save("RUNNING")

    def _save(self, state, error=None):
        rows = list(self.rows.values())
        payload = {
            "state": state, "completed": len(rows), "target": self.target,
            "wins": sum(row["score"] == 1.0 for row in rows),
            "losses": sum(row["score"] == 0.0 for row in rows),
            "draws": sum(row["score"] == 0.5 for row in rows),
            "failures": self.failures,
        }
        if error:
            payload["error"] = error
        write_json(self.out / "status.json", payload)

    def complete(self, row):
        with self.lock:
            self.rows[row["game_id"]] = row
            self._save("RUNNING")
            print(json.dumps({"completed": len(self.rows), "target": self.target,
                              "game_id": row["game_id"], "winner": row["winner"],
                              "plies": row["plies"]}), flush=True)

    def failed(self, error):
        with self.lock:
            self.failures += 1
            self._save("FAILED", repr(error))

    def finish(self, state):
        with self.lock:
            self._save(state)
            return list(self.rows.values())


def summarize(rows, target_games=100):
    rows = sorted(rows, key=lambda row: row["game_id"])
    wins = sum(row["score"] == 1.0 for row in rows)
    losses = sum(row["score"] == 0.0 for row in rows)
    draws = sum(row["score"] == 0.5 for row in rows)
    score = wins + 0.5 * draws
    n = len(rows)
    pct = score / n if n else 0.0
    elo = 400.0 * math.log10(pct / (1.0 - pct)) if 0.0 < pct < 1.0 else None
    search_times = [step["decision_seconds"] for row in rows for step in row["trace"]
                    if step["actor"] == "search"]
    pika_times = [step["decision_seconds"] for row in rows for step in row["trace"]
                  if step["actor"] == "pika"]
    return {
        "complete": n == target_games,
        "games": n,
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "score_points": score,
        "score_rate": pct,
        "elo_estimate": elo,
        "search_decisions": len(search_times),
        "search_time_ms_mean": statistics.mean(search_times) * 1000 if search_times else None,
        "search_time_ms_median": statistics.median(search_times) * 1000 if search_times else None,
        "pika_decisions": len(pika_times),
        "pika_time_ms_mean": statistics.mean(pika_times) * 1000 if pika_times else None,
        "pika_time_ms_median": statistics.median(pika_times) * 1000 if pika_times else None,
        "average_plies": statistics.mean(row["plies"] for row in rows) if rows else None,
        "by_our_color": {
            color: {
                "games": sum(row["our_color"] == color for row in rows),
                "score_points": sum(row["score"] for row in rows if row["our_color"] == color),
            }
            for color in ("red", "black")
        },
        "limitations": [
            "Pika receives a fresh observer-view FEN snapshot each turn; full repetition history and RNG state are not shared.",
            "The live local referee adjudicates the match under the recorded rulespec.",
            "Only terminal games independently replayed by the CPU referee are scored; failures and unfinished games are not draws.",
        ],
    }


def load_completed(out, plan, resume):
    if not resume:
        if out.exists():
            raise ArenaError(f"output directory already exists: {out}")
        out.mkdir(parents=True)
        write_json(out / "plan.json", plan)
        shutil.copy2(plan["calibration_path"], out / "calibration.json")
        return []
    if not out.is_dir():
        raise ArenaError("--resume requires an existing output directory")
    saved_plan = json.loads((out / "plan.json").read_text(encoding="utf-8"))
    for key in ("protocol", "fixed_simulations", "pika_movetime_ms", "hashes", "seed_base", "deals", "network_v2"):
        if saved_plan.get(key) != plan.get(key):
            raise ArenaError(f"resume identity changed for {key}")
    rows = []
    for path in sorted(out.glob("game_*.json")):
        row = json.loads(path.read_text(encoding="utf-8"))
        if row.get("replay", {}).get("passed") and row.get("game_id") is not None:
            rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--search-exe", type=Path, default=DEFAULT_SEARCH)
    parser.add_argument("--pika-exe", type=Path, default=DEFAULT_PIKA)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--rulespec", type=Path, default=DEFAULT_RULES)
    parser.add_argument("--calibration", type=Path, default=DEFAULT_CALIBRATION)
    parser.add_argument("--deals", type=int, default=50)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed-base", type=int, default=219190000)
    parser.add_argument("--pika-movetime-ms", type=int, default=1000)
    parser.add_argument("--simulations", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--network-v2", action="store_true")
    args = parser.parse_args()
    if args.deals < 1 or args.workers < 1 or args.pika_movetime_ms != 1000:
        parser.error("the paired event requires positive deals/workers and Pika movetime 1000ms")

    calibration_path = args.calibration.resolve()
    calibration = json.loads(calibration_path.read_text(encoding="utf-8"))
    simulations = args.simulations or int(calibration["fixed_simulations"])
    if simulations < 1 or calibration.get("target_movetime_ms") != 1000 or calibration.get("batch_rounds") != 32:
        parser.error("fixed simulations must come from the 1s / batch-rounds-32 calibration")
    if "cuda_ep=1" not in calibration.get("backend", ""):
        parser.error("calibration did not use CUDA EP")
    if args.network_v2 != bool(calibration.get("network_v2", False)):
        parser.error("network-v2 setting differs from calibration")

    search_exe = args.search_exe.resolve()
    pika_exe = args.pika_exe.resolve()
    model = args.model.resolve()
    rulespec = args.rulespec.resolve()
    runtime_dir = search_exe.parent
    hashes = {
        "search_exe": sha256(search_exe), "model": sha256(model),
        "rulespec": sha256(rulespec), "pika_exe": sha256(pika_exe),
        "onnxruntime": sha256(runtime_dir / "onnxruntime.dll"),
        "onnxruntime_cuda": sha256(runtime_dir / "onnxruntime_providers_cuda.dll"),
        "onnxruntime_shared": sha256(runtime_dir / "onnxruntime_providers_shared.dll"),
        "calibration": sha256(calibration_path),
    }
    if hashes["search_exe"] != calibration["hashes"]["search_exe"]:
        parser.error("search executable differs from the calibrated executable")
    if hashes["model"] != calibration["hashes"]["model"] or hashes["rulespec"] != calibration["hashes"]["rulespec"]:
        parser.error("model or rulespec differs from calibration")
    if not UCI_MOVE.fullmatch("a0a1") or not search_exe.is_file() or not pika_exe.is_file():
        parser.error("engine executable is missing")

    source_commit = ""
    source_root = pika_exe.parents[1]
    try:
        import subprocess
        source_commit = subprocess.check_output(
            ["git", "-C", str(source_root), "rev-parse", "HEAD"],
            text=True, encoding="utf-8", errors="replace",
        ).strip()
    except Exception as exc:
        parser.error(f"cannot verify Pika source commit: {exc}")
    expected_commit = "bcc83f88ee18760e60903d1a3aaa61ef6f70f2c9"
    if source_commit != expected_commit:
        parser.error(f"Pika source commit mismatch: {source_commit}")

    plan = {
        "protocol": "graph_chance_vs_pika_paired_v1",
        "network_v2": args.network_v2,
        "target_games": 2 * args.deals,
        "deals": args.deals,
        "seed_base": args.seed_base,
        "paired_colors": ["red", "black"],
        "fixed_simulations": simulations,
        "worlds": 1,
        "batch_rounds": 32,
        "graph_depth": 16,
        "graph_recursive_q": True,
        "pika_movetime_ms": args.pika_movetime_ms,
        "workers": args.workers,
        "search_exe": str(search_exe),
        "pika_exe": str(pika_exe),
        "pika_id_expected": "PikaJieQi / Mistboard pinned build",
        "pika_source_commit": source_commit,
        "model": str(model),
        "rulespec": str(rulespec),
        "calibration_path": str(calibration_path),
        "hashes": hashes,
        "configuration": {
            "Pika_Threads": 1, "Pika_Hash_MB": 16, "Pika_Ponder": False,
            "rulespec_revision": "candidate-reset-observer-20261019",
            "rule_family": "tiantian_jieqi",
        },
        "limitations": [
            "Pika gets a five-field observer-view FEN snapshot each turn; public history and RNG are not synchronized.",
            "Rule scoring follows the frozen local rulespec and is not a full official long-check/long-chase certification.",
            "Only terminal games independently replayed by the CPU referee count; a failed or unfinished game is unscored.",
        ],
    }
    out = args.out.resolve()
    existing = load_completed(out, plan, args.resume)
    if len(existing) >= 2 * args.deals:
        summary = summarize(existing, 2 * args.deals)
        write_json(out / "summary.json", summary)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    progress = Progress(out, 2 * args.deals, existing)
    done = {row["game_id"] for row in existing}
    remaining_deals = [deal for deal in range(args.deals)
                       if (2 * deal not in done) or (2 * deal + 1 not in done)]
    completed_deals = queue.Queue()
    for deal in remaining_deals:
        completed_deals.put(deal)
    gpu_gate = threading.Semaphore(1)
    config = {
        "search_exe": search_exe, "pika_exe": pika_exe, "model": model,
        "rulespec": rulespec, "simulations": simulations,
        "pika_movetime_ms": args.pika_movetime_ms, "seed_base": args.seed_base,
        "move_limit_plies": 400,
        "network_v2": args.network_v2,
    }
    workers = []
    stop = threading.Event()
    failures = []
    try:
        for index in range(args.workers):
            workers.append(ArenaWorker(index, config, gpu_gate, progress))
        smoke_rows = workers[0].smoke()
        write_json(out / "smoke.json", {
            "passed": True, "fixed_simulations": simulations,
            "cuda_ep": 1, "pika_id": workers[0].pika_id,
            "moves": smoke_rows,
        })

        def worker_loop(worker):
            while not stop.is_set():
                try:
                    deal = completed_deals.get_nowait()
                except queue.Empty:
                    return
                try:
                    seed = args.seed_base + 7919 * deal
                    for our_red in (True, False):
                        game_id = 2 * deal + int(not our_red)
                        if game_id in done:
                            continue
                        row = worker.play_game(deal, our_red)
                        write_json(out / f"game_{game_id:03d}.json", row)
                        done.add(game_id)
                        progress.complete(row)
                    completed_deals.task_done()
                except BaseException as exc:
                    failures.append({"deal": deal, "error": repr(exc)})
                    write_json(out / f"failure_{deal:03d}.json", {
                        "deal": deal, "seed": args.seed_base + 7919 * deal,
                        "error": repr(exc), "scored": False,
                    })
                    progress.failed(exc)
                    stop.set()
                    return

        with ThreadPoolExecutor(max_workers=len(workers)) as pool:
            futures = [pool.submit(worker_loop, worker) for worker in workers]
            for future in futures:
                future.result()
    except KeyboardInterrupt:
        stop.set()
        rows = progress.finish("INTERRUPTED")
        print(json.dumps({"state": "INTERRUPTED", "completed": len(rows)}, ensure_ascii=False))
        return
    except BaseException as exc:
        failures.append({"setup": repr(exc)})
        write_json(out / "failure_setup.json", {"error": repr(exc), "scored": False})
        progress.failed(exc)
    finally:
        for worker in workers:
            worker.close()

    rows = progress.finish("FAILED" if failures else "COMPLETE")
    summary = summarize(rows, 2 * args.deals)
    summary.update({
        "target_games": 2 * args.deals,
        "complete": len(rows) == 2 * args.deals and not failures,
        "failures": failures,
        "fixed_simulations": simulations,
        "pika_movetime_ms": args.pika_movetime_ms,
        "no_promotion": True,
    })
    write_json(out / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if not summary["complete"]:
        raise SystemExit(1)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"arena failed: {exc}", file=sys.stderr)
        raise SystemExit(1)
