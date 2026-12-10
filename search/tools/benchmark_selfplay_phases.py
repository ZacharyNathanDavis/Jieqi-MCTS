"""Time three complete self-play games, then split each into 30/50/20% phases."""
import argparse
from datetime import datetime, timezone
import gzip
import json
import math
import os
from pathlib import Path
import statistics
import time

from graph_runtime import UciProcess
from measure_tensorrt_movetime import MODEL_SHA, PRODUCTION, ROOT, fields, sha
from run_network_head_to_head import Referee

PHASES = ("opening", "middlegame", "endgame")
PHASE_NAMES = {"opening": "开局（前30%）", "middlegame": "中局（接着50%）", "endgame": "终局（最后20%）"}


def write_json(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temp, path)


def summarize(rows):
    if not rows:
        return {"steps": 0}
    sims = [r["simulations"] for r in rows]
    elapsed = [r["elapsed_ms"] for r in rows]
    total_seconds = sum(elapsed) / 1000
    return {
        "steps": len(rows), "simulations_mean": statistics.mean(sims),
        "simulations_median": statistics.median(sims),
        "simulations_min": min(sims), "simulations_max": max(sims),
        "simulations_total": sum(sims),
        "elapsed_ms_mean": statistics.mean(elapsed),
        "elapsed_ms_median": statistics.median(elapsed),
        "elapsed_ms_max": max(elapsed),
        "wall_throughput": sum(sims) / total_seconds,
        "nn_ms_mean": statistics.mean(r["nn_ms"] for r in rows),
        "nn_evals_mean": statistics.mean(r["nn_evals"] for r in rows),
        "network_calls_mean": statistics.mean(r["network_calls"] for r in rows),
        "terminal_leaf_fraction": sum(r["terminal_leaves"] for r in rows) / sum(sims),
        "transposition_stop_fraction": sum(r["transposition_stops"] for r in rows) / sum(sims),
    }


def phase_rows(rows):
    n = len(rows)
    first_end = 3 * n // 10
    second_end = 8 * n // 10
    for i, row in enumerate(rows):
        row["phase"] = "opening" if i < first_end else "middlegame" if i < second_end else "endgame"
    return {"total_plies": n, "opening_end_ply": first_end,
            "middlegame_end_ply": second_end,
            "rounding": "floor(0.3*N), floor(0.8*N); final remainder assigned to endgame"}


def report(out, plan, games, started):
    rows = [r for g in games for r in g["steps"]]
    phases = {phase: summarize([r for r in rows if r["phase"] == phase]) for phase in PHASES}
    result = {"state": "COMPLETE", "games": len(games), "total_steps": len(rows),
              "elapsed_seconds": time.perf_counter() - started, "plan": plan,
              "phases": phases, "all_steps": summarize(rows),
              "games_summary": [{k: v for k, v in g.items() if k != "steps"} for g in games]}
    write_json(out / "summary.json", result)
    lines = ["# 三局自我对弈：1 秒预算的分阶段模拟数", "",
             "每一步指一方走一着（ply）。每局结束后按该局总步数切分，边界为 floor(0.3N)、floor(0.8N)，余数归最后阶段。阶段只由步序定义，不按棋子多少判断。", "",
             "使用当前 61% epoch 03 网络、TensorRT FP16、CUDA Graph、固定 batch 32、worlds=1、depth=16、recursive-Q、8 个准备线程。三局顺序运行，单路搜索，无并行棋局争用 GPU。", "",
             "每步预算 1000 ms；计时从 jqdecide 发出到收到 bestmove，包含 CPU 搜索、推理与数据拷贝、回传、清理和输出。排除进程初始化、图预热和额外预热决策。超时尾部仍计入实际耗时。", "",
             "| 阶段 | 步数 | 平均模拟数/步 | 中位模拟数/步 | 最小–最大 | 平均实耗 ms | 按墙钟折算模拟/秒 |", "|---|---:|---:|---:|---:|---:|---:|"]
    for phase in PHASES:
        s = phases[phase]
        lines.append(f"| {PHASE_NAMES[phase]} | {s['steps']} | {s['simulations_mean']:.1f} | {s['simulations_median']:.1f} | {s['simulations_min']}–{s['simulations_max']} | {s['elapsed_ms_mean']:.1f} | {s['wall_throughput']:.1f} |")
    lines += ["", "汇总按每一步加权；每局先独立划分阶段，再汇总。", "",
              "| 局号 | 总步数 | 结果 | 开局步数 | 中局步数 | 终局步数 | CPU 裁判重放 |", "|---|---:|---|---:|---:|---:|---|"]
    for g in games:
        lines.append(f"| {g['game_id'] + 1} | {g['plies']} | {g['winner']} | {g['phases']['opening']['steps']} | {g['phases']['middlegame']['steps']} | {g['phases']['endgame']['steps']} | {'通过' if g['replay']['passed'] else '失败'} |")
    lines += ["", "模拟次数包含终局叶子和转置停止；不等于新叶子数或网络评估次数。相关计数及每步网络耗时保存在 game_*.json 与 steps.csv。三局仅用于吞吐观察。", "",
              "未启用认输或人为提前停局，依本地 rulespec 的胜负/和棋规则结束。原始搜索诊断按局 gzip 压缩保存。", "",
              f"模型 SHA-256：`{plan['model_sha256']}`。", f"搜索 exe SHA-256：`{plan['engine_sha256']}`。"]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    import csv
    columns = ["game_id", "ply", "side", "phase", "move", "simulations", "elapsed_ms", "nn_evals", "nn_ms", "network_calls", "physical_network_rows", "terminal_leaves", "transposition_stops"]
    with (out / "steps.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--games", type=int, default=3)
    p.add_argument("--seed-base", type=int, default=918180000)
    a = p.parse_args()
    if a.games != 3:
        p.error("this experiment requires exactly three complete games")
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    model = PRODUCTION / "cnn128x6_lambda07_policy.onnx"
    exe = PRODUCTION / "jieqi_root_policy.exe"
    rules = PRODUCTION / "rulespec.yaml"
    profile = json.loads((PRODUCTION / "profile.json").read_text(encoding="utf-8"))
    if sha(model) != MODEL_SHA or sha(exe) != profile["search"]["sha256"]:
        raise RuntimeError("production model/executable identity mismatch")
    env = os.environ.copy()
    env.pop("JIEQI_ORT_PROFILE_PREFIX", None)
    env["PATH"] = os.pathsep.join([str(PRODUCTION), env.get("JIEQI_TENSORRT_LIB", r"D:\JieqiTensorRT_ort1202\runtime\tensorrt_libs"), env.get("JIEQI_CUDA_LIB", r"D:\cuda_dll"), env.get("PATH", "")])
    env["JIEQI_TRT_ENGINE_CACHE_PATH"] = str(PRODUCTION / "tensorrt_cache/epoch03_b32")
    env["JIEQI_TRT_TIMING_CACHE_PATH"] = str(PRODUCTION / "tensorrt_cache/timing.cache")
    options = ["--model", model, "--rulespec", rules, "--network-v2", "--graph-chance",
               "--worlds", "1", "--sims", "10000000", "--movetime", "1000",
               "--graph-depth", "16", "--batch-rounds", "32", "--graph-recursive-q",
               "--tensorrt-fixed-batch", "32", "--ort-io-binding", "--warmup-joint-batches"]
    plan = {"created_utc": datetime.now(timezone.utc).isoformat(), "games": 3,
            "movetime_ms": 1000, "batch": 32, "parallel_games": 1,
            "seed_base": a.seed_base, "phase_percentages": [30, 50, 20],
            "engine_sha256": sha(exe), "model_sha256": sha(model),
            "rulespec_sha256": sha(rules), "options": [str(x) for x in options],
            "timed_region": "jqdecide through bestmove, including search cleanup and diagnostics",
            "step_definition": "one ply; both sides use the same model and search",
            "training_data": False}
    write_json(out / "plan.json", plan)
    started = time.perf_counter()
    engine = referee = None
    games = []
    try:
        engine = UciProcess(exe, options, cwd=ROOT, env=env, name="phase-selfplay")
        startup = engine.command("isready", "readyok", timeout=240)
        backend = next(x for x in startup if x.startswith("[jieqi_uci] cuda_ep="))
        if not all(x in backend.split() for x in ["tensorrt_ep=1", "trt_fixed_batch=32", "io_binding=1"]):
            raise RuntimeError("expected fixed-batch TensorRT GPU backend: " + backend)
        config_lines = engine.command("jqconfig", "config ")
        config = fields(next(x for x in config_lines if x.startswith("config ")))
        expected = {"worlds": "1", "sims": "10000000", "graph_depth": "16", "graph_chance": "1", "network_v2": "1", "graph_recursive_q": "1", "batch_rounds": "32", "move_limit_plies": "400"}
        if any(config.get(k) != v for k, v in expected.items()):
            raise RuntimeError(f"search configuration mismatch: {config}")
        (out / "startup.log").write_text("\n".join(startup + config_lines) + "\n", encoding="utf-8")
        referee = Referee(exe, rules)
        engine.command(f"jqseed {a.seed_base - 1}", "ok seed")
        warm = engine.command("jqdecide", "bestmove ", timeout=60)
        (out / "warmup.log").write_text("\n".join(warm) + "\n", encoding="utf-8")
        for gid in range(3):
            seed = a.seed_base + gid * 7919
            search_seed = seed + 100000000
            engine.command(f"jqseed {seed}", "ok seed")
            engine.command(f"jqsearchseed {search_seed}", "ok searchseed")
            referee.reset(seed)
            moves, steps = [], []
            result = 0
            print(f"GAME {gid + 1}/3 starting seed={seed}", flush=True)
            with gzip.open(out / f"game_{gid:03d}_diagnostics.log.gz", "wt", encoding="utf-8", compresslevel=6) as diagnostics:
                for ply in range(400):
                    legal = fields(engine.command("jqlegal", "legal ")[-1])["moves"].split(",")
                    clock_start = time.perf_counter()
                    lines = engine.command("jqdecide", "bestmove ", timeout=60)
                    elapsed_ms = (time.perf_counter() - clock_start) * 1000
                    move = next(x.split()[1] for x in lines if x.startswith("bestmove "))
                    if move not in legal:
                        raise RuntimeError(f"illegal move {move} at game {gid}, ply {ply}")
                    timing = fields(next(x for x in lines if x.startswith("graphtiming ")))
                    stats = fields(next(x for x in lines if x.startswith("stats ")))
                    cache = fields(next(x for x in lines if x.startswith("valuecache ")))
                    count = int(timing["simulations"])
                    if count < 1 or count >= 10000000:
                        raise RuntimeError(f"invalid completed simulation count: {count}")
                    row = {"game_id": gid, "ply": ply + 1, "side": "red" if ply % 2 == 0 else "black",
                           "move": move, "simulations": count, "elapsed_ms": elapsed_ms,
                           "nn_evals": int(stats["nn_evals"]), "nn_ms": int(stats["nn_us"]) / 1000,
                           "network_calls": int(cache["calls"]), "physical_network_rows": int(cache["network_rows"]),
                           "terminal_leaves": int(timing["terminal_leaves"]),
                           "transposition_stops": int(timing["transposition_stops"]), "graph_timing": timing}
                    steps.append(row)
                    moves.append(move)
                    diagnostics.write(f"\n### game={gid} ply={ply + 1} elapsed_ms={elapsed_ms:.6f}\n" + "\n".join(lines) + "\n")
                    diagnostics.flush()
                    with (out / "progress.jsonl").open("a", encoding="utf-8") as f:
                        f.write(json.dumps(row, separators=(",", ":")) + "\n")
                    reply = engine.command(f"jqapply {move}", "apply ")[-1]
                    if not reply.startswith("apply ok ") or fields(reply).get("ply") != str(ply + 1):
                        raise RuntimeError(f"selfplay state rejected own move: {reply}")
                    result = int(engine.command("jqresult", "result ")[-1].split()[1])
                    ref_result = referee.apply(move, ply)
                    if result != ref_result:
                        raise RuntimeError(f"referee result mismatch: engine={result}, referee={ref_result}")
                    write_json(out / "status.json", {"state": "RUNNING", "completed_games": len(games),
                               "game": gid + 1, "ply": ply + 1, "last_simulations": count,
                               "last_elapsed_ms": elapsed_ms, "last_move": move,
                               "elapsed_seconds": time.perf_counter() - started})
                    if (ply + 1) % 10 == 0 or result:
                        recent = summarize(steps[-10:])
                        print(f"game={gid + 1} ply={ply + 1} last10_sims_median={recent['simulations_median']:.0f} last_ms={elapsed_ms:.1f} result={result}", flush=True)
                    if result:
                        break
            if result not in (1, 2, 3):
                raise RuntimeError("game reached rule move limit without a terminal result")
            replay = referee.replay(seed, moves, result)
            boundaries = phase_rows(steps)
            game = {"game_id": gid, "seed": seed, "search_seed": search_seed,
                    "plies": len(moves), "moves": moves, "terminal_result": result,
                    "winner": {1: "红胜", 2: "黑胜", 3: "和棋"}[result],
                    "phase_boundaries": boundaries, "replay": replay,
                    "phases": {phase: summarize([r for r in steps if r["phase"] == phase]) for phase in PHASES},
                    "steps": steps}
            games.append(game)
            write_json(out / f"game_{gid:03d}.json", game)
            print(f"GAME {gid + 1} COMPLETE plies={len(moves)} winner={game['winner']} phases=" + json.dumps({k: round(v['simulations_mean'], 1) for k, v in game['phases'].items()}), flush=True)
        if sha(model) != plan["model_sha256"] or sha(exe) != plan["engine_sha256"]:
            raise RuntimeError("model or engine changed during benchmark")
        result = report(out, plan, games, started)
        write_json(out / "status.json", {"state": "COMPLETE", "games": 3, "steps": result["total_steps"]})
        print(json.dumps(result["phases"], ensure_ascii=False, indent=2), flush=True)
    except BaseException as exc:
        write_json(out / "status.json", {"state": "FAILED", "completed_games": len(games), "error": str(exc)})
        raise
    finally:
        if engine:
            engine.close()
        if referee:
            referee.close()


if __name__ == "__main__":
    main()
