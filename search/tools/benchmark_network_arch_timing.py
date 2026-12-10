#!/usr/bin/env python3
"""Matched-position timing comparison for the trained NBT2 and r5 networks."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import time

from graph_runtime import UciProcess

ROOT = Path(__file__).resolve().parents[2]
PRODUCTION = ROOT / "search/production_v2_20261114"
ENGINE = PRODUCTION / "jieqi_root_policy.exe"
RULES = PRODUCTION / "rulespec.yaml"
OUT = ROOT / "search/experiments/network_arch_timing_matched_20261125"
GAMES = ROOT / "search/experiments/full_training_pika_20261114"
MODELS = {
    "r5": ROOT / "search/experiments/cloud_champion_r5_20261123/download/champion_r5.onnx",
    "nbt2": ROOT / "search/experiments/nbt2_transformer_20261123/cloud_best_epoch05/candidate.onnx",
}
CACHE_SEEDS = {
    "r5": Path(r"D:\JieqiCloudChampionR5_20261123"),
    "nbt2": Path(r"D:\JieqiNBT2Runtime_20261124"),
}
EXPECTED = {
    "r5": "83c6e9c4068adb6c550c33fbdccdbdb47c9d867d7d171d80de6d9a12ab232c5c",
    "nbt2": "46b8301808936994a59aa213a487c84a822d3b4a42d3c2696e2e9f565de0e132",
}
SIMULATIONS = 4096
MOVETIME_MS = 1000
TRIALS = 3


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def fields(line):
    return dict(token.split("=", 1) for token in line.split()[1:] if "=" in token)


def line_with(lines, prefix):
    return next((line for line in lines if line.startswith(prefix)), None)


def gpu_info():
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.used,utilization.gpu,temperature.gpu",
             "--format=csv,noheader,nounits"], capture_output=True, text=True,
            timeout=10, check=True)
        return result.stdout.strip()
    except Exception as exc:
        return f"unavailable: {exc}"


def fixed_positions():
    rows = []
    for gid in (0, 16, 19):
        path = GAMES / f"game_{gid:03d}.json"
        game = json.loads(path.read_text(encoding="utf-8"))
        moves = game["moves"]
        candidates = (("opening", 12), ("middlegame", round(len(moves) * 0.50)),
                      ("late", round(len(moves) * 0.85)))
        for phase, ply in candidates:
            if ply >= len(moves):
                raise RuntimeError(f"position outside game: {path} ply={ply}")
            rows.append({
                "id": len(rows), "name": f"game{gid:03d}_{phase}_ply{ply}",
                "phase": phase, "game_id": gid, "seed": int(game["seed"]),
                "ply": ply, "moves": moves[:ply], "source": str(path),
                "source_sha256": digest(path),
            })
    return rows


def runtime_env(model_name, cache_root):
    env = os.environ.copy()
    env.pop("JIEQI_ORT_PROFILE_PREFIX", None)
    trt_lib = Path(env.get("JIEQI_TENSORRT_LIB", r"D:\JieqiTensorRT_ort1202\runtime\tensorrt_libs"))
    cuda_lib = Path(env.get("JIEQI_CUDA_LIB", r"D:\cuda_dll"))
    env["PATH"] = os.pathsep.join(map(str, [ENGINE.parent, trt_lib, cuda_lib, env.get("PATH", "")]))
    model_cache = cache_root / model_name
    source_cache = CACHE_SEEDS[model_name] / f"{EXPECTED[model_name]}_b32"
    source_timing = CACHE_SEEDS[model_name] / "timing.cache"
    if not source_cache.is_dir() or not source_timing.is_dir():
        raise RuntimeError(f"missing validated TensorRT cache seed for {model_name}")
    engine_cache = model_cache / "engine"
    timing_cache = model_cache / "timing.cache"
    if not engine_cache.exists():
        engine_cache.mkdir(parents=True)
        shutil.copytree(source_cache, engine_cache, dirs_exist_ok=True)
    if not timing_cache.exists():
        shutil.copytree(source_timing, timing_cache)
    env["JIEQI_TRT_ENGINE_CACHE_PATH"] = str(engine_cache)
    env["JIEQI_TRT_TIMING_CACHE_PATH"] = str(timing_cache)
    return env


def start_engine(model_name, model, cache_root, budget_mode):
    sims = SIMULATIONS if budget_mode == "fixed4096" else 10_000_000
    options = ["--model", str(model), "--rulespec", str(RULES), "--network-v2",
               "--graph-chance", "--worlds", "1", "--sims", str(sims),
               "--graph-depth", "16", "--batch-rounds", "32",
               "--graph-recursive-q", "--tensorrt-fixed-batch", "32",
               "--ort-io-binding", "--warmup-joint-batches"]
    if budget_mode == "movetime1000":
        options.extend(["--movetime", str(MOVETIME_MS)])
    engine = UciProcess(ENGINE, options, cwd=ROOT,
                        env=runtime_env(model_name, cache_root),
                        name=f"{model_name}-{budget_mode}")
    startup = engine.command("isready", "readyok", timeout=900)
    backend = next((line for line in startup if "[jieqi_uci] cuda_ep=" in line), "")
    required = ("cuda_ep=1", "tensorrt_ep=1", "trt_fixed_batch=32", "io_binding=1")
    if not backend or any(item not in backend.split() for item in required):
        engine.close()
        raise RuntimeError(f"required TensorRT production backend unavailable: {backend or startup[-12:]}")
    config = engine.command("jqconfig", "config ", timeout=30)
    (OUT / f"{model_name}_{budget_mode}_startup.log").write_text(
        "\n".join(startup + config) + "\n", encoding="utf-8")
    return engine, backend, config


def set_position(engine, case):
    engine.command(f"jqseed {case['seed']}", "ok seed", timeout=30)
    for ply, move in enumerate(case["moves"]):
        reply = line_with(engine.command(f"jqapply {move}", "apply ", timeout=30), "apply ")
        if not reply or not reply.startswith("apply ok ") or fields(reply).get("ply") != str(ply + 1):
            raise RuntimeError(f"invalid replay {case['name']} move={ply} {move}: {reply}")
    feature_line = line_with(engine.command("jqfeaturesv2", "featuresv2 ", timeout=30), "featuresv2 ")
    legal_line = line_with(engine.command("jqlegal", "legal ", timeout=30), "legal ")
    fen_line = line_with(engine.command("jieqifen public", "fen ", timeout=30), "fen ")
    if not feature_line or not legal_line or not fen_line:
        raise RuntimeError(f"missing root identity for {case['name']}")
    feature_hex = feature_line.split("hex=", 1)[1]
    return {
        "root_input_sha256": hashlib.sha256(feature_hex.encode("ascii")).hexdigest(),
        "legal_sha256": hashlib.sha256(legal_line.encode("utf-8")).hexdigest(),
        "public_fen_sha256": hashlib.sha256(fen_line.encode("utf-8")).hexdigest(),
        "legal_count": int(fields(legal_line)["count"]),
    }


def parse_batch_hist(line):
    result = {}
    if not line:
        return result
    for token in line.split()[1:]:
        batch, calls, elapsed_us = map(int, token.split(":"))
        result[str(batch)] = {"calls": calls, "elapsed_us": elapsed_us}
    return result


def run_one(engine, model_name, budget_mode, case, trial, out):
    identity = set_position(engine, case)
    search_seed = 611250000 + trial * 1000003 + case["id"] * 1009
    engine.command(f"jqsearchseed {search_seed}", "ok searchseed", timeout=30)
    started = time.perf_counter()
    lines = engine.command("jqdecide", "bestmove ", timeout=300)
    wall_ms = 1000 * (time.perf_counter() - started)
    best = line_with(lines, "bestmove ")
    timing_line = line_with(lines, "graphtiming ")
    stats_line = line_with(lines, "stats ")
    cache_line = line_with(lines, "valuecache ")
    hist_line = line_with(lines, "nnbatchhist")
    if not all((best, timing_line, stats_line, cache_line)):
        raise RuntimeError(f"missing timing output {model_name} {case['name']}: {lines[-12:]}")
    timing, stats, cache = fields(timing_line), fields(stats_line), fields(cache_line)
    row = {
        "variant": model_name, "budget_mode": budget_mode,
        "trial": trial, "case_id": case["id"], "case": case["name"],
        "phase": case["phase"], "seed": case["seed"], "ply": case["ply"],
        "search_seed": search_seed, **identity,
        "wall_ms": wall_ms,
        "simulations": int(timing["simulations"]),
        "nn_evals": int(stats["nn_evals"]),
        "nn_ms": int(stats["nn_us"]) / 1000,
        "nn_calls": int(cache["calls"]),
        "network_rows": int(cache["network_rows"]),
        "nn_batch_hist": parse_batch_hist(hist_line),
        "graph_timing": timing,
        "bestmove": best.split()[1],
    }
    if budget_mode == "fixed4096" and row["simulations"] != SIMULATIONS:
        raise RuntimeError(f"fixed budget mismatch: {row['simulations']} for {case['name']}")
    if budget_mode == "movetime1000" and row["simulations"] <= 0:
        raise RuntimeError(f"no search work for {case['name']}")
    with (out / "progress.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, separators=(",", ":")) + "\n")
    (out / "raw").mkdir(exist_ok=True)
    (out / "raw" / f"{model_name}_{budget_mode}_{case['id']:02d}_t{trial}.log").write_text(
        "\n".join(lines) + "\n", encoding="utf-8")
    print(f"{model_name} {budget_mode} {case['name']} trial={trial + 1}/{TRIALS} "
          f"sims={row['simulations']} wall_ms={wall_ms:.1f} nn_ms={row['nn_ms']:.1f}",
          flush=True)
    return row


def run_mode(budget_mode, cases, cache_root, trials):
    engines, meta, rows = {}, {}, []
    try:
        for name in ("r5", "nbt2"):
            engine, backend, config_lines = start_engine(name, MODELS[name], cache_root, budget_mode)
            engines[name] = engine
            meta[name] = {"backend": backend,
                          "config": [line for line in config_lines if line.startswith("config ")],
                          "model_sha256": digest(MODELS[name]),
                          "engine_sha256": digest(ENGINE)}
            warm_seed = 900000000 + (0 if name == "r5" else 1)
            engine.command(f"jqseed {warm_seed}", "ok seed", timeout=30)
            engine.command("jqdecide", "bestmove ", timeout=180)
        for trial in range(trials):
            ordered = cases if trial % 2 == 0 else list(reversed(cases))
            for case in ordered:
                order = ("r5", "nbt2") if (trial + case["id"]) % 2 == 0 else ("nbt2", "r5")
                measured = {}
                for name in order:
                    row = run_one(engines[name], name, budget_mode, case, trial, OUT)
                    rows.append(row)
                    measured[name] = row
                for key in ("root_input_sha256", "legal_sha256", "public_fen_sha256"):
                    if measured["r5"][key] != measured["nbt2"][key]:
                        raise RuntimeError(f"paired position identity mismatch: {case['name']} {key}")
    finally:
        for engine in engines.values():
            engine.close()
    return {"rows": rows, "meta": meta}


def median(values):
    return statistics.median(values) if values else None


def summarize(rows):
    grouped = {}
    for row in rows:
        grouped.setdefault((row["variant"], row["budget_mode"], row["phase"]), []).append(row)
    result = {}
    for (variant, mode, phase), group in sorted(grouped.items()):
        fields_ms = ("wall_ms", "nn_ms")
        profile_names = ("replay_us", "legal_us", "selection_us", "info_us", "key_us",
                         "tensor_us", "recursive_q_us", "recursive_q_invalidation_us")
        entry = {
            "positions": len(group),
            "wall_ms_median": median([x["wall_ms"] for x in group]),
            "wall_ms_mean": statistics.mean(x["wall_ms"] for x in group),
            "nn_ms_median": median([x["nn_ms"] for x in group]),
            "simulations_median": median([x["simulations"] for x in group]),
            "simulations_per_second_median": median([x["simulations"] * 1000 / x["wall_ms"] for x in group]),
            "nn_calls_median": median([x["nn_calls"] for x in group]),
            "network_rows_median": median([x["network_rows"] for x in group]),
            "nn_ms_per_call_median": median([x["nn_ms"] / x["nn_calls"] for x in group if x["nn_calls"]]),
            "nn_ms_per_row_median": median([x["nn_ms"] / x["network_rows"] for x in group if x["network_rows"]]),
        }
        for name in profile_names:
            entry[f"{name}_median"] = median([int(x["graph_timing"].get(name, 0)) / 1000 for x in group])
        entry["logical_batch_hist_total"] = {}
        for x in group:
            for batch, values in x["nn_batch_hist"].items():
                total = entry["logical_batch_hist_total"].setdefault(batch, {"calls": 0, "elapsed_us": 0})
                total["calls"] += values["calls"]
                total["elapsed_us"] += values["elapsed_us"]
        result[f"{variant}/{mode}/{phase}"] = entry
    comparisons = {}
    for mode in ("fixed4096", "movetime1000"):
        for phase in ("opening", "middlegame", "late"):
            left = {(x["case_id"], x["trial"]): x for x in rows
                    if x["variant"] == "r5" and x["budget_mode"] == mode and x["phase"] == phase}
            right = {(x["case_id"], x["trial"]): x for x in rows
                     if x["variant"] == "nbt2" and x["budget_mode"] == mode and x["phase"] == phase}
            pairs = [(left[key], right[key]) for key in sorted(set(left) & set(right))]
            comparisons[f"{mode}/{phase}"] = {
                "matched_pairs": len(pairs),
                "nbt2_to_r5_wall_ratio_median": median([b["wall_ms"] / a["wall_ms"] for a, b in pairs]),
                "nbt2_to_r5_nn_ms_ratio_median": median([b["nn_ms"] / a["nn_ms"] for a, b in pairs if a["nn_ms"]]),
                "nbt2_to_r5_throughput_ratio_median": median([
                    (b["simulations"] / b["wall_ms"]) / (a["simulations"] / a["wall_ms"])
                    for a, b in pairs if a["wall_ms"] and b["wall_ms"]]),
                "position_identity_match": all(
                    a["root_input_sha256"] == b["root_input_sha256"] and
                    a["legal_sha256"] == b["legal_sha256"] and
                    a["public_fen_sha256"] == b["public_fen_sha256"] for a, b in pairs),
            }
    return result, comparisons


def write_report(path, plan, summary, comparisons):
    lines = [
        "# 训练后 NBT2 与 r5 同局面分项计时", "",
        "本地 RTX 3060；冻结的 graph/chance 搜索 exe；TensorRT FP16 + CUDA Graph + 固定 batch 32 + IO binding；worlds=1、depth=16、recursive-Q、batch rounds=32。搜索与网络权重之外的生产参数相同。", "",
        f"NBT2 ONNX SHA-256：`{plan['models']['nbt2']['sha256']}`。",
        f"r5 ONNX SHA-256：`{plan['models']['r5']['sha256']}`。",
        f"引擎 SHA-256：`{plan['engine_sha256']}`。", "",
        "使用 3 局既有完整棋谱，每局取开局 ply 12、中局约 50%、后段约 85%，共 9 个固定根局面。通过相同种子和完整着法历史重建，并比对公开特征哈希、合法着哈希和公开 FEN 哈希；每组匹配结果必须一致。固定模拟模式每个位置 4096 模拟、3 次重复；另做 1000 ms 模式测实际吞吐。", "",
        "计时来自 C++ `graphtiming` 与 `stats`，包含网络推理和搜索内部 CPU 分项。内部计时项可能嵌套，不能将所有分项直接相加。固定 batch 32 下的 `network_rows` 是物理推理行数；`nn_ms_per_row` 用于看单行推理成本。", "",
        "## Fixed 4096", "",
        "| 阶段 | NBT2/r5 总耗时比 | NBT2/r5 NN耗时比 | r5中位ms | NBT2中位ms | NBT2模拟/秒 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for phase, label in (("opening", "开局"), ("middlegame", "中局"), ("late", "后段")):
        c = comparisons[f"fixed4096/{phase}"]
        r5 = summary[f"r5/fixed4096/{phase}"]
        nbt = summary[f"nbt2/fixed4096/{phase}"]
        lines.append(f"| {label} | {c['nbt2_to_r5_wall_ratio_median']:.3f}x | {c['nbt2_to_r5_nn_ms_ratio_median']:.3f}x | {r5['wall_ms_median']:.2f} | {nbt['wall_ms_median']:.2f} | {nbt['simulations_per_second_median']:.0f} |")
    lines += ["", "## 1 秒吞吐", "", "| 阶段 | 配对吞吐比 NBT2/r5 | r5模拟/秒 | NBT2模拟/秒 |", "|---|---:|---:|---:|"]
    for phase, label in (("opening", "开局"), ("middlegame", "中局"), ("late", "后段")):
        c = comparisons[f"movetime1000/{phase}"]
        r5 = summary[f"r5/movetime1000/{phase}"]
        nbt = summary[f"nbt2/movetime1000/{phase}"]
        lines.append(f"| {label} | {c['nbt2_to_r5_throughput_ratio_median']:.3f}x | {r5['simulations_per_second_median']:.0f} | {nbt['simulations_per_second_median']:.0f} |")
    lines += ["", "## Component Timing", "", "固定 4096 模拟，各阶段中位耗时（ms）。NN 是 C++ ORT/TensorRT 整个推理调用，包含 IO binding 和设备传输/同步成本，不是纯 GPU kernel 时间。固定 batch32 下按物理网络行归一化；实际调用数也列出，可判断总 NN 时间是否由更多调用造成。递归 Q 计时可能包含在 selection 计时内。", "",
              "| 网络/阶段 | NN总计 | NN调用数 | NN/调用 | NN/物理行 | Tensor构造 | 信息/键 | 合法着 | 选择 | 重放 | Recursive-Q | 搜索总墙钟 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for variant in ("r5", "nbt2"):
        for phase, label in (("opening", "开局"), ("middlegame", "中局"), ("late", "后段")):
            s = summary[f"{variant}/fixed4096/{phase}"]
            info_key = s["info_us_median"] + s["key_us_median"]
            lines.append(f"| {variant} / {label} | {s['nn_ms_median']:.2f} | {s['nn_calls_median']:.0f} | {s['nn_ms_per_call_median']:.3f} | {s['nn_ms_per_row_median']:.5f} | {s['tensor_us_median']:.2f} | {info_key:.2f} | {s['legal_us_median']:.2f} | {s['selection_us_median']:.2f} | {s['replay_us_median']:.2f} | {s['recursive_q_us_median']:.2f} | {s['wall_ms_median']:.2f} |")
    lines += ["", "结果目录同时保存逐次原始日志、进度行、JSON 统计、局面哈希和启动后端信息。", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    if OUT.exists():
        raise SystemExit(f"output already exists: {OUT}")
    for path in [ENGINE, RULES, *MODELS.values()]:
        if not path.is_file():
            raise SystemExit(f"missing benchmark input: {path}")
    actual = {name: digest(path) for name, path in MODELS.items()}
    if actual != EXPECTED:
        raise SystemExit(f"model identity mismatch: {actual}")
    if not digest(ENGINE) == "4f8050039a1971542c34fee7098cbf5a656dd67db252a5ef8eb28bbfb91f1bca":
        raise SystemExit("search engine differs from frozen baseline executable")
    OUT.mkdir(parents=True)
    cases = fixed_positions()
    plan = {
        "protocol": "matched_architecture_timing_v1", "created_local": time.strftime("%Y-%m-%d %H:%M:%S%z"),
        "gpu_before": gpu_info(), "models": {name: {"path": str(path), "sha256": actual[name]}
                                                 for name, path in MODELS.items()},
        "engine": str(ENGINE), "engine_sha256": digest(ENGINE),
        "rulespec_sha256": digest(RULES), "cases": cases,
        "fixed_simulations": SIMULATIONS, "movetime_ms": MOVETIME_MS, "trials": TRIALS,
        "search": {"worlds": 1, "graph_depth": 16, "recursive_q": True,
                   "batch_rounds": 32, "tensorrt_fp16": True, "cuda_graph": True,
                   "fixed_batch": 32, "io_binding": True},
        "production_and_frozen_baseline_modified": False,
    }
    (OUT / "plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    cache_root = Path(r"D:\JieqiArchitectureTiming20261125")
    rows = []
    identities = {}
    run_meta = {}
    for mode in ("fixed4096", "movetime1000"):
        result = run_mode(mode, cases, cache_root, TRIALS)
        run_meta[mode] = result["meta"]
        for row in result["rows"]:
            key = (mode, row["case_id"], row["trial"])
            old = identities.get(key)
            current = (row["root_input_sha256"], row["legal_sha256"], row["public_fen_sha256"])
            if old is not None and old != current:
                raise RuntimeError(f"root position mismatch for {key}: {old} != {current}")
            identities[key] = current
            rows.append(row)
    summary, comparisons = summarize(rows)
    if not all(x["position_identity_match"] for x in comparisons.values()):
        raise RuntimeError("matched root identity check failed")
    result = {"state": "COMPLETE", "plan": plan, "run_meta": run_meta,
              "summary": summary, "comparisons": comparisons, "rows": rows,
              "gpu_after": gpu_info(), "cache_root": str(cache_root)}
    (OUT / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_report(OUT / "report.md", plan, summary, comparisons)
    print(json.dumps({"state": result["state"], "gpu_before": plan["gpu_before"],
                      "gpu_after": result["gpu_after"], "comparisons": comparisons,
                      "report": str(OUT / "report.md")}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
