#!/usr/bin/env python3
"""Compare trained NBT2 exports with and without flattened token GEMMs."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
TOOLS = ROOT / "search/tools"
sys.path.insert(0, str(TOOLS))
import benchmark_trained_nbt_packed_lowering as common

OUT = ROOT / "search/experiments/nbt2_flatten_token_gemm_trt_20261125_v3"
PACKED = ROOT / "search/experiments/nbt2_trt_export_optimization_20261125_v7/candidate_packed.onnx"
PACKED_SHA256 = "05f29a2bc98410bc92a1bfcc423aa2b49c118e7039c149e39e56ca78160d301e"
PREVIOUS_OUT = ROOT / "search/experiments/nbt2_flatten_token_gemm_trt_20261125_v2"
PACKED_FLATTENED = PREVIOUS_OUT / "candidate_packed_flatten_token_gemm.onnx"
PACKED_FLATTENED_SHA256 = "33005f59f81cc9fb5041cadf75e287819129f55fe94d9919470314e0322533c0"
SOURCE_CACHE = Path(r"D:\JieqiNBT2FlattenTokenGemm20261125_v2") / "ort_trt"
CACHE_ROOT = Path(r"D:\JieqiNBT2FlattenTokenGemm20261125_v3") / "ort_trt"
SEED_ENGINE_SHA256 = {
    "original": "98e19292b52fbbcad9efd5caf09e5dd13b0f19ff79d0cd557b2b36c25cf3135d",
    "packed": "5f6ef5f08d9b64d59f7d140e6b479fc6b072957e1a6315eec0aeda225fcf419d",
    "packed_flattened": "648fd56bc25074f98450d5c0c246f6a3ea0ab9002c23dabd88223c8d406885b7",
}
BATCH = common.BATCH
WARMUPS = 24
REPEATS = 120


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def timing(values):
    ordered = sorted(values)
    return {"p50_ms": statistics.median(values), "mean_ms": statistics.mean(values),
            "p90_ms": ordered[int((len(ordered) - 1) * .9)], "runs": len(values)}


def gpu_info():
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.used,utilization.gpu,temperature.gpu",
         "--format=csv,noheader,nounits"], capture_output=True, text=True,
        timeout=10, check=True)
    return result.stdout.strip()


def stage_flattened(onnx):
    output = OUT / "candidate_packed_flatten_token_gemm.onnx"
    if digest(PACKED_FLATTENED) != PACKED_FLATTENED_SHA256:
        raise RuntimeError("validated flattened ONNX identity changed")
    shutil.copy2(PACKED_FLATTENED, output)
    onnx.checker.check_model(onnx.load(str(output), load_external_data=False))
    return output


def graph_summary(onnx, path):
    graph = onnx.load(str(path), load_external_data=False).graph
    counts = {}
    for node in graph.node:
        counts[node.op_type] = counts.get(node.op_type, 0) + 1
    return {"node_count": len(graph.node), "op_counts": dict(sorted(counts.items()))}


def engine_summary(trt, name, cache):
    files = sorted((cache / name / "engine").glob("*.engine"))
    if not files:
        raise RuntimeError(f"expected one engine for {name}: {files}")
    selected = max(files, key=lambda path: path.stat().st_mtime_ns)
    runtime = trt.Runtime(trt.Logger(trt.Logger.ERROR))
    engine = runtime.deserialize_cuda_engine(selected.read_bytes())
    if engine is None:
        raise RuntimeError(f"failed to deserialize {selected}")
    info = json.loads(engine.create_engine_inspector().get_engine_information(
        trt.LayerInformationFormat.JSON))
    names = info["Layers"]
    return {"path": str(selected), "sha256": digest(selected),
            "bytes": selected.stat().st_size, "layer_count": engine.num_layers,
            "gemm_mha_v2_layers": sum("_gemm_mha_v2" in name.lower() for name in names),
            "reformat_layers": sum("reformatting copynode" in name.lower() for name in names),
            "other_cached_engines": [{"path": str(path), "sha256": digest(path)}
                                      for path in files if path != selected]}


def seed_reference_caches():
    CACHE_ROOT.mkdir(parents=True, exist_ok=False)
    for source_name, target_name in (("original", "original"),
                                     ("packed", "packed"),
                                     ("packed_flattened", "packed_flattened")):
        source = SOURCE_CACHE / source_name
        engines = sorted((source / "engine").glob("*.engine"))
        if not engines:
            raise RuntimeError(f"reference engine identity mismatch for {source_name}: {engines}")
        active = max(engines, key=lambda path: path.stat().st_mtime_ns)
        if digest(active) != SEED_ENGINE_SHA256[source_name]:
            raise RuntimeError(f"active reference engine identity mismatch for {source_name}: {active}")
        target = CACHE_ROOT / target_name
        (target / "engine").mkdir(parents=True)
        shutil.copy2(active, target / "engine" / active.name)
        profile = active.with_suffix(".profile")
        if profile.is_file():
            shutil.copy2(profile, target / "engine" / profile.name)
        timing_cache = source / "timing.cache"
        if timing_cache.is_dir():
            shutil.copytree(timing_cache, target / "timing.cache")
        copied = sorted((target / "engine").glob("*.engine"))
        if len(copied) != 1 or digest(copied[0]) != SEED_ENGINE_SHA256[source_name]:
            raise RuntimeError(f"reference engine cache copy failed for {source_name}")


def main():
    if OUT.exists():
        raise SystemExit(f"output exists: {OUT}")
    if CACHE_ROOT.parent.exists():
        raise SystemExit(f"TensorRT cache root exists: {CACHE_ROOT.parent}")
    if digest(PACKED) != PACKED_SHA256:
        raise RuntimeError("previously validated packed ONNX identity changed")
    expected = {"checkpoint": common.EXPECTED["checkpoint"],
                "original_onnx": common.EXPECTED["original_onnx"],
                "search_engine": common.EXPECTED["engine"]}
    paths_to_check = {"checkpoint": common.CHECKPOINT,
                      "original_onnx": common.ORIGINAL,
                      "search_engine": common.ENGINE}
    actual = {name: digest(path) for name, path in paths_to_check.items()}
    if actual != expected:
        raise RuntimeError(f"input identity mismatch: {actual}")
    OUT.mkdir(parents=True)

    dll_paths = [Path(r"D:\JieqiTensorRT_ort1202\runtime\tensorrt_libs"),
                 Path(r"D:\cuda_dll"),
                 Path(r"C:\Users\64907\anaconda3\envs\jieqi\Lib\site-packages\torch\lib"),
                 Path(r"C:\Users\64907\anaconda3\envs\jieqi\Lib\site-packages\onnxruntime\capi")]
    dll_handles = [os.add_dll_directory(str(path)) for path in dll_paths if path.is_dir()]
    os.environ["PATH"] = os.pathsep.join(str(path) for path in dll_paths if path.is_dir()) + os.pathsep + os.environ.get("PATH", "")

    import numpy as np
    import onnx
    import tensorrt as trt
    import torch
    import onnxruntime as ort

    if not torch.cuda.is_available() or torch.cuda.get_device_name(0) != "NVIDIA GeForce RTX 3060":
        raise RuntimeError("expected local RTX 3060")
    if "TensorrtExecutionProvider" not in ort.get_available_providers():
        raise RuntimeError(f"TensorRT EP unavailable: {ort.get_available_providers()}")
    torch.set_num_threads(2)

    flattened = stage_flattened(onnx)
    observations = common.make_observations(np)
    inputs = common.batch_inputs(observations, np)
    models = {"original": common.ORIGINAL, "packed": PACKED, "packed_flattened": flattened}

    cpu_sessions = {name: ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
                    for name, path in models.items()}
    cpu_outputs = {name: session.run(None, {"board": inputs["board"],
                                            "global_features": inputs["global_features"]})
                   for name, session in cpu_sessions.items()}
    del cpu_sessions
    cpu_parity = {}
    for name in ("packed", "packed_flattened"):
        cpu_parity[name] = {
            "value_max_abs_vs_original": common.max_abs(cpu_outputs[name][0], cpu_outputs["original"][0]),
            "policy_logits_max_abs_vs_original": common.max_abs(cpu_outputs[name][1], cpu_outputs["original"][1]),
            "policy_top1_match_fraction": float(np.mean(
                np.argmax(cpu_outputs[name][1], axis=1) == np.argmax(cpu_outputs["original"][1], axis=1))),
        }
        if (cpu_parity[name]["value_max_abs_vs_original"] > 2e-5 or
                cpu_parity[name]["policy_logits_max_abs_vs_original"] > 2e-4):
            raise RuntimeError(f"CPU export parity failed for {name}: {cpu_parity[name]}")

    seed_reference_caches()
    sessions, bindings, outputs, startup = {}, {}, {}, {}
    for name, path in models.items():
        session, binding, value, policy, startup[name], _ = common.ort_session(
            ort, torch, np, path, name, CACHE_ROOT, inputs)
        sessions[name], bindings[name], outputs[name] = session, binding, (value, policy)

    warmup_finite = {}
    names = tuple(models)
    for trial in range(WARMUPS):
        order = names[trial % len(names):] + names[:trial % len(names)]
        for name in order:
            result = common.execute_bound(sessions[name], bindings[name], *outputs[name])
            warmup_finite[name] = all(np.isfinite(output).all() for output in result)
    if not all(warmup_finite.values()):
        raise RuntimeError(f"non-finite TensorRT warmup output: {warmup_finite}")

    gpu_before = gpu_info()
    latency = {name: [] for name in models}
    gpu_parity = {}
    for trial in range(REPEATS):
        offset = trial % len(names)
        order = names[offset:] + names[:offset]
        for name in order:
            started = time.perf_counter()
            result = common.execute_bound(sessions[name], bindings[name], *outputs[name])
            latency[name].append((time.perf_counter() - started) * 1000)
            if trial == 0:
                gpu_parity[name] = {
                    "value_max_abs_vs_own_cpu": common.max_abs(result[0], cpu_outputs[name][0]),
                    "policy_logits_max_abs_vs_own_cpu": common.max_abs(result[1], cpu_outputs[name][1]),
                    "policy_top1_match_fraction": float(np.mean(
                        np.argmax(result[1], axis=1) == np.argmax(cpu_outputs[name][1], axis=1))),
                    "all_finite": all(np.isfinite(output).all() for output in result),
                }
                if not gpu_parity[name]["all_finite"]:
                    raise RuntimeError(f"non-finite TensorRT output: {name}")

    gpu_after = gpu_info()
    summaries = {name: timing(values) for name, values in latency.items()}
    engines = {name: engine_summary(trt, name, CACHE_ROOT) for name in models}
    graph_shapes = {name: graph_summary(onnx, path) for name, path in models.items()}
    result = {
        "state": "COMPLETE", "protocol": "nbt2_flatten_token_gemm_trt_v1",
        "gpu_before_timed_runs": gpu_before, "gpu_after_timed_runs": gpu_after,
        "torch": torch.__version__, "cuda": torch.version.cuda,
        "onnxruntime": ort.__version__, "tensorrt": trt.__version__,
        "batch": BATCH, "warmups_per_model": WARMUPS, "repeats_per_model": REPEATS,
        "input_positions": [{k: row[k] for k in ("id", "game_id", "seed", "ply", "phase", "feature_sha256", "legal_count")}
                             for row in observations],
        "input_batch_ids": inputs["row_ids"], "input_seed": common.SEED,
        "cpu_export_parity": cpu_parity, "gpu_vs_cpu_parity": gpu_parity,
        "latency": summaries,
        "speedup_vs_original": {name: summaries["original"]["p50_ms"] / summaries[name]["p50_ms"]
                                for name in ("packed", "packed_flattened")},
        "speedup_flattened_vs_packed": summaries["packed"]["p50_ms"] / summaries["packed_flattened"]["p50_ms"],
        "startup_ms": startup, "onnx_graphs": graph_shapes, "engines": engines,
        "cache_root": str(CACHE_ROOT),
        "cache_seed": {"source": str(SOURCE_CACHE), "copied_engine_sha256": SEED_ENGINE_SHA256},
        "identities": {**actual, "packed_onnx": digest(PACKED), "flattened_onnx": digest(flattened)},
        "production_search_and_frozen_baseline_modified": False,
        "promotion": "benchmark only; no runtime or production model changed",
    }
    (OUT / "summary.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"state": result["state"], "cpu_export_parity": cpu_parity,
                      "latency": summaries, "speedup": result["speedup_flattened_vs_packed"],
                      "engines": {name: {key: data[key] for key in ("layer_count", "gemm_mha_v2_layers", "reformat_layers")}
                                  for name, data in engines.items()},
                      "summary": str(OUT / "summary.json")}, indent=2, ensure_ascii=False), flush=True)
    del dll_handles


if __name__ == "__main__":
    main()
