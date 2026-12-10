#!/usr/bin/env python3
"""Compare trained NBT2 dynamic and fixed-batch packed ONNX exports on TRT."""
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
TOOLS = ROOT / "search/tools"
sys.path.insert(0, str(TOOLS))
import benchmark_trained_nbt_packed_lowering as common

OUT = ROOT / "search/experiments/nbt2_static_batch32_trt_20261125"
CACHE_ROOT = common.RUNTIME_ROOT / "ort_trt"
BATCH = common.BATCH
WARMUPS = 24
REPEATS = 80


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def timing(values):
    return {"p50_ms": statistics.median(values), "mean_ms": statistics.mean(values),
            "p90_ms": sorted(values)[int((len(values) - 1) * .9)], "runs": len(values)}


def export_models(torch, onnx):
    import sys
    sys.path.insert(0, str(TOOLS))
    from network_model_factory import load_checkpoint_model
    from nbt_inference_export import FrozenNBTExport
    from train_cnn_v2_candidate import export_policy_onnx

    checkpoint = torch.load(common.CHECKPOINT, map_location="cpu", weights_only=False)
    model = load_checkpoint_model(checkpoint, "cpu").eval()
    packed = FrozenNBTExport(model, packed=True).cpu().eval()
    dynamic_path = OUT / "candidate_packed_dynamic.onnx"
    static_path = OUT / "candidate_packed_static_b32.onnx"
    export_policy_onnx(packed, dynamic_path, torch.device("cpu"))
    board = torch.zeros((BATCH, 18, 10, 9), dtype=torch.float32)
    global_features = torch.zeros((BATCH, 20), dtype=torch.float32)
    torch.onnx.export(
        packed, (board, global_features), str(static_path),
        input_names=["board", "global_features"],
        output_names=["value_probability", "policy_logits"],
        opset_version=17, dynamo=False,
    )
    for path in (dynamic_path, static_path):
        onnx.checker.check_model(onnx.load(str(path), load_external_data=False))
    shapes = {}
    for path in (dynamic_path, static_path):
        graph = onnx.load(str(path), load_external_data=False).graph
        shapes[path.name] = {
            "inputs": {v.name: [d.dim_value or d.dim_param for d in v.type.tensor_type.shape.dim]
                       for v in graph.input},
            "outputs": {v.name: [d.dim_value or d.dim_param for d in v.type.tensor_type.shape.dim]
                        for v in graph.output},
        }
    return dynamic_path, static_path, shapes


def engine_summary(trt, name, cache):
    import json as json_module
    files = sorted((cache / name / "engine").glob("*.engine"))
    if len(files) != 1:
        raise RuntimeError(f"expected one engine for {name}: {files}")
    runtime = trt.Runtime(trt.Logger(trt.Logger.ERROR))
    engine = runtime.deserialize_cuda_engine(files[0].read_bytes())
    if engine is None:
        raise RuntimeError(f"failed to deserialize {files[0]}")
    info = json_module.loads(engine.create_engine_inspector().get_engine_information(
        trt.LayerInformationFormat.JSON))
    names = info["Layers"]
    return {"path": str(files[0]), "sha256": sha(files[0]), "bytes": files[0].stat().st_size,
            "layer_count": engine.num_layers,
            "gemm_mha_v2_layers": sum("_gemm_mha_v2" in n.lower() for n in names),
            "reformat_layers": sum("reformatting copynode" in n.lower() for n in names)}


def main():
    if OUT.exists():
        raise SystemExit(f"output exists: {OUT}")
    if sha(common.CHECKPOINT) != common.EXPECTED["checkpoint"]:
        raise RuntimeError("trained NBT2 checkpoint hash changed")
    if sha(common.ORIGINAL) != common.EXPECTED["original_onnx"]:
        raise RuntimeError("original NBT2 ONNX hash changed")
    if sha(common.ENGINE) != common.EXPECTED["engine"]:
        raise RuntimeError("frozen search engine hash changed")
    OUT.mkdir(parents=True)
    paths = [Path(r"D:\JieqiTensorRT_ort1202\runtime\tensorrt_libs"),
             Path(r"D:\cuda_dll"),
             Path(r"C:\Users\64907\anaconda3\envs\jieqi\Lib\site-packages\torch\lib"),
             Path(r"C:\Users\64907\anaconda3\envs\jieqi\Lib\site-packages\onnxruntime\capi")]
    dll_handles = [os.add_dll_directory(str(p)) for p in paths if p.is_dir()]
    os.environ["PATH"] = os.pathsep.join(str(p) for p in paths if p.is_dir()) + os.pathsep + os.environ.get("PATH", "")

    import numpy as np
    import onnx
    import tensorrt as trt
    import torch
    import onnxruntime as ort
    if not torch.cuda.is_available() or torch.cuda.get_device_name(0) != "NVIDIA GeForce RTX 3060":
        raise RuntimeError("expected RTX 3060")
    if "TensorrtExecutionProvider" not in ort.get_available_providers():
        raise RuntimeError(f"TensorRT EP unavailable: {ort.get_available_providers()}")
    torch.set_num_threads(2)

    dynamic_path, static_path, graph_shapes = export_models(torch, onnx)
    positions = common.make_observations(np)
    inputs = common.batch_inputs(positions, np)
    models = {"original": common.ORIGINAL, "packed_dynamic": dynamic_path,
              "packed_static": static_path}
    cpu_outputs = {}
    for name, path in models.items():
        session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        cpu_outputs[name] = session.run(None, {"board": inputs["board"],
                                               "global_features": inputs["global_features"]})
    parity = {}
    for name in ("packed_dynamic", "packed_static"):
        parity[name] = {
            "value_max_abs_vs_original": common.max_abs(cpu_outputs[name][0], cpu_outputs["original"][0]),
            "policy_logits_max_abs_vs_original": common.max_abs(cpu_outputs[name][1], cpu_outputs["original"][1]),
            "policy_top1_match_fraction": float(np.mean(
                np.argmax(cpu_outputs[name][1], axis=1) == np.argmax(cpu_outputs["original"][1], axis=1))),
        }
        if parity[name]["value_max_abs_vs_original"] > 2e-5 or parity[name]["policy_logits_max_abs_vs_original"] > 2e-4:
            raise RuntimeError(f"CPU export parity failed for {name}: {parity[name]}")

    sessions, bindings, outputs = {}, {}, {}
    startup = {}
    for name, path in models.items():
        session, binding, value, policy, startup[name], _ = common.ort_session(
            ort, torch, np, path, name, CACHE_ROOT, inputs)
        sessions[name], bindings[name], outputs[name] = session, binding, (value, policy)
    warmup_outputs = {}
    for i in range(WARMUPS):
        order = ("original", "packed_dynamic", "packed_static")
        if i % 2:
            order = tuple(reversed(order))
        for name in order:
            result = common.execute_bound(sessions[name], bindings[name], *outputs[name])
            if i == 0:
                warmup_outputs[name] = result
    if any(not np.isfinite(a).all() for pair in warmup_outputs.values() for a in pair):
        raise RuntimeError("non-finite output during TRT warmup")

    gpu_parity = {}
    latency = {name: [] for name in models}
    for trial in range(REPEATS):
        order = ("original", "packed_dynamic", "packed_static")
        if trial % 2:
            order = tuple(reversed(order))
        for name in order:
            begin = time.perf_counter()
            result = common.execute_bound(sessions[name], bindings[name], *outputs[name])
            latency[name].append((time.perf_counter() - begin) * 1000)
            if trial == 0:
                gpu_parity[name] = {
                    "value_max_abs_vs_own_cpu": common.max_abs(result[0], cpu_outputs[name][0]),
                    "policy_logits_max_abs_vs_own_cpu": common.max_abs(result[1], cpu_outputs[name][1]),
                    "legal_top1_match_fraction": float(np.mean(
                        np.argmax(result[1], axis=1) == np.argmax(cpu_outputs[name][1], axis=1))),
                }

    engines = {name: engine_summary(trt, name, CACHE_ROOT) for name in models}
    latency_summary = {name: timing(values) for name, values in latency.items()}
    result = {
        "state": "COMPLETE", "protocol": "nbt2_dynamic_vs_static_batch32_trt_v1",
        "gpu": common.gpu_info(), "torch": torch.__version__, "cuda": torch.version.cuda,
        "onnxruntime": ort.__version__, "tensorrt": trt.__version__,
        "batch": BATCH, "warmups": WARMUPS, "repeats": REPEATS,
        "input_positions": [{k: row[k] for k in ("id", "game_id", "seed", "ply", "phase", "feature_sha256", "legal_count")}
                             for row in positions],
        "input_batch_ids": inputs["row_ids"], "input_seed": common.SEED,
        "graph_shapes": graph_shapes, "cpu_export_parity": parity,
        "gpu_vs_cpu_parity": gpu_parity, "latency": latency_summary,
        "speedup_vs_dynamic": {
            "packed_dynamic_vs_original": latency_summary["original"]["p50_ms"] /
                latency_summary["packed_dynamic"]["p50_ms"],
            "packed_static_vs_original": latency_summary["original"]["p50_ms"] /
                latency_summary["packed_static"]["p50_ms"],
            "packed_static_vs_packed_dynamic": latency_summary["packed_dynamic"]["p50_ms"] /
                latency_summary["packed_static"]["p50_ms"],
        },
        "engines": engines, "cache_root": str(CACHE_ROOT),
        "identities": {"checkpoint_sha256": sha(common.CHECKPOINT),
                       "original_onnx_sha256": sha(common.ORIGINAL),
                       "packed_dynamic_sha256": sha(dynamic_path),
                       "packed_static_sha256": sha(static_path),
                       "search_sha256": sha(common.ENGINE)},
        "champion_and_frozen_baseline_modified": False,
    }
    (OUT / "summary.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"state": result["state"], "cpu_export_parity": parity,
                      "latency": latency_summary, "speedup": result["speedup_vs_dynamic"],
                      "engines": {k: {kk: v[kk] for kk in ("layer_count", "gemm_mha_v2_layers", "reformat_layers")}
                                  for k, v in engines.items()},
                      "summary": str(OUT / "summary.json")}, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
