#!/usr/bin/env python3
"""Benchmark standard and nested CNN ONNX models with ORT TensorRT EP."""
from __future__ import annotations

import argparse
import gc
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np


def percentile(values: list[float], p: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int((len(ordered) - 1) * p))]


def measure(session, inputs: dict[str, np.ndarray], warmups: int, repeats: int) -> dict[str, float]:
    for _ in range(warmups):
        session.run(None, inputs)
    values = []
    for _ in range(repeats):
        start = time.perf_counter()
        session.run(None, inputs)
        values.append((time.perf_counter() - start) * 1000.0)
    return {
        "p50_ms": statistics.median(values),
        "p90_ms": percentile(values, 0.90),
        "positions_per_second": len(next(iter(inputs.values()))) * 1000.0 / statistics.median(values),
    }


def profile_providers(path: Path) -> tuple[dict[str, int], int]:
    events = json.loads(path.read_text(encoding="utf-8"))
    counts: dict[str, int] = {}
    node_events = 0
    for event in events:
        if event.get("cat") != "Node":
            continue
        provider = event.get("args", {}).get("provider")
        if provider:
            counts[provider] = counts.get(provider, 0) + 1
            node_events += 1
    return counts, node_events


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--onnx-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--runtime-dir", type=Path, required=True)
    parser.add_argument("--cuda-dll-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--batches", default="12,32")
    parser.add_argument("--depths", default="6,12,18")
    parser.add_argument("--kinds", default="standard,nested")
    parser.add_argument("--cuda-graphs", default="1")
    parser.add_argument("--precision", choices=("fp16", "fp32"), default="fp16")
    parser.add_argument("--warmups", type=int, default=12)
    parser.add_argument("--repeats", type=int, default=50)
    parser.add_argument("--workspace-gb", type=float, default=2.0)
    args = parser.parse_args()

    out = args.out.resolve()
    if out.exists():
        parser.error(f"output directory already exists: {out}")
    out.mkdir(parents=True)

    import os

    dll_handles = []
    dll_paths = []
    for path in (args.runtime_dir.resolve(), args.cuda_dll_dir.resolve()):
        if not path.is_dir():
            parser.error(f"DLL directory does not exist: {path}")
        dll_paths.append(str(path))
        dll_handles.append(os.add_dll_directory(str(path)))
    for dll in args.runtime_dir.resolve().rglob("nvinfer*.dll"):
        dll_paths.append(str(dll.parent))
        dll_handles.append(os.add_dll_directory(str(dll.parent)))
    os.environ["PATH"] = os.pathsep.join(dll_paths) + os.pathsep + os.environ.get("PATH", "")

    import onnx
    import onnxruntime as ort

    available = ort.get_available_providers()
    if "TensorrtExecutionProvider" not in available:
        raise RuntimeError(f"TensorRT EP unavailable: {available}")
    if "CUDAExecutionProvider" not in available:
        raise RuntimeError(f"CUDA EP unavailable: {available}")

    batches = [int(item) for item in args.batches.split(",") if item]
    if not batches or any(batch < 1 for batch in batches):
        parser.error("batches must be positive integers")
    cache_root = args.cache_dir.resolve()
    cache_root.mkdir(parents=True, exist_ok=True)
    profile_root = args.runtime_dir.resolve().parent.parent / "profiles"
    profile_root.mkdir(parents=True, exist_ok=True)
    timing_cache = cache_root / "tensorrt_timing.cache"
    depths = [int(item) for item in args.depths.split(",") if item]
    kinds = [item for item in args.kinds.split(",") if item]
    cuda_graphs = [item == "1" for item in args.cuda_graphs.split(",") if item]
    if not depths or any(depth < 1 for depth in depths):
        parser.error("depths must be positive integers")
    if any(kind not in ("standard", "nested") for kind in kinds):
        parser.error("kinds must be selected from standard,nested")
    if not cuda_graphs:
        parser.error("cuda-graphs must contain 0, 1, or both")
    models = [(kind, depth) for depth in depths for kind in kinds]
    precision_key = f"tensorrt_{args.precision}"
    results = []
    rng = np.random.default_rng(20261118)

    for kind, depth in models:
        key = f"{kind}_128x{depth}"
        model_path = args.onnx_dir / f"random_{key}.onnx"
        if not model_path.is_file():
            raise FileNotFoundError(model_path)
        model = onnx.load(str(model_path), load_external_data=False)
        input_shapes = {
            value.name: [int(dim.dim_value) if dim.dim_value else None
                         for dim in value.type.tensor_type.shape.dim]
            for value in model.graph.input
        }
        global_input = next(name for name, shape in input_shapes.items() if len(shape) == 2)
        global_dim = input_shapes[global_input][1]
        if global_dim is None:
            raise ValueError(f"dynamic global feature dimension in {model_path}")

        for batch in batches:
            board = rng.random((batch, 18, 10, 9), dtype=np.float32)
            global_features = rng.random((batch, global_dim), dtype=np.float32)
            inputs = {"board": board, global_input: global_features}

            cuda_options = ort.SessionOptions()
            cuda_options.intra_op_num_threads = 1
            cuda_options.inter_op_num_threads = 1
            cuda_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            cuda_options.log_severity_level = 3
            cuda_session = ort.InferenceSession(
                str(model_path), cuda_options,
                providers=[("CUDAExecutionProvider", {"device_id": 0, "use_tf32": 0}),
                           "CPUExecutionProvider"],
            )
            reference = cuda_session.run(None, inputs)
            cuda_timing_before = measure(cuda_session, inputs, args.warmups, args.repeats)
            del cuda_session
            gc.collect()

            shape = f"board:{batch}x18x10x9,{global_input}:{batch}x{global_dim}"
            model_cache = cache_root / f"{key}_b{batch}"
            model_cache.mkdir(exist_ok=True)
            for cuda_graph in cuda_graphs:
                trt_options = {
                    "device_id": "0",
                    "trt_fp16_enable": args.precision == "fp16",
                    "trt_cuda_graph_enable": cuda_graph,
                    "trt_engine_cache_enable": True,
                    "trt_engine_cache_path": str(model_cache),
                    "trt_timing_cache_enable": True,
                    "trt_timing_cache_path": str(timing_cache),
                    "trt_max_workspace_size": str(int(args.workspace_gb * (1024 ** 3))),
                    "trt_builder_optimization_level": "5",
                    "trt_profile_min_shapes": shape,
                    "trt_profile_opt_shapes": shape,
                    "trt_profile_max_shapes": shape,
                }
                options = ort.SessionOptions()
                options.intra_op_num_threads = 1
                options.inter_op_num_threads = 1
                options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                options.log_severity_level = 3
                options.enable_profiling = True
                options.profile_file_prefix = str(profile_root / f"profile_{key}_b{batch}_graph{int(cuda_graph)}")
                start = time.perf_counter()
                session = ort.InferenceSession(
                    str(model_path), options,
                    providers=[("TensorrtExecutionProvider", trt_options),
                               ("CUDAExecutionProvider", {"device_id": 0, "use_tf32": 0}),
                               "CPUExecutionProvider"],
                )
                startup_ms = (time.perf_counter() - start) * 1000.0
                actual_outputs = session.run(None, inputs)
                reference_policy = reference[1]
                actual_policy = actual_outputs[1]
                reference_top10 = np.argpartition(reference_policy, -10, axis=1)[:, -10:]
                actual_top10 = np.argpartition(actual_policy, -10, axis=1)[:, -10:]
                top10_overlap = np.mean([
                    len(set(reference_top10[index]).intersection(actual_top10[index])) / 10.0
                    for index in range(len(reference_top10))
                ])
                error = {
                    "value_max_abs": float(np.max(np.abs(actual_outputs[0] - reference[0]))),
                    "policy_max_abs": float(np.max(np.abs(actual_outputs[1] - reference[1]))),
                    "value_mean_abs": float(np.mean(np.abs(actual_outputs[0] - reference[0]))),
                    "policy_mean_abs": float(np.mean(np.abs(actual_outputs[1] - reference[1]))),
                    "policy_top1_match_rate": float(np.mean(
                        np.argmax(actual_policy, axis=1) == np.argmax(reference_policy, axis=1)
                    )),
                    "policy_top10_overlap_rate": float(top10_overlap),
                }
                trt_timing = measure(session, inputs, args.warmups, args.repeats)
                profile_path = Path(session.end_profiling())
                provider_counts, provider_node_events = profile_providers(profile_path)
                has_trt = provider_counts.get("TensorrtExecutionProvider", 0) > 0
                active_providers = session.get_providers()
                del session
                gc.collect()
                cuda_after_options = ort.SessionOptions()
                cuda_after_options.intra_op_num_threads = 1
                cuda_after_options.inter_op_num_threads = 1
                cuda_after_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                cuda_after_options.log_severity_level = 3
                cuda_after_session = ort.InferenceSession(
                    str(model_path), cuda_after_options,
                    providers=[("CUDAExecutionProvider", {"device_id": 0, "use_tf32": 0}),
                               "CPUExecutionProvider"],
                )
                cuda_timing_after = measure(cuda_after_session, inputs, args.warmups, args.repeats)
                del cuda_after_session
                gc.collect()
                cuda_reference_p50 = statistics.median([
                    cuda_timing_before["p50_ms"], cuda_timing_after["p50_ms"]
                ])
                record = {
                    "model": key,
                    "batch": batch,
                    "cuda_graph_enabled": cuda_graph,
                    "providers": active_providers,
                    "tensorrt_node_events": provider_counts.get("TensorrtExecutionProvider", 0),
                    "provider_node_events": provider_node_events,
                    "provider_event_counts": provider_counts,
                    "trt_session_startup_ms": startup_ms,
                    "cuda_before_tensorrt": cuda_timing_before,
                    "cuda": cuda_timing_after,
                    "cuda_reference_p50_ms": cuda_reference_p50,
                    precision_key: trt_timing,
                    "speedup_vs_cuda": cuda_reference_p50 / trt_timing["p50_ms"],
                    "precision_error_vs_cuda": error,
                    "engine_cache_files": [
                        {"name": p.name, "bytes": p.stat().st_size}
                        for p in model_cache.iterdir() if p.is_file()
                    ],
                    "real_tensorrt_execution": has_trt,
                }
                results.append(record)
                print(json.dumps(record, ensure_ascii=True), flush=True)
                if not has_trt:
                    print(f"WARNING: {key} batch {batch} graph={cuda_graph} had no TensorRT node events", file=sys.stderr)

    result = {
        "schema": f"jieqi_nested_tensorrt_{args.precision}_benchmark_v1",
        "date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "onnxruntime_version": ort.__version__,
        "available_providers": available,
        "gpu": "NVIDIA GeForce RTX 3060",
        "precision": f"TensorRT {args.precision.upper()} mode (FP16 {'enabled' if args.precision == 'fp16' else 'disabled'}); CUDA FP32 reference and fallback",
        "precision_note": ("ORT TensorRT EP exposes FP16 enable/disable but no TF32-disable option; FP32 mode here means FP16 disabled and may use TensorRT FP32/TF32 tactics." if args.precision == "fp32" else "TensorRT FP16 enabled."),
        "batch_profiles": "Each TensorRT engine uses an exact fixed batch min=opt=max profile.",
        "cuda_graph_modes": sorted({item["cuda_graph_enabled"] for item in results}),
        "optimizations": ["ORT_ENABLE_ALL", args.precision.upper(), "fixed exact-batch profiles", "engine cache",
                          "timing cache", "TensorRT builder optimization level 5",
                          "2 GiB workspace",
                          "TensorRT CUDA Graph " + ("on/off ablation" if len(cuda_graphs) > 1 else
                                                     ("enabled" if cuda_graphs[0] else "disabled"))],
        "warmups": args.warmups,
        "repeats": args.repeats,
        "results": results,
    }
    (out / "benchmark.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    rows = [
        f"# TensorRT {args.precision.upper()}: Standard vs Nested CNN",
        "",
        f"Date: {result['date']}",
        f"ORT: {ort.__version__}; GPU: NVIDIA GeForce RTX 3060",
        "",
        f"TensorRT uses exact fixed-batch profiles, {args.precision.upper()} mode, engine/timing caches, and builder optimization level 5. CUDA is the FP32 baseline and fallback. CUDA p50 is measured immediately before and after each TensorRT case; speedup uses the median of those two p50 values. A run counts only when ORT profiling records TensorRT node events.",
        result["precision_note"],
        "",
        "| Model | Batch | CUDA Graph | CUDA before p50 ms | CUDA after p50 ms | TRT p50 ms | Speedup vs bracket | TRT events | Startup ms | Policy max abs error | Top-1 match | Top-10 overlap |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for item in results:
        rows.append(
            f"| {item['model']} | {item['batch']} | {item['cuda_graph_enabled']} | "
            f"{item['cuda_before_tensorrt']['p50_ms']:.3f} | {item['cuda']['p50_ms']:.3f} | "
            f"{item[precision_key]['p50_ms']:.3f} | {item['speedup_vs_cuda']:.2f}x | "
            f"{item['tensorrt_node_events']} | {item['trt_session_startup_ms']:.0f} | "
            f"{item['precision_error_vs_cuda']['policy_max_abs']:.6g} | "
            f"{item['precision_error_vs_cuda']['policy_top1_match_rate']:.3f} | "
            f"{item['precision_error_vs_cuda']['policy_top10_overlap_rate']:.3f} |"
        )
    rows += ["", "## Nested / Standard TRT Latency", "",
             "Ratio below 1.00 means the nested block was faster.", "",
             "| Outer blocks | Batch | Nested / standard p50 | Relative latency change |",
             "|---:|---:|---:|---:|"]
    by_model_batch = {(item["model"], item["batch"]): item for item in results}
    for depth in depths:
        for batch in batches:
            standard = by_model_batch[(f"standard_128x{depth}", batch)][precision_key]["p50_ms"]
            nested = by_model_batch[(f"nested_128x{depth}", batch)][precision_key]["p50_ms"]
            ratio = nested / standard
            rows.append(f"| {depth} | {batch} | {ratio:.3f}x | {(ratio - 1.0) * 100:+.1f}% |")
    rows += ["", "The comparison measures inference only. Random weights do not support conclusions about playing strength.", ""]
    (out / "report.md").write_text("\n".join(rows), encoding="utf-8")
    return 0 if all(item["real_tensorrt_execution"] for item in results) else 2


if __name__ == "__main__":
    raise SystemExit(main())
