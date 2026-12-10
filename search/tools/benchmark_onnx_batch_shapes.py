#!/usr/bin/env python3
"""Benchmark production ONNX latency at the graph search's dynamic batch sizes."""
import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort


def make_session(path: Path) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.log_severity_level = 4
    session = ort.InferenceSession(
        str(path), options,
        providers=[("CUDAExecutionProvider", {"use_tf32": 0}),
                   "CPUExecutionProvider"],
    )
    if "CUDAExecutionProvider" not in session.get_providers():
        raise RuntimeError(f"CUDA EP did not activate for {path}: {session.get_providers()}")
    return session


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fp32", type=Path, required=True)
    parser.add_argument("--fp16", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batches", default="1,8,10,12,16,24,32")
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--warmups", type=int, default=5)
    args = parser.parse_args()
    batches = [int(x) for x in args.batches.split(",")]
    if any(x < 1 or x > 32 for x in batches) or args.repeats < 5 or args.warmups < 1:
        parser.error("batches must be in 1..32; repeats >= 5; warmups >= 1")

    models = {"fp32": make_session(args.fp32.resolve()),
              "fp16": make_session(args.fp16.resolve())}
    rng = np.random.default_rng(20261114)
    timings = {}
    for batch in batches:
        inputs = {
            "board": rng.random((batch, 18, 10, 9), dtype=np.float32),
            "global_features": rng.random((batch, 20), dtype=np.float32),
        }
        elapsed = {name: [] for name in models}
        cold_ms = {}
        for name, session in models.items():
            started = time.perf_counter()
            session.run(None, inputs)
            cold_ms[name] = (time.perf_counter() - started) * 1000.0
        for _ in range(args.warmups):
            for session in models.values():
                session.run(None, inputs)
        for _ in range(args.repeats):
            for name, session in models.items():
                started = time.perf_counter()
                session.run(None, inputs)
                elapsed[name].append((time.perf_counter() - started) * 1000.0)
        timings[str(batch)] = {
            name: {
                "first_shape_ms": cold_ms[name],
                "median_ms": statistics.median(samples),
                "p10_ms": sorted(samples)[max(0, int(len(samples) * 0.1) - 1)],
                "p90_ms": sorted(samples)[min(len(samples) - 1,
                                                int(len(samples) * 0.9))],
                "positions_per_second": batch * 1000.0 / statistics.median(samples),
            }
            for name, samples in elapsed.items()
        }

    result = {
        "schema": "jieqi_onnx_batch_shape_benchmark_v1",
        "onnxruntime_version": ort.__version__,
        "providers": {name: session.get_providers() for name, session in models.items()},
        "fp32_model": str(args.fp32.resolve()),
        "fp16_model": str(args.fp16.resolve()),
        "warmups": args.warmups,
        "repeats": args.repeats,
        "batches": timings,
        "limitations": [
            "Synthetic inputs; this measures inference latency, not prediction quality.",
            "Python ORT timing may differ from the production C++ call path.",
        ],
    }
    args.out.resolve().parent.mkdir(parents=True, exist_ok=True)
    args.out.resolve().write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
