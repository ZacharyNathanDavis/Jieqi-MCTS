#!/usr/bin/env python3
"""Measure CUDA EP cold-shape tuning versus warm inference."""
import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort


def measure(model: Path, batch: int, algo: str, repeats: int) -> dict[str, object]:
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    provider = {"device_id": 0, "use_tf32": 0}
    if algo != "EXHAUSTIVE":
        provider["cudnn_conv_algo_search"] = algo
    session = ort.InferenceSession(
        str(model), options,
        providers=[("CUDAExecutionProvider", provider), "CPUExecutionProvider"],
    )
    if "CUDAExecutionProvider" not in session.get_providers():
        raise RuntimeError(f"CUDA EP did not activate: {session.get_providers()}")
    rng = np.random.default_rng(20261115 + batch)
    inputs = {
        "board": rng.random((batch, 18, 10, 9), dtype=np.float32),
        "global_features": rng.random((batch, 20), dtype=np.float32),
    }
    started = time.perf_counter()
    session.run(None, inputs)
    cold_ms = (time.perf_counter() - started) * 1000.0
    for _ in range(5):
        session.run(None, inputs)
    samples = []
    for _ in range(repeats):
        started = time.perf_counter()
        session.run(None, inputs)
        samples.append((time.perf_counter() - started) * 1000.0)
    return {
        "cold_ms": cold_ms,
        "warm_median_ms": statistics.median(samples),
        "warm_p90_ms": sorted(samples)[min(len(samples) - 1, int(len(samples) * .9))],
        "provider_options": session.get_provider_options()["CUDAExecutionProvider"],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batches", default="1,8,12,16,24,32")
    parser.add_argument("--repeats", type=int, default=20)
    args = parser.parse_args()
    if args.repeats < 5:
        raise SystemExit("repeats must be at least 5")
    batches = [int(value) for value in args.batches.split(",")]
    result = {
        "schema": "jieqi_ort_cudnn_cold_shape_v1",
        "onnxruntime": ort.__version__,
        "model": str(args.model.resolve()),
        "batches": batches,
        "algorithms": {},
    }
    for algo in ("EXHAUSTIVE", "HEURISTIC"):
        result["algorithms"][algo] = {
            str(batch): measure(args.model.resolve(), batch, algo, args.repeats)
            for batch in batches
        }
    args.out.resolve().parent.mkdir(parents=True, exist_ok=True)
    args.out.resolve().write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
