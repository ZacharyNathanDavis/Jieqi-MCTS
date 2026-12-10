#!/usr/bin/env python3
"""Convert and benchmark an observer-only CNN v2 ONNX model with FP16 internals."""
import argparse
import hashlib
import json
import statistics
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.transformers.float16 import convert_float_to_float16

from validate_network_v3_dataset import DTYPE, HEADER, RECORD_BYTES


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_inputs(dataset: Path, batch: int) -> dict[str, np.ndarray]:
    with dataset.open("rb") as source:
        values = HEADER.unpack(source.read(HEADER.size))
    if values[0] != b"JQ2D" or values[1] != 3 or values[6] != RECORD_BYTES:
        raise ValueError(f"unsupported dataset header: {values}")
    records = int(values[-1])
    rows = np.memmap(dataset, mode="r", dtype=DTYPE, offset=HEADER.size,
                     shape=(records,))
    if records < batch:
        raise ValueError("dataset has fewer rows than the requested benchmark batch")
    features = np.array(rows["features"][:batch], dtype=np.float32, copy=True)
    return {
        "board": features[:, :1620].reshape(batch, 18, 10, 9),
        "global_features": features[:, 1620:].reshape(batch, 20),
    }


def run_session(model: Path, inputs: dict[str, np.ndarray], repeats: int,
                warmups: int) -> tuple[dict[str, object], list[np.ndarray]]:
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    providers = [("CUDAExecutionProvider", {"use_tf32": 0}),
                 "CPUExecutionProvider"]
    session = ort.InferenceSession(str(model), options, providers=providers)
    if "CUDAExecutionProvider" not in session.get_providers():
        raise RuntimeError(f"CUDA EP did not activate for {model}: {session.get_providers()}")
    for _ in range(warmups):
        session.run(None, inputs)
    elapsed = []
    outputs = None
    for _ in range(repeats):
        started = time.perf_counter()
        outputs = session.run(None, inputs)
        elapsed.append((time.perf_counter() - started) * 1000.0)
    assert outputs is not None
    return {
        "providers": session.get_providers(),
        "median_ms": statistics.median(elapsed),
        "p10_ms": sorted(elapsed)[max(0, int(len(elapsed) * 0.1) - 1)],
        "p90_ms": sorted(elapsed)[min(len(elapsed) - 1, int(len(elapsed) * 0.9))],
        "all_ms": elapsed,
    }, outputs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--warmups", type=int, default=10)
    args = parser.parse_args()
    if args.batch != 32:
        raise SystemExit("this benchmark is intentionally fixed to batch 32")
    if args.repeats < 3 or args.warmups < 1:
        raise SystemExit("repeats must be >= 3 and warmups must be positive")

    source = args.model.resolve()
    output = args.out.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    fp16 = output.with_name(output.stem + "_fp16_io_fp32.onnx")
    if not fp16.exists():
        # The model already carries dynamic-batch shapes. Disabling the
        # converter's temporary shape-inference file also avoids a Windows
        # NamedTemporaryFile reopen permission issue in the bundled Python.
        model = convert_float_to_float16(str(source), keep_io_types=True,
                                         disable_shape_infer=True)
        onnx.save_model(model, str(fp16))

    inputs = load_inputs(args.dataset.resolve(), args.batch)
    fp32_timing, fp32_outputs = run_session(source, inputs, args.repeats, args.warmups)
    fp16_timing, fp16_outputs = run_session(fp16, inputs, args.repeats, args.warmups)
    value_error = np.abs(fp16_outputs[0] - fp32_outputs[0])
    policy_error = np.abs(fp16_outputs[1] - fp32_outputs[1])
    result = {
        "schema": "jieqi_cnn_v2_fp16_cuda_benchmark_v1",
        "batch": 32,
        "source_model": str(source),
        "fp16_model": str(fp16),
        "source_sha256": sha256(source),
        "fp16_sha256": sha256(fp16),
        "source_bytes": source.stat().st_size,
        "fp16_bytes": fp16.stat().st_size,
        "source": fp32_timing,
        "fp16": fp16_timing,
        "speedup_median": fp32_timing["median_ms"] / fp16_timing["median_ms"],
        "value_max_absolute_error": float(value_error.max()),
        "value_mean_absolute_error": float(value_error.mean()),
        "policy_max_absolute_error": float(policy_error.max()),
        "policy_mean_absolute_error": float(policy_error.mean()),
        "policy_top1_agreement": float(np.mean(
            fp16_outputs[1].argmax(axis=1) == fp32_outputs[1].argmax(axis=1))),
        "io_contract": {
            "inputs": [list(x.shape) for x in inputs.values()],
            "fp32_output_shapes": [list(x.shape) for x in fp32_outputs],
            "fp16_output_shapes": [list(x.shape) for x in fp16_outputs],
        },
    }
    args.out.resolve().write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                                  encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
