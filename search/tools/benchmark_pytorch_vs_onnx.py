#!/usr/bin/env python3
"""Benchmark the same 128x6 CNN through PyTorch and ONNX Runtime."""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
from train_cnn_v2_candidate import JieqiNet  # noqa: E402


BOARD_SHAPE = (18, 10, 9)
GLOBAL_SHAPE = (20,)
POLICY_SIZE = 8100


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def summary(samples: list[float], batch: int) -> dict[str, object]:
    ordered = sorted(samples)
    return {
        "count": len(samples),
        "mean_ms": statistics.mean(samples),
        "median_ms": statistics.median(samples),
        "p10_ms": ordered[max(0, int(len(ordered) * 0.10) - 1)],
        "p90_ms": ordered[min(len(ordered) - 1, int(len(ordered) * 0.90))],
        "positions_per_second_median": batch * 1000.0 / statistics.median(samples),
        "all_ms": samples,
    }


def timed(fn, warmups: int, repeats: int, sync=None) -> dict[str, object]:
    for _ in range(warmups):
        fn()
        if sync is not None:
            sync()
    samples = []
    for _ in range(repeats):
        if sync is not None:
            sync()
        started = time.perf_counter()
        fn()
        if sync is not None:
            sync()
        samples.append((time.perf_counter() - started) * 1000.0)
    return samples


def make_ort_session(model: Path) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.log_severity_level = 4
    session = ort.InferenceSession(
        str(model), options,
        providers=[("CUDAExecutionProvider", {"device_id": 0, "use_tf32": 0}),
                   "CPUExecutionProvider"],
    )
    if "CUDAExecutionProvider" not in session.get_providers():
        raise RuntimeError(f"CUDA EP did not activate: {session.get_providers()}")
    return session


def load_torch_model(checkpoint: Path, device: torch.device) -> JieqiNet:
    checkpoint_data = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = JieqiNet().eval()
    model.load_state_dict(checkpoint_data["state_dict"])
    return model.to(device).eval()


def output_error(torch_outputs, ort_outputs) -> dict[str, object]:
    torch_value = torch_outputs[0].detach().cpu().numpy()
    torch_policy = torch_outputs[1].detach().cpu().numpy()
    ort_value, ort_policy = ort_outputs
    return {
        "value_max_absolute_error": float(np.abs(torch_value - ort_value).max()),
        "value_mean_absolute_error": float(np.abs(torch_value - ort_value).mean()),
        "policy_max_absolute_error": float(np.abs(torch_policy - ort_policy).max()),
        "policy_mean_absolute_error": float(np.abs(torch_policy - ort_policy).mean()),
        "policy_top1_agreement": float(np.mean(
            torch_policy.argmax(axis=1) == ort_policy.argmax(axis=1))),
    }


def write_report(path: Path, result: dict[str, object]) -> None:
    lines = [
        "# PyTorch vs ONNX Runtime CNN benchmark",
        "",
        f"Date: {result['date']}",
        f"GPU: {result['gpu']}",
        f"PyTorch: {result['torch_version']}; ORT: {result['onnxruntime_version']}",
        "",
        "The two implementations use the same checkpoint, the same random FP32 inputs, "
        "and the same 128x6 architecture. Timings are warm measurements on one RTX 3060.",
        "",
        "| Batch | PyTorch GPU p50 (ms) | ORT I/O-binding GPU p50 (ms) | PyTorch host roundtrip p50 (ms) | ORT session.run p50 (ms) |",
        "|---:|---:|---:|---:|---:|",
    ]
    for batch in result["batches"]:
        row = result["results"][str(batch)]
        lines.append(
            f"| {batch} | {row['pytorch_gpu']['median_ms']:.3f} | "
            f"{row['onnx_iobinding_gpu']['median_ms']:.3f} | "
            f"{row['pytorch_host_roundtrip']['median_ms']:.3f} | "
            f"{row['onnx_session_run']['median_ms']:.3f} |"
        )
    lines += [
        "",
        "Positions/s uses the median latency and includes the batch size.",
        "The GPU-resident columns isolate model execution. The roundtrip columns include "
        "host-to-device and device-to-host transfers, matching the typical search boundary.",
        "",
        "## Numerical parity",
        "",
    ]
    for batch in result["batches"]:
        error = result["results"][str(batch)]["parity"]
        lines.append(
            f"- batch {batch}: value max error {error['value_max_absolute_error']:.8g}, "
            f"policy max error {error['policy_max_absolute_error']:.8g}, "
            f"policy top-1 agreement {error['policy_top1_agreement']:.6f}"
        )
    lines += [
        "",
        "## Interpretation",
        "",
        "Use the GPU-resident comparison to choose the execution backend itself and the "
        "roundtrip comparison to estimate integration cost. This benchmark does not change "
        "the production executable or model.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--onnx", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batches", default="1,8,12,16,24,32")
    parser.add_argument("--warmups", type=int, default=15)
    parser.add_argument("--repeats", type=int, default=50)
    args = parser.parse_args()
    batches = [int(value) for value in args.batches.split(",") if value]
    if not batches or any(batch < 1 or batch > 128 for batch in batches):
        raise SystemExit("batches must be between 1 and 128")
    if args.warmups < 1 or args.repeats < 5:
        raise SystemExit("warmups must be positive and repeats must be at least 5")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this benchmark")
    torch.cuda.set_device(0)
    torch.backends.cudnn.benchmark = True
    # Match the production ONNX Runtime CUDA contract. TF32 can make this
    # policy head numerically unstable because its large dot-product logits
    # amplify small convolution differences.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda:0")
    model = load_torch_model(args.checkpoint.resolve(), device)
    session = make_ort_session(args.onnx.resolve())
    rng = np.random.default_rng(20261115)
    results: dict[str, object] = {}

    def sync() -> None:
        torch.cuda.synchronize(device)

    with torch.inference_mode():
        for batch in batches:
            board_np = rng.random((batch,) + BOARD_SHAPE, dtype=np.float32)
            global_np = rng.random((batch,) + GLOBAL_SHAPE, dtype=np.float32)
            ort_inputs = {"board": board_np, "global_features": global_np}
            board_gpu = torch.from_numpy(board_np).to(device)
            global_gpu = torch.from_numpy(global_np).to(device)

            torch_outputs = model(board_gpu, global_gpu)
            ort_outputs = session.run(None, ort_inputs)
            parity = output_error(torch_outputs, ort_outputs)

            resident_samples = timed(
                lambda: model(board_gpu, global_gpu), args.warmups, args.repeats, sync)

            io = session.io_binding()
            value_gpu = torch.empty((batch,), device=device, dtype=torch.float32)
            policy_gpu = torch.empty((batch, POLICY_SIZE), device=device, dtype=torch.float32)
            io.bind_input("board", "cuda", 0, np.float32, board_np.shape,
                          int(board_gpu.data_ptr()))
            io.bind_input("global_features", "cuda", 0, np.float32, global_np.shape,
                          int(global_gpu.data_ptr()))
            io.bind_output("value_probability", "cuda", 0, np.float32,
                           value_gpu.shape, int(value_gpu.data_ptr()))
            io.bind_output("policy_logits", "cuda", 0, np.float32,
                           policy_gpu.shape, int(policy_gpu.data_ptr()))

            io_samples = timed(
                lambda: session.run_with_iobinding(io), args.warmups, args.repeats, sync)

            def torch_roundtrip() -> None:
                cpu_board = torch.from_numpy(board_np).to(device)
                cpu_global = torch.from_numpy(global_np).to(device)
                outputs = model(cpu_board, cpu_global)
                outputs[0].cpu()
                outputs[1].cpu()

            torch_host_samples = timed(
                torch_roundtrip, args.warmups, args.repeats, sync)
            ort_samples = timed(
                lambda: session.run(None, ort_inputs), args.warmups, args.repeats)

            results[str(batch)] = {
                "pytorch_gpu": summary(resident_samples, batch),
                "onnx_iobinding_gpu": summary(io_samples, batch),
                "pytorch_host_roundtrip": summary(torch_host_samples, batch),
                "onnx_session_run": summary(ort_samples, batch),
                "parity": parity,
            }
            print(json.dumps({"batch": batch, "result": results[str(batch)]},
                             ensure_ascii=True), flush=True)

    output = args.out.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    result = {
        "schema": "jieqi_pytorch_vs_onnx_cnn_benchmark_v1",
        "date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "gpu": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "onnxruntime_version": ort.__version__,
        "onnx_providers": session.get_providers(),
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_sha256": sha256(args.checkpoint.resolve()),
        "onnx": str(args.onnx.resolve()),
        "onnx_sha256": sha256(args.onnx.resolve()),
        "architecture": "JieqiNet channels=128 blocks=6 policy_dim=32",
        "warmups": args.warmups,
        "repeats": args.repeats,
        "batches": batches,
        "results": results,
    }
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                      encoding="utf-8")
    write_report(output.with_name("report.md"), result)
    print(json.dumps({"json": str(output), "report": str(output.with_name('report.md'))},
                     ensure_ascii=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
