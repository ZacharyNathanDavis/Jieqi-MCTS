#!/usr/bin/env python3
"""Compare random-initialized Jieqi CNN depths on CUDA."""
from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
from train_cnn_v2_candidate import JieqiNet, GLOBAL_DIM  # noqa: E402


def measure(fn, warmups: int, repeats: int, sync) -> list[float]:
    for _ in range(warmups):
        fn()
        sync()
    values = []
    for _ in range(repeats):
        sync()
        start = time.perf_counter()
        fn()
        sync()
        values.append((time.perf_counter() - start) * 1000.0)
    return values


def summarize(values: list[float], batch: int) -> dict[str, float]:
    ordered = sorted(values)
    return {
        "p50_ms": statistics.median(values),
        "mean_ms": statistics.mean(values),
        "p10_ms": ordered[max(0, int(len(ordered) * 0.10) - 1)],
        "p90_ms": ordered[min(len(ordered) - 1, int(len(ordered) * 0.90))],
        "positions_per_second_p50": batch * 1000.0 / statistics.median(values),
    }


def export_random_model(depth: int, seed: int, path: Path) -> torch.nn.Module:
    torch.manual_seed(seed)
    model = JieqiNet(channels=128, blocks=depth, policy_dim=32).cpu().eval()
    board = torch.zeros(1, 18, 10, 9, dtype=torch.float32)
    global_features = torch.zeros(1, GLOBAL_DIM, dtype=torch.float32)
    torch.onnx.export(
        model,
        (board, global_features),
        str(path),
        input_names=["board", "global_features"],
        output_names=["value_probability", "policy_logits"],
        dynamic_axes={
            "board": {0: "batch"},
            "global_features": {0: "batch"},
            "value_probability": {0: "batch"},
            "policy_logits": {0: "batch"},
        },
        opset_version=17,
        dynamo=False,
    )
    onnx.checker.check_model(onnx.load(str(path), load_external_data=False))
    return model


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--depths", default="6,12,18")
    parser.add_argument("--batches", default="1,8,12,16,24,32")
    parser.add_argument("--seed", type=int, default=20261118)
    parser.add_argument("--warmups", type=int, default=12)
    parser.add_argument("--repeats", type=int, default=40)
    args = parser.parse_args()
    depths = [int(x) for x in args.depths.split(",") if x]
    batches = [int(x) for x in args.batches.split(",") if x]
    if sorted(depths) != [6, 12, 18]:
        parser.error("this comparison expects depths 6,12,18")
    if not batches or any(x < 1 or x > 128 for x in batches):
        parser.error("batches must be between 1 and 128")
    if args.warmups < 1 or args.repeats < 10:
        parser.error("use at least 1 warmup and 10 measured repeats")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this benchmark")

    torch.cuda.set_device(0)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda:0")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)

    models = {}
    sessions = {}
    onnx_paths = {}
    params = {}
    for depth in depths:
        onnx_path = out / f"random_128x{depth}.onnx"
        model = export_random_model(depth, args.seed, onnx_path).to(device).eval()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.log_severity_level = 4
        session = ort.InferenceSession(
            str(onnx_path), options,
            providers=[("CUDAExecutionProvider", {"device_id": 0, "use_tf32": 0}),
                       "CPUExecutionProvider"],
        )
        if "CUDAExecutionProvider" not in session.get_providers():
            raise RuntimeError(f"CUDA EP inactive for depth {depth}: {session.get_providers()}")
        models[depth] = model
        sessions[depth] = session
        onnx_paths[depth] = str(onnx_path)
        params[depth] = sum(p.numel() for p in model.parameters())
        print(json.dumps({"event": "ready", "depth": depth,
                          "parameters": params[depth],
                          "providers": session.get_providers()}, ensure_ascii=True), flush=True)

    def sync() -> None:
        torch.cuda.synchronize(device)

    results = {str(depth): {} for depth in depths}
    rng = np.random.default_rng(args.seed)
    order_rng = random.Random(args.seed)
    with torch.inference_mode():
        for batch in batches:
            board_np = rng.random((batch, 18, 10, 9), dtype=np.float32)
            global_np = rng.random((batch, GLOBAL_DIM), dtype=np.float32)
            board_gpu = torch.from_numpy(board_np).to(device)
            global_gpu = torch.from_numpy(global_np).to(device)
            ort_inputs = {"board": board_np, "global_features": global_np}
            sample_order = list(depths)
            order_rng.shuffle(sample_order)
            for depth in sample_order:
                model = models[depth]
                session = sessions[depth]
                torch_ms = measure(
                    lambda: model(board_gpu, global_gpu), args.warmups, args.repeats, sync
                )
                ort_ms = measure(
                    lambda: session.run(None, ort_inputs), args.warmups, args.repeats, sync
                )
                results[str(depth)][str(batch)] = {
                    "pytorch_gpu_resident": summarize(torch_ms, batch),
                    "onnx_session_run_cuda": summarize(ort_ms, batch),
                    "ort_over_pytorch_latency_ratio": (
                        statistics.median(ort_ms) / statistics.median(torch_ms)
                    ),
                }
                print(json.dumps({"batch": batch, "depth": depth,
                                  "result": results[str(depth)][str(batch)]},
                                 ensure_ascii=True), flush=True)

    result = {
        "schema": "random_jieqi_cnn_depth_benchmark_v1",
        "date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "gpu": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "onnxruntime_version": ort.__version__,
        "seed": args.seed,
        "weights": "independent random initialization with identical seed per depth",
        "input": "same random FP32 board/global tensors per batch across all depths",
        "warmups": args.warmups,
        "repeats": args.repeats,
        "batches": batches,
        "depths": {
            str(depth): {"channels": 128, "blocks": depth,
                         "parameters": params[depth], "onnx": onnx_paths[depth]}
            for depth in depths
        },
        "results": results,
        "timing_scope": (
            "PyTorch has GPU-resident inputs/outputs; ONNX uses CUDA EP Session.run with "
            "host inputs and outputs, matching the search evaluator boundary more closely. "
            "Model construction, ONNX export, and session creation are excluded."
        ),
    }
    json_path = out / "benchmark.json"
    json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# Random-weight CNN depth benchmark",
        "",
        f"Date: {result['date']}",
        f"GPU: {result['gpu']}; PyTorch {torch.__version__}; ORT {ort.__version__}",
        "",
        "All models use the same JieqiNet implementation and random seed. The same random inputs are used across depths. Warm inference only; model creation/export/session initialization are excluded.",
        "PyTorch inputs remain on the GPU. ORT uses CUDA Execution Provider Session.run with host inputs and outputs, closer to the search runtime boundary.",
        "",
    ]
    for depth in depths:
        lines += [f"## 128x{depth}", "", f"Parameters: {params[depth]:,}", "",
                  "| Batch | PyTorch GPU p50 (ms) | PyTorch positions/s | ORT Session.Run p50 (ms) | ORT positions/s | ORT/PyTorch latency |",
                  "|---:|---:|---:|---:|---:|---:|"]
        for batch in batches:
            row = results[str(depth)][str(batch)]
            pt = row["pytorch_gpu_resident"]
            ort_row = row["onnx_session_run_cuda"]
            lines.append(
                f"| {batch} | {pt['p50_ms']:.3f} | {pt['positions_per_second_p50']:.1f} | "
                f"{ort_row['p50_ms']:.3f} | {ort_row['positions_per_second_p50']:.1f} | "
                f"{row['ort_over_pytorch_latency_ratio']:.2f}x |"
            )
        lines.append("")
    lines += ["## Limits", "",
              "Random weights isolate architecture and inference cost, not trained-model quality. Absolute times can shift with GPU clocks and background load; compare models measured in this same run. ORT timing includes host/device transfers and output materialization, while the PyTorch GPU-resident timing does not.", ""]
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"event": "complete", "json": str(json_path),
                      "report": str(out / "report.md")}, ensure_ascii=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
