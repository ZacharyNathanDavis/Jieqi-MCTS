#!/usr/bin/env python3
"""Compare standard and KataGo-style nested bottleneck CNNs on CUDA."""
from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time
from pathlib import Path

import onnx
import onnxruntime as ort
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
from train_cnn_v2_candidate import GLOBAL_DIM, JieqiNet  # noqa: E402


class InnerResidualBlock(nn.Module):
    def __init__(self, channels: int, global_pool: bool):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.global_pool = global_pool
        if global_pool:
            self.global_proj = nn.Linear(channels * 2, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.relu(self.bn1(self.conv1(x)))
        y = self.bn2(self.conv2(y))
        if self.global_pool:
            pooled = torch.cat((x.mean((2, 3)), x.amax((2, 3))), dim=1)
            y = y + self.global_proj(pooled)[:, :, None, None]
        return F.relu(x + y)


class NestedBottleneckBlock(nn.Module):
    def __init__(self, channels: int, global_channels: int, global_pool: bool):
        super().__init__()
        inner = channels // 2
        self.pre_bn = nn.BatchNorm2d(channels)
        self.reduce = nn.Conv2d(channels, inner, 1, bias=False)
        self.inner1 = InnerResidualBlock(inner, global_pool=global_pool)
        self.inner2 = InnerResidualBlock(inner, global_pool=False)
        self.post_bn = nn.BatchNorm2d(inner)
        self.expand = nn.Conv2d(inner, channels, 1, bias=False)
        self.film = nn.Linear(global_channels, channels * 2)

    def forward(self, x: torch.Tensor, global_features: torch.Tensor) -> torch.Tensor:
        y = self.reduce(F.relu(self.pre_bn(x)))
        y = self.inner1(y)
        y = self.inner2(y)
        y = self.expand(F.relu(self.post_bn(y)))
        scale, bias = self.film(global_features).chunk(2, dim=1)
        y = y * (1.0 + scale[:, :, None, None]) + bias[:, :, None, None]
        return F.relu(x + y)


class NestedJieqiNet(nn.Module):
    def __init__(self, channels: int = 128, blocks: int = 6, policy_dim: int = 32):
        super().__init__()
        self.stem = nn.Conv2d(18, channels, 3, padding=1, bias=False)
        self.global_encoder = nn.Sequential(
            nn.Linear(GLOBAL_DIM, 128), nn.ReLU(),
            nn.Linear(128, 128), nn.ReLU(),
        )
        self.blocks = nn.ModuleList([
            NestedBottleneckBlock(channels, 128, global_pool=(i + 1) % 3 == 0)
            for i in range(blocks)
        ])
        self.value_head = nn.Sequential(
            nn.Linear(channels * 2 + 128, 128), nn.ReLU(), nn.Linear(128, 1)
        )
        self.policy_query = nn.Conv2d(channels, policy_dim, 1)
        self.policy_key = nn.Conv2d(channels, policy_dim, 1)
        self.policy_from_bias = nn.Parameter(torch.zeros(90))
        self.policy_to_bias = nn.Parameter(torch.zeros(90))

    def forward(self, board: torch.Tensor, global_input: torch.Tensor):
        global_features = self.global_encoder(global_input)
        x = F.relu(self.stem(board))
        for block in self.blocks:
            x = block(x, global_features)
        pooled = torch.cat((x.mean((2, 3)), x.amax((2, 3))), dim=1)
        value_probability = torch.sigmoid(self.value_head(
            torch.cat((pooled, global_features), dim=1)
        ).squeeze(1))
        query = self.policy_query(x).flatten(2).transpose(1, 2)
        key = self.policy_key(x).flatten(2).transpose(1, 2)
        logits = torch.bmm(query, key.transpose(1, 2)) / (32 ** 0.5)
        logits = logits + self.policy_from_bias[None, :, None]
        logits = logits + self.policy_to_bias[None, None, :]
        return value_probability, logits.flatten(1)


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


def export_model(model: nn.Module, path: Path) -> None:
    model = model.cpu().eval()
    torch.onnx.export(
        model,
        (torch.zeros(1, 18, 10, 9), torch.zeros(1, GLOBAL_DIM)),
        str(path),
        input_names=["board", "global_features"],
        output_names=["value_probability", "policy_logits"],
        dynamic_axes={
            "board": {0: "batch"}, "global_features": {0: "batch"},
            "value_probability": {0: "batch"}, "policy_logits": {0: "batch"},
        },
        opset_version=17,
        dynamo=False,
    )
    onnx.checker.check_model(onnx.load(str(path), load_external_data=False))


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
    params = {}
    variants = [(kind, depth) for depth in depths for kind in ("standard", "nested")]
    for kind, depth in variants:
        torch.manual_seed(args.seed)
        model = (JieqiNet(channels=128, blocks=depth, policy_dim=32)
                 if kind == "standard" else
                 NestedJieqiNet(channels=128, blocks=depth, policy_dim=32)).cpu().eval()
        model_path = out / f"random_{kind}_128x{depth}.onnx"
        export_model(model, model_path)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.log_severity_level = 4
        session = ort.InferenceSession(
            str(model_path), options,
            providers=[("CUDAExecutionProvider", {"device_id": 0, "use_tf32": 0}),
                       "CPUExecutionProvider"],
        )
        if "CUDAExecutionProvider" not in session.get_providers():
            raise RuntimeError(f"CUDA EP inactive for {kind} {depth}: {session.get_providers()}")
        params[f"{kind}_{depth}"] = sum(p.numel() for p in model.parameters())
        models[(kind, depth)] = model.to(device).eval()
        sessions[(kind, depth)] = session
        print(json.dumps({"event": "ready", "kind": kind, "depth": depth,
                          "parameters": params[f"{kind}_{depth}"]}, ensure_ascii=True), flush=True)

    def sync() -> None:
        torch.cuda.synchronize(device)

    results = {f"{kind}_{depth}": {} for kind, depth in variants}
    rng = np.random.default_rng(args.seed)
    order_rng = random.Random(args.seed)
    with torch.inference_mode():
        for batch in batches:
            board_np = rng.random((batch, 18, 10, 9), dtype=np.float32)
            global_np = rng.random((batch, GLOBAL_DIM), dtype=np.float32)
            board_gpu = torch.from_numpy(board_np).to(device)
            global_gpu = torch.from_numpy(global_np).to(device)
            ort_inputs = {"board": board_np, "global_features": global_np}
            sample_order = variants.copy()
            order_rng.shuffle(sample_order)
            for kind, depth in sample_order:
                key = f"{kind}_{depth}"
                model = models[(kind, depth)]
                session = sessions[(kind, depth)]
                torch_ms = measure(
                    lambda: model(board_gpu, global_gpu), args.warmups, args.repeats, sync
                )
                ort_ms = measure(
                    lambda: session.run(None, ort_inputs), args.warmups, args.repeats, sync
                )
                results[key][str(batch)] = {
                    "pytorch_gpu_resident": summarize(torch_ms, batch),
                    "onnx_session_run_cuda": summarize(ort_ms, batch),
                }
                print(json.dumps({"batch": batch, "model": key,
                                  "result": results[key][str(batch)]}, ensure_ascii=True), flush=True)

    # Parameter/MAC-oriented comparisons are reported against the standard model of equal outer depth.
    result = {
        "schema": "random_jieqi_standard_vs_nested_bottleneck_v1",
        "date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "gpu": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "onnxruntime_version": ort.__version__,
        "seed": args.seed,
        "nested_block": (
            "Outer residual block: 1x1 projection 128->64, two 64-channel inner residual "
            "blocks, 1x1 projection 64->128, outer skip; first inner block uses mean/max "
            "global pooling every third outer block. ReLU and BatchNorm are held fixed."
        ),
        "inputs": "identical random FP32 board/global tensors across all six models",
        "warmups": args.warmups,
        "repeats": args.repeats,
        "batches": batches,
        "models": {
            f"{kind}_{depth}": {"kind": kind, "outer_blocks": depth,
                                "trunk_channels": 128,
                                "inner_channels": 64 if kind == "nested" else 128,
                                "parameters": params[f"{kind}_{depth}"]}
            for kind, depth in variants
        },
        "results": results,
        "timing_scope": (
            "PyTorch has GPU-resident inputs/outputs. ONNX uses CUDA EP Session.run with "
            "host inputs and outputs. Model creation/export/session initialization are excluded."
        ),
    }
    (out / "benchmark.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    lines = [
        "# Standard vs Nested Bottleneck CNN: Random-Weight Speed",
        "",
        f"Date: {result['date']}",
        f"GPU: {result['gpu']}; PyTorch {torch.__version__}; ORT {ort.__version__}",
        "",
        result["nested_block"],
        "All six models are randomly initialized. The same random inputs are used across models. PyTorch timings use GPU-resident tensors; ORT timings use CUDA Session.Run with host inputs and outputs. Warmup and model loading are excluded.",
        "",
    ]
    for batch in batches:
        lines += [f"## Batch {batch}", "",
                  "| Model | Parameters | PyTorch GPU p50 (ms) | ORT Session.Run p50 (ms) | ORT positions/s | ORT vs standard latency |",
                  "|---|---:|---:|---:|---:|---:|"]
        for depth in depths:
            base = results[f"standard_{depth}"][str(batch)]["onnx_session_run_cuda"]
            for kind in ("standard", "nested"):
                key = f"{kind}_{depth}"
                pt = results[key][str(batch)]["pytorch_gpu_resident"]
                ort_result = results[key][str(batch)]["onnx_session_run_cuda"]
                ratio = ort_result["p50_ms"] / base["p50_ms"]
                lines.append(
                    f"| {kind} 128x{depth} | {params[key]:,} | {pt['p50_ms']:.3f} | "
                    f"{ort_result['p50_ms']:.3f} | {ort_result['positions_per_second_p50']:.1f} | {ratio:.2f}x |"
                )
        lines.append("")
    lines += [
        "## Limits",
        "",
        "This compares inference speed only; random weights say nothing about playing strength. The nested block is KataGo-inspired but retains this project’s input, heads, global-feature FiLM, BatchNorm, and ReLU so the block change is the main variable. Results do not predict full-search throughput exactly.",
        "",
    ]
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"event": "complete", "json": str(out / "benchmark.json"),
                      "report": str(out / "report.md")}, ensure_ascii=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
