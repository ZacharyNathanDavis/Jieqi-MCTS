#!/usr/bin/env python3
"""Export matched Jieqi-head CNNs with KataGo-style ResBlock/NBT trunks."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import onnx
import torch
from torch import nn

from train_cnn_v2_candidate import GLOBAL_DIM


class FixupNorm(nn.Module):
    """KataGo Fixup affine normalization used before an activation."""

    def __init__(self, channels: int, use_gamma: bool):
        super().__init__()
        self.beta = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.gamma = nn.Parameter(torch.zeros(1, channels, 1, 1)) if use_gamma else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.gamma is not None:
            x = x * (1.0 + self.gamma)
        return x + self.beta


class KataNormActConv(nn.Module):
    def __init__(self, c_in: int, c_out: int, kernel_size: int,
                 use_gamma: bool, gpool_channels: int = 0):
        super().__init__()
        self.norm = FixupNorm(c_in, use_gamma)
        self.activation = nn.ReLU()
        self.gpool_channels = gpool_channels
        if gpool_channels:
            self.regular_conv = nn.Conv2d(c_in, c_out, 3, padding=1, bias=False)
            self.pool_conv = nn.Conv2d(c_in, gpool_channels, 3, padding=1, bias=False)
            self.pool_norm = FixupNorm(gpool_channels, use_gamma=False)
            self.pool_activation = nn.ReLU()
            self.pool_linear = nn.Linear(gpool_channels * 3, c_out, bias=False)
            self.conv = None
        else:
            self.conv = nn.Conv2d(c_in, c_out, kernel_size,
                                  padding=kernel_size // 2, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.activation(self.norm(x))
        if not self.gpool_channels:
            return self.conv(x)

        regular = self.regular_conv(x)
        pooled = self.pool_activation(self.pool_norm(self.pool_conv(x)))
        mean = pooled.mean((2, 3))
        scaled_mean = mean * ((math.sqrt(90.0) - 14.0) / 10.0)
        maximum = pooled.amax((2, 3))
        global_context = self.pool_linear(torch.cat((mean, scaled_mean, maximum), dim=1))
        return regular + global_context[:, :, None, None]


class KataGoResBlock(nn.Module):
    """KataGo preactivation residual block, optionally with GPool in conv1."""

    def __init__(self, c_main: int, c_mid: int, gpool_channels: int = 0):
        super().__init__()
        reduced_mid = c_mid - gpool_channels
        if reduced_mid <= 0:
            raise ValueError("gpool channels must be smaller than mid channels")
        self.conv1 = KataNormActConv(
            c_main, reduced_mid, 3, use_gamma=False,
            gpool_channels=gpool_channels,
        )
        self.conv2 = KataNormActConv(
            reduced_mid, c_main, 3, use_gamma=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv2(self.conv1(x))


class KataGoNestedBottleneckBlock(nn.Module):
    """KataGo bottlenest2: 1x1 reduce, two nested ResBlocks, 1x1 expand."""

    def __init__(self, c_main: int, c_mid: int, gpool_channels: int = 0):
        super().__init__()
        self.project_in = KataNormActConv(c_main, c_mid, 1, use_gamma=False)
        self.inner_blocks = nn.ModuleList([
            KataGoResBlock(c_mid, c_mid, gpool_channels=gpool_channels),
            KataGoResBlock(c_mid, c_mid),
        ])
        self.project_out = KataNormActConv(c_mid, c_main, 1, use_gamma=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.project_in(x)
        for block in self.inner_blocks:
            y = y + block(y)
        return self.project_out(y)


class KataGoStyleJieqiNet(nn.Module):
    def __init__(self, kind: str, channels: int = 128, blocks: int = 36,
                 policy_dim: int = 32):
        super().__init__()
        if kind not in ("standard", "nested"):
            raise ValueError(f"unsupported trunk kind: {kind}")
        self.kind = kind
        self.channels = channels
        self.mid_channels = channels // 2 if kind == "nested" else channels
        self.gpool_channels = self.mid_channels // 3
        self.stem = nn.Conv2d(18, channels, 3, padding=1, bias=False)
        block_factory = KataGoResBlock if kind == "standard" else KataGoNestedBottleneckBlock
        self.blocks = nn.ModuleList([
            block_factory(
                channels, self.mid_channels,
                gpool_channels=self.gpool_channels if (i + 1) % 3 == 0 else 0,
            )
            for i in range(blocks)
        ])
        self.global_encoder = nn.Sequential(
            nn.Linear(GLOBAL_DIM, 128), nn.ReLU(),
            nn.Linear(128, 128), nn.ReLU(),
        )
        self.value_head = nn.Sequential(
            nn.Linear(channels * 2 + 128, 128), nn.ReLU(), nn.Linear(128, 1),
        )
        self.policy_query = nn.Conv2d(channels, policy_dim, 1)
        self.policy_key = nn.Conv2d(channels, policy_dim, 1)
        self.policy_from_bias = nn.Parameter(torch.zeros(90))
        self.policy_to_bias = nn.Parameter(torch.zeros(90))

    def forward(self, board: torch.Tensor, global_input: torch.Tensor):
        x = self.stem(board)
        for block in self.blocks:
            x = x + block(x)
        global_features = self.global_encoder(global_input)
        pooled = torch.cat((x.mean((2, 3)), x.amax((2, 3))), dim=1)
        value_probability = torch.sigmoid(self.value_head(
            torch.cat((pooled, global_features), dim=1)
        ).squeeze(1))
        query = self.policy_query(x).flatten(2).transpose(1, 2)
        key = self.policy_key(x).flatten(2).transpose(1, 2)
        logits = torch.bmm(query, key.transpose(1, 2)) / math.sqrt(32.0)
        logits = logits + self.policy_from_bias[None, :, None]
        logits = logits + self.policy_to_bias[None, None, :]
        return value_probability, logits.flatten(1)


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
    parser.add_argument("--depth", type=int, default=36)
    parser.add_argument("--seed", type=int, default=20261118)
    args = parser.parse_args()
    if args.depth < 1:
        parser.error("depth must be positive")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    models = []
    for kind in ("standard", "nested"):
        torch.manual_seed(args.seed)
        model = KataGoStyleJieqiNet(kind=kind, blocks=args.depth).eval()
        path = out / f"random_{kind}_128x{args.depth}.onnx"
        export_model(model, path)
        row = {
            "kind": kind,
            "depth": args.depth,
            "parameters": sum(parameter.numel() for parameter in model.parameters()),
            "mid_channels": model.mid_channels,
            "gpool_channels_in_inner": model.gpool_channels,
            "gpool_blocks": list(range(3, args.depth + 1, 3)),
            "fixup_norm": True,
            "inner_resblocks_per_nested_block": 2 if kind == "nested" else None,
            "seed": args.seed,
            "onnx": path.name,
            "bytes": path.stat().st_size,
        }
        models.append(row)
        print(json.dumps(row, ensure_ascii=True), flush=True)
    (out / "models.json").write_text(json.dumps(models, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
