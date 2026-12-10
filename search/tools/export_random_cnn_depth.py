#!/usr/bin/env python3
"""Export random-weight standard and nested CNNs at a selected depth."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from benchmark_random_cnn_nested import NestedJieqiNet, export_model  # noqa: E402
from train_cnn_v2_candidate import JieqiNet  # noqa: E402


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
    rows = []
    for kind in ("standard", "nested"):
        torch.manual_seed(args.seed)
        model = (JieqiNet(channels=128, blocks=args.depth, policy_dim=32)
                 if kind == "standard" else
                 NestedJieqiNet(channels=128, blocks=args.depth, policy_dim=32)).cpu().eval()
        model_path = out / f"random_{kind}_128x{args.depth}.onnx"
        export_model(model, model_path)
        row = {
            "kind": kind,
            "depth": args.depth,
            "parameters": sum(parameter.numel() for parameter in model.parameters()),
            "onnx": model_path.name,
            "bytes": model_path.stat().st_size,
            "seed": args.seed,
        }
        rows.append(row)
        print(json.dumps(row, ensure_ascii=True), flush=True)

    (out / "models.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
