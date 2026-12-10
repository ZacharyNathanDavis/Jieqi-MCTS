#!/usr/bin/env python3
"""Evaluate a CNN v3 checkpoint on the dataset's whole-game validation split."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from train_cnn_v2_candidate import JieqiNet, evaluate, open_dataset


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    if args.batch_size <= 0 or args.cpu_threads <= 0:
        parser.error("batch-size and cpu-threads must be positive")
    dataset = args.dataset.resolve()
    checkpoint_path = args.checkpoint.resolve()
    output = args.output.resolve()
    if not dataset.is_file() or not checkpoint_path.is_file():
        raise FileNotFoundError("dataset and checkpoint must exist")
    if output.exists():
        raise FileExistsError(f"refusing to overwrite {output}")

    rows, _, val_ids, dataset_info = open_dataset(dataset)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    device = torch.device(device_name)
    torch.set_num_threads(args.cpu_threads)
    if device.type == "cuda":
        torch.cuda.set_device(0)
        torch.backends.cuda.matmul.allow_tf32 = True

    model = JieqiNet(
        channels=checkpoint["channels"], blocks=checkpoint["blocks"],
        policy_dim=checkpoint["policy_dim"],
    ).to(device)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.eval()
    if device.type == "cuda":
        model.to(memory_format=torch.channels_last)
    metrics = evaluate(
        model, rows, val_ids, device, args.batch_size,
        float(checkpoint["score_scale_k"]), float(checkpoint["target_mix"]),
    )
    result = {
        "dataset": str(dataset),
        "dataset_sha256": sha256(dataset),
        "dataset_info": dataset_info,
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": sha256(checkpoint_path),
        "checkpoint_epoch": checkpoint.get("epoch"),
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "score_scale_k": float(checkpoint["score_scale_k"]),
        "target_mix": float(checkpoint["target_mix"]),
        "metrics": metrics,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    temporary.replace(output)
    print(json.dumps(result, ensure_ascii=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
