#!/usr/bin/env python3
"""Evaluate the initial checkpoint on the same full-data whole-game holdout."""
import argparse
import json
from pathlib import Path
import time
import torch
import train_cnn_v2_candidate as training
from compact_cnn_dataset import open_dataset, load_batch


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dataset", type=Path)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    training.load_batch = load_batch
    torch.set_num_threads(8)
    torch.backends.cudnn.benchmark = True
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this cloud run")
    device = torch.device("cuda")
    rows, train_ids, val_ids, meta = open_dataset(args.dataset)
    k, mse = training.fit_score_scale(rows, train_ids, 20261116)
    model = training.JieqiNet().to(device=device, memory_format=torch.channels_last)
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=False)["state_dict"])
    started = time.monotonic()
    metrics = training.evaluate(model, rows, val_ids, device, 256, k, 0.7)
    result = {"dataset": meta, "score_scale_k": k, "score_calibration_mse": mse,
              "metrics": metrics, "seconds": time.monotonic() - started,
              "checkpoint": str(args.checkpoint)}
    args.output.write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
