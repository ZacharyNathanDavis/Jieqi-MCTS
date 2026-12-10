#!/usr/bin/env python3
"""Audit preserved ABJ labels, candidate exports, and frozen production files."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from train_cnn_v2_candidate import JieqiNet
from validate_network_v3_dataset import DTYPE, HEADER, validate


ABJ_DTYPE = np.dtype([
    ("board", "u1", (90,)), ("side", "u1"), ("urn", "i1", (12,)),
    ("score", "<i2"), ("result", "i1"), ("flags", "u1"),
    ("ply", "<u2"), ("move", "<u2"), ("no_capture", "u1"),
], align=False)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def audit_labels(raw_path, dataset_path, count):
    if ABJ_DTYPE.itemsize != 112 or raw_path.stat().st_size != count * 112:
        raise ValueError("raw ABJ size or dtype mismatch")
    raw = np.memmap(raw_path, mode="r", dtype=ABJ_DTYPE, shape=(count,))
    rows = np.memmap(dataset_path, mode="r", dtype=DTYPE,
                     offset=HEADER.size, shape=(count,))
    game_count = 0
    for start in range(0, count, 4096):
        a = raw[start:start + 4096]
        b = rows[start:start + 4096]
        source = a["move"] & 0x7f
        target = (a["move"] >> 7) & 0x7f
        if np.any(source >= 90) or np.any(target >= 90):
            raise ValueError("raw ABJ move outside the board")
        ix = np.arange(len(a))
        source_piece = a["board"][ix, source]
        target_piece = a["board"][ix, target]
        if (np.any(source_piece == 0) or
                np.any((source_piece >> 4) != a["side"]) or
                np.any((target_piece != 0) & ((target_piece >> 4) == a["side"]))):
            raise ValueError(f"raw action does not move own piece near record {start}")
        view_source = np.where(a["side"] == 0,
                               (9 - source // 9) * 9 + source % 9, source)
        view_target = np.where(a["side"] == 0,
                               (9 - target // 9) * 9 + target % 9, target)
        expected_outcome = (a["result"].astype(np.int16) + 1).astype(np.uint8)
        for expected, actual, label in (
            (a["score"], b["score"], "score"),
            (a["side"], b["side"], "side"),
            (a["ply"], b["ply"], "ply"),
            (expected_outcome, b["outcome"], "result"),
            (view_source, b["source"], "source"),
            (view_target, b["target"], "target"),
        ):
            if not np.array_equal(expected, actual):
                raise ValueError(f"raw-to-v3 {label} mismatch near record {start}")
        board = b["features"][:, :1620].reshape(-1, 18, 90)
        own = board[:, :7].sum(axis=1) + board[:, 14]
        opponent = board[:, 7:14].sum(axis=1) + board[:, 15]
        if (not np.all(own[ix, b["source"]] == 1) or
                np.any(own[ix, b["target"]] != 0)):
            raise ValueError(f"view-space action occupancy mismatch near record {start}")
        capture = (a["flags"] & 2) != 0
        if not np.array_equal(capture, opponent[ix, b["target"]] == 1):
            raise ValueError(f"view-space capture flag mismatch near record {start}")
        game_count += int(np.count_nonzero(a["ply"] == 0))
    return {"records_checked": count, "game_boundaries_checked": game_count,
            "score_result_side_ply_from_to_exact_match": True,
            "own_source_and_nonfriendly_destination": True}


def audit_export(model_path, checkpoint_path, board, global_features):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = JieqiNet().eval()
    model.load_state_dict(checkpoint["state_dict"])
    with torch.no_grad():
        ref = model(torch.from_numpy(board), torch.from_numpy(global_features))
    ref = [x.numpy() for x in ref]
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 8
    results = {}
    providers_to_check = ["CPUExecutionProvider"]
    if torch.cuda.is_available():
        providers_to_check.append("CUDAExecutionProvider")
    for provider in providers_to_check:
        providers = ([(provider, {"use_tf32": 0}), "CPUExecutionProvider"]
                     if provider != "CPUExecutionProvider" else [provider])
        session = ort.InferenceSession(str(model_path), opts, providers=providers)
        if provider not in session.get_providers():
            raise RuntimeError(f"provider {provider} did not activate")
        out = session.run(None, {"board": board, "global_features": global_features})
        if (out[0].shape != (len(board),) or out[1].shape != (len(board), 8100)
                or not all(np.isfinite(x).all() for x in out)):
            raise ValueError(f"invalid outputs on {provider}")
        # FP32 export parity; tolerate CUDA convolution roundoff separately.
        for actual, expected in zip(out, ref):
            np.testing.assert_allclose(actual, expected, atol=2e-4, rtol=2e-4)
        results[provider] = {
            "value_max_absolute_error": float(np.max(np.abs(out[0] - ref[0]))),
            "policy_max_absolute_error": float(np.max(np.abs(out[1] - ref[1]))),
            "unmasked_policy_top1_agreement": float(np.mean(
                out[1].argmax(1) == ref[1].argmax(1))),
            "use_tf32": False if provider == "CUDAExecutionProvider" else None,
        }
        print(json.dumps({"model": model_path.parent.name, "provider": provider,
                          "parity": results[provider]}), flush=True)
    return {"records_checked": len(board), "best_epoch": checkpoint["epoch"],
            "providers": results, "sha256": sha256(model_path)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    run = args.run_dir.resolve()
    dataset = run / "jq2d_v3_nodes5120_games10000_threads8_seed20261114.bin"
    raw = run / "abj_nodes5120_games10000_threads8_seed20261114_maxply400.bin"
    checked = validate(dataset)
    result = {"dataset_validation": checked,
              "raw_label_parity": audit_labels(raw, dataset, checked["records"])}
    torch.set_num_threads(8)
    rows = np.memmap(dataset, mode="r", dtype=DTYPE,
                     offset=HEADER.size, shape=(checked["records"],))
    sample_ids = np.linspace(0, checked["records"] - 1, 32, dtype=np.int64)
    features = np.array(rows["features"][sample_ids], dtype=np.float32, copy=True)
    board = features[:, :1620].reshape(-1, 18, 10, 9).copy()
    global_features = features[:, 1620:].copy()
    result["onnx_exports"] = {}
    for dirname in ("training_policy_retry_20261113", "training_policy_frozen_20261113"):
        directory = run / dirname
        result["onnx_exports"][dirname] = audit_export(
            directory / "cnn128x6_lambda07_policy.onnx",
            directory / "lambda07_policy" / "best.pt", board, global_features,
        )
    value_checkpoint = torch.load(
        run / "training_20261113/lambda07_value/best.pt",
        map_location="cpu", weights_only=False,
    )
    frozen_checkpoint = torch.load(
        run / "training_policy_frozen_20261113/lambda07_policy/best.pt",
        map_location="cpu", weights_only=False,
    )
    unchanged = 0
    for name, tensor in value_checkpoint["state_dict"].items():
        if not name.startswith(("policy_query.", "policy_key.", "policy_from_bias", "policy_to_bias")):
            if not torch.equal(tensor, frozen_checkpoint["state_dict"][name]):
                raise ValueError(f"frozen trunk/value state changed: {name}")
            unchanged += 1
    result["frozen_value_state"] = {"exact_match": True, "tensors_checked": unchanged}
    baseline_hashes = {
        "network_epoch4_52p625.onnx": "b625628b0f73477daf052d6678bb9691e708997ca902f92290d1a6a3802d6246",
        "search/jieqi_root_policy.exe": "1473dbe2bdc4956d0bc313eb9e7ac26720222fe1c4de17f5fc2fd1a5f73adffe",
    }
    result["production_baseline_hashes"] = {}
    for name, expected in baseline_hashes.items():
        actual = sha256(root / name)
        if actual != expected:
            raise ValueError(f"production baseline hash changed: {name}")
        result["production_baseline_hashes"][name] = actual
    result["artifact_sha256"] = {
        path.name: sha256(path) for path in (
            raw, dataset, run / "abjchess.exe", run / "abjchess-20261030.nnue",
        )
    }
    destination = run / "audit.json"
    destination.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
