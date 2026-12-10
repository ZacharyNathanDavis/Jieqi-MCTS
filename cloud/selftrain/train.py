"""One candidate per round, epoch-level exact resume, fixed whole-game holdout."""
import argparse
import os
from pathlib import Path
import random
import time

from .common import atomic_json, digest, load_config, object_hash, read_json, resolve_profile
from .replay import load_records


def atomic_torch_save(torch, value, path):
    temp = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temp)
    os.replace(temp, path)


def load_model(torch, checkpoint, device):
    from network_model_factory import load_checkpoint_model
    return load_checkpoint_model(checkpoint, device)


def train(config_path, manifest_path, parent_path, output, seed, *, test_device=None):
    import numpy as np
    import torch
    from torch import nn
    from train_graph_selfplay_candidate import (
        make_batch, evaluate, predict_guarded_loss, compute_policy_surprise_weights)
    from network_model_factory import export_checkpoint_model

    config = load_config(config_path)
    manifest = read_json(manifest_path)
    identity = object_hash({"config": config, "manifest": digest(manifest_path),
                            "parent": digest(parent_path), "seed": seed})
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "summary.json").exists():
        summary = read_json(output / "summary.json")
        if summary["identity"] != identity:
            raise ValueError("completed training identity changed")
        for name, expected in summary["artifacts"].items():
            if digest(output / name) != expected:
                raise ValueError("completed training artifact changed")
        return summary
    if (output / "identity.json").exists() and read_json(output / "identity.json")["identity"] != identity:
        raise ValueError("training resume identity changed")
    atomic_json(output / "identity.json", {"identity": identity})
    if test_device is None:
        if not torch.cuda.is_available() or torch.cuda.get_device_properties(0).total_memory < 8 * 1024**3:
            raise ValueError("training needs a working CUDA GPU with >=8 GiB VRAM")
        device = torch.device("cuda")
        memory = torch.cuda.get_device_properties(0).total_memory
    else:
        # Accessible only to tests, never selected automatically by deployment.
        device, memory = torch.device(test_device), 0
    profile = resolve_profile(config, memory)
    torch.set_num_threads(profile["cpu_threads"])
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed % 2**32)
    rng = np.random.default_rng(seed)
    parent = torch.load(parent_path, map_location="cpu", weights_only=False)
    model = load_model(torch, parent, device)
    anchor = load_model(torch, parent, device).eval()
    for parameter in anchor.parameters():
        parameter.requires_grad_(False)
    train_rows = load_records(manifest["train"])
    val_rows = load_records(manifest["validation"])
    train_ids, val_ids = np.arange(len(train_rows)), np.arange(len(val_rows))
    batch_size = profile["batch_size"]
    parent_metrics = evaluate(anchor, val_rows, val_ids, device, batch_size,
                              config["target_mix"], config["policy_weight"])
    surprise = compute_policy_surprise_weights(anchor, train_rows, train_ids, device,
                                               batch_size, config["surprise_cap"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"],
                                 weight_decay=config["weight_decay"])
    history, epoch_done, best_loss, stale = [], 0, float("inf"), 0
    resume = output / "resume.pt"
    if resume.exists():
        state = torch.load(resume, map_location="cpu", weights_only=False)
        if state["identity"] != identity:
            raise ValueError("resume checkpoint identity changed")
        model.load_state_dict(state["state_dict"])
        optimizer.load_state_dict(state["optimizer"])
        # PyTorch moves optimizer tensors to the parameter's device on load.
        torch.set_rng_state(state["torch_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        random.setstate(state["python_rng"])
        np.random.set_state(state["numpy_rng"])
        rng.bit_generator.state = state["batch_rng"]
        epoch_done, history = state["epoch"], state["history"]
        best_loss, stale = state["best_loss"], state["stale"]
    from network_model_factory import architecture_metadata
    architecture = architecture_metadata(parent)
    atomic_json(output / "plan.json", {"identity": identity, "parent_checkpoint_sha256": digest(parent_path),
                "manifest_sha256": digest(manifest_path), "train_positions": len(train_rows),
                "validation_positions": len(val_rows), "profile": profile, "seed": seed,
                "parent_metrics": parent_metrics, "config": config,
                "resume": "last fully committed epoch, optimizer and RNG included"})
    start = time.monotonic()
    for epoch in range(epoch_done + 1, config["epochs"] + 1):
        if stale >= config["patience"]:
            break
        model.train()
        for module in model.modules():
            if isinstance(module, nn.modules.batchnorm._BatchNorm):
                module.eval()
        order = rng.permutation(train_ids)
        losses = []
        for offset in range(0, len(order), batch_size):
            ids = order[offset:offset + batch_size]
            batch = make_batch(train_rows, ids, device, config["mirror"], rng, True)
            optimizer.zero_grad(set_to_none=True)
            result = predict_guarded_loss(model, anchor, batch, config["target_mix"], config["policy_weight"],
                                          config["anchor_value_weight"], config["anchor_policy_weight"])
            loss = result[0]
            if not torch.isfinite(loss):
                raise ValueError("nonfinite loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
            optimizer.step()
            losses.append(float(loss.detach()))
            if offset % (batch_size * 20) == 0:
                atomic_json(output / "progress.json", {"epoch": epoch, "positions": min(offset + batch_size, len(order)),
                            "total": len(order), "loss": losses[-1], "elapsed_seconds": time.monotonic() - start})
        metrics = evaluate(model, val_rows, val_ids, device, batch_size,
                           config["target_mix"], config["policy_weight"])
        objective = metrics["value_brier_result"] + config["policy_weight"] * metrics["policy_cross_entropy_masked_visits"]
        row = {"epoch": epoch, "train_loss": float(np.mean(losses)), "validation_objective": objective,
               "seconds": time.monotonic() - start, **metrics}
        history.append(row)
        checkpoint = {"state_dict": model.state_dict(), "epoch": epoch, "metrics": row,
                      "parent_sha256": digest(parent_path), "target_mix": config["target_mix"], **architecture}
        # Best is published before the corresponding resume commit. If interrupted
        # between them the epoch repeats deterministically from the last commit.
        if objective < best_loss:
            best_loss, stale = objective, 0
            atomic_torch_save(torch, checkpoint, output / "best.pt")
        else:
            stale += 1
        atomic_torch_save(torch, {**checkpoint, "identity": identity, "optimizer": optimizer.state_dict(),
                          "torch_rng": torch.get_rng_state(),
                          "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
                          "python_rng": random.getstate(), "numpy_rng": np.random.get_state(),
                          "batch_rng": rng.bit_generator.state, "history": history,
                          "best_loss": best_loss, "stale": stale}, resume)
        atomic_json(output / "history.json", history)
        print(__import__("json").dumps(row), flush=True)
    best = torch.load(output / "best.pt", map_location="cpu", weights_only=False)
    exported = load_model(torch, best, torch.device("cpu")).eval()
    temp_onnx = output / "candidate.tmp.onnx"
    export_checkpoint_model(exported, temp_onnx, torch.device("cpu"))
    os.replace(temp_onnx, output / "candidate.onnx")
    best_metrics = best["metrics"]
    parent_objective = parent_metrics["value_brier_result"] + config["policy_weight"] * parent_metrics["policy_cross_entropy_masked_visits"]
    summary = {"state": "COMPLETE", "identity": identity, "history": history,
               "best_epoch": best["epoch"], "best_metrics": best_metrics, "parent_metrics": parent_metrics,
               "validation_improved": best_metrics["validation_objective"] < parent_objective,
               "value_regression": best_metrics["value_brier_result"] - parent_metrics["value_brier_result"],
               "surprise": surprise,
               "artifacts": {name: digest(output / name) for name in ("best.pt", "candidate.onnx")}}
    atomic_json(output / "summary.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    train(args.config, args.manifest, args.parent, args.out, args.seed)
