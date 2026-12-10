"""Compare an NBT candidate with its incumbent on the same ABJ holdout rows."""
import argparse
import json
from pathlib import Path
import sys

import torch


def weighted_result_brier(metrics):
    pools = metrics["pools"]
    denominator = sum(row["positions"] * row["weight"] for row in pools)
    return sum(row["positions"] * row["weight"] * row["value_brier_result"]
               for row in pools) / denominator


def compare(args):
    runtime_tools = str(args.runtime_root / "search/tools")
    nbt_tools = str(args.data_root / "code/search/tools")
    for path in (runtime_tools, nbt_tools):
        if path not in sys.path:
            sys.path.insert(0, path)

    from network_model_factory import load_checkpoint_model
    from nbt_abj_data import ABJPools
    from train_nbt_abj import evaluate

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("same-split candidate comparison requires CUDA BF16")
    torch.set_num_threads(6)
    device = torch.device("cuda")
    dtype = torch.bfloat16
    config = json.loads(args.data_config.read_text(encoding="utf-8"))
    pools = ABJPools(config["sources"])
    if sum(len(ids) for ids in pools.validation) != 4_962_756:
        raise ValueError("unexpected ABJ validation row count")

    reports = {}
    for label, checkpoint_path in (("candidate", args.candidate), ("incumbent", args.incumbent)):
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        model = load_checkpoint_model(checkpoint, device).eval()
        output = args.output / label
        output.mkdir(parents=True, exist_ok=True)
        reports[label] = evaluate(model, pools, device, args.batch_size, dtype, output, 0)
        reports[label]["checkpoint_sha256"] = __import__("hashlib").sha256(
            checkpoint_path.read_bytes()).hexdigest()
        del model
        torch.cuda.empty_cache()

    candidate = reports["candidate"]
    incumbent = reports["incumbent"]
    brier_delta = weighted_result_brier(candidate) - weighted_result_brier(incumbent)
    result = {
        "state": "COMPLETE",
        "split": "same frozen whole-game ABJ holdout; all rows; no augmentation",
        "validation_positions": sum(len(ids) for ids in pools.validation),
        "selection": "source-weighted target MSE + .01 policy CE",
        "candidate": candidate,
        "incumbent": incumbent,
        "validation_objective_improved": candidate["objective"] < incumbent["objective"],
        "incumbent_objective_delta": candidate["objective"] - incumbent["objective"],
        "weighted_terminal_brier_delta": brier_delta,
        "terminal_value_nonregressed": brier_delta <= 0.0,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    args.result.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: result[key] for key in (
        "state", "validation_positions", "validation_objective_improved",
        "incumbent_objective_delta", "weighted_terminal_brier_delta",
        "terminal_value_nonregressed")}, sort_keys=True), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-root", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--data-config", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--incumbent", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=1024)
    args = parser.parse_args()
    compare(args)


if __name__ == "__main__":
    main()
