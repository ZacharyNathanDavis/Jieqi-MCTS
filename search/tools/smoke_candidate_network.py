#!/usr/bin/env python3
"""Load a candidate ONNX in the production C++ searcher and verify one decision."""
import argparse
import hashlib
import json
import os
from pathlib import Path

from graph_runtime import UciProcess
from selfplay_runtime import writable_outside_baselines

ROOT = Path(__file__).resolve().parents[2]
PRODUCTION = ROOT / "search/production_v2_20261114"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def fields(line: str) -> dict[str, str]:
    return dict(word.split("=", 1) for word in line.split() if "=" in word)


def verify_tensorrt(lines: list[str]) -> dict[str, str]:
    # ORT warnings can be written to stderr without a newline and interleave
    # with the engine's stdout diagnostics on the merged UCI stream.
    trt_line = next((line[line.index("[onnx]"):]
                     for line in lines if "[onnx] tensorrt_ep=" in line), "")
    warm_line = next((line[line.index("[jieqi_uci]"):]
                      for line in lines if "[jieqi_uci] joint_batch_warmup=" in line), "")
    backend_line = next((line[line.index("[jieqi_uci]"):]
                         for line in lines if "[jieqi_uci] cuda_ep=" in line), "")
    trt, warm, backend = fields(trt_line), fields(warm_line), fields(backend_line)
    if any(trt.get(key) != value for key, value in
           {"tensorrt_ep": "1", "fp16": "1", "cuda_graph": "1", "fixed_batch": "32"}.items()):
        raise RuntimeError(f"TensorRT FP16/CUDA Graph was not confirmed: {trt_line}")
    if any(warm.get(key) != value for key, value in
           {"joint_batch_warmup": "1", "fixed_batch": "32"}.items()):
        raise RuntimeError(f"fixed batch32 warmup was not confirmed: {warm_line}")
    if any(backend.get(key) != value for key, value in
           {"cuda_ep": "1", "tensorrt_ep": "1", "trt_fixed_batch": "32", "io_binding": "1"}.items()):
        raise RuntimeError(f"TensorRT backend was not activated: {backend_line}")
    return backend


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--simulations", type=int, default=941)
    args = parser.parse_args()
    model = args.model.resolve()
    out = writable_outside_baselines(args.out)
    cache = writable_outside_baselines(args.cache_root)
    if not model.is_file() or out.exists() or args.simulations < 1:
        parser.error("model must exist, output must be new, and simulations must be positive")
    cache.mkdir(parents=True, exist_ok=True)
    (cache / "epoch03_b32").mkdir(exist_ok=True)
    engine_path = PRODUCTION / "jieqi_root_policy.exe"
    rulespec = PRODUCTION / "rulespec.yaml"
    env = os.environ.copy()
    env.pop("JIEQI_ORT_PROFILE_PREFIX", None)
    env.pop("JIEQI_ORT_EP", None)
    trt = Path(env.get("JIEQI_TENSORRT_LIB", r"D:\JieqiTensorRT_ort1202\runtime\tensorrt_libs"))
    cuda = Path(env.get("JIEQI_CUDA_LIB", r"D:\cuda_dll"))
    env["PATH"] = os.pathsep.join(map(str, (PRODUCTION, trt, cuda, env.get("PATH", ""))))
    env["JIEQI_TRT_ENGINE_CACHE_PATH"] = str(cache / "epoch03_b32")
    env["JIEQI_TRT_TIMING_CACHE_PATH"] = str(cache / "timing.cache")
    options = ["--model", str(model), "--rulespec", str(rulespec), "--network-v2",
               "--graph-chance", "--worlds", "1", "--sims", str(args.simulations),
               "--graph-depth", "16", "--batch-rounds", "32", "--graph-recursive-q",
               "--seed", "1", "--tensorrt-fixed-batch", "32", "--ort-io-binding",
               "--warmup-joint-batches"]
    engine = UciProcess(engine_path, options, cwd=ROOT, env=env, name=model.parent.name)
    try:
        startup = engine.command("uci", "uciok", timeout=240)
        ready = engine.command("isready", "readyok", timeout=240)
        backend = verify_tensorrt([*startup, *ready])
        engine.command("jqseed 20261119", "ok seed")
        decision = engine.command("jqdecide", "bestmove ", timeout=180)
        best = next(line.split()[1] for line in decision if line.startswith("bestmove "))
        legal_line = engine.command("jqlegal", "legal ")[-1]
        legal = fields(legal_line).get("moves", "").split(",")
        timing_line = next(line for line in decision if line.startswith("graphtiming "))
        timing = fields(timing_line)
        simulations = int(timing["simulations"])
        root_visits = sum(int(fields(line)["visits"])
                          for line in decision if line.startswith("rootstat "))
        if best not in legal:
            raise RuntimeError(f"search selected illegal move: {best}")
        if simulations != args.simulations or root_visits != simulations:
            raise RuntimeError(f"simulation/root visit mismatch: {simulations}/{root_visits}")
        if not any(line.startswith("rootvalue ") for line in decision):
            raise RuntimeError("search omitted root value")
        result = {
            "status": "PASS", "model": str(model), "model_sha256": sha256(model),
            "engine_sha256": sha256(engine_path), "rulespec_sha256": sha256(rulespec),
            "backend": backend, "simulations": simulations, "root_visits": root_visits,
            "legal_move_count": len([move for move in legal if move]), "bestmove": best,
            "cache": str(cache),
        }
    finally:
        engine.close()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
