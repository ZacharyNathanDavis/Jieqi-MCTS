#!/usr/bin/env python3
"""Re-export trained NBT2 with KataGo-inspired packed lowering and benchmark it."""
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
TOOLS = ROOT / "search/tools"
sys.path.insert(0, str(TOOLS))
from graph_runtime import UciProcess

SOURCE_DIR = ROOT / "search/experiments/nbt2_transformer_20261123/cloud_best_epoch05"
CHECKPOINT = SOURCE_DIR / "best.pt"
ORIGINAL = SOURCE_DIR / "candidate.onnx"
ENGINE = ROOT / "search/production_v2_20261114/jieqi_root_policy.exe"
RULES = ROOT / "search/production_v2_20261114/rulespec.yaml"
GAMES = ROOT / "search/experiments/full_training_pika_20261114"
OUT = ROOT / "search/experiments/nbt2_trt_export_optimization_20261125_v7"
RUNTIME_ROOT = Path(r"D:\JieqiNBT2TrainedPacked20261125_v2")
EXPECTED = {
    "checkpoint": "490045c8a2640351ed084c0e0032a1c894883450280d8f899c27eef6674d2219",
    "original_onnx": "46b8301808936994a59aa213a487c84a822d3b4a42d3c2696e2e9f565de0e132",
    "engine": "4f8050039a1971542c34fee7098cbf5a656dd67db252a5ef8eb28bbfb91f1bca",
}
BATCH = 32
SEED = 1125262026
WARMUPS = 24
REPEATS = 80


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def file_lines(path):
    return Path(path).read_text(encoding="utf-8").splitlines()


def gpu_info():
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.used,utilization.gpu,temperature.gpu",
         "--format=csv,noheader,nounits"], capture_output=True, text=True,
        timeout=10, check=True)
    return result.stdout.strip()


def parse_fields(line):
    return dict(token.split("=", 1) for token in line.split()[1:] if "=" in token)


def observations():
    rows = []
    for gid in (0, 16, 19):
        path = GAMES / f"game_{gid:03d}.json"
        game = json.loads(path.read_text(encoding="utf-8"))
        n = len(game["moves"])
        for phase, ply in (("opening", 12), ("middlegame", round(n * .5)), ("late", round(n * .85))):
            rows.append({"id": len(rows), "game_id": gid, "seed": int(game["seed"]),
                         "ply": ply, "phase": phase, "moves": game["moves"][:ply],
                         "source_sha256": digest(path)})
    return rows


def decode_v2_feature(hex_data, np):
    payload = bytes.fromhex(hex_data)
    if len(payload) != 260:
        raise ValueError(f"expected 260-byte observer feature record, got {len(payload)}")
    board = np.zeros((18, 10, 9), dtype=np.float32)
    occupied = np.unpackbits(np.frombuffer(payload[:180], dtype=np.uint8), bitorder="little")[:16 * 90]
    board[:16] = occupied.reshape(16, 10, 9)
    board[16] = np.broadcast_to(np.linspace(-1, 1, 10, dtype=np.float32)[:, None], (10, 9))
    board[17] = np.broadcast_to(np.linspace(-1, 1, 9, dtype=np.float32)[None, :], (10, 9))
    global_features = np.frombuffer(payload[180:], dtype="<f4").copy()
    if not np.isfinite(board).all() or not np.isfinite(global_features).all():
        raise ValueError("non-finite observer input")
    return board, global_features


def make_observations(np):
    env = os.environ.copy()
    dll_paths = [ENGINE.parent,
                 Path(r"D:\JieqiTensorRT_ort1202\runtime\tensorrt_libs"),
                 Path(r"D:\cuda_dll"),
                 Path(r"C:\Users\64907\anaconda3\envs\jieqi\Lib\site-packages\torch\lib")]
    env["PATH"] = os.pathsep.join(str(path) for path in dll_paths) + os.pathsep + env.get("PATH", "")
    options = ["--model", str(ORIGINAL), "--rulespec", str(RULES), "--cpu", "--network-v2",
               "--graph-chance", "--worlds", "1", "--sims", "1", "--graph-depth", "16",
               "--batch-rounds", "32", "--graph-recursive-q"]
    engine = UciProcess(ENGINE, options, cwd=ROOT, env=env, name="nbt2-observation-replay")
    result = []
    try:
        startup = engine.command("isready", "readyok", timeout=180)
        if not any("cuda_ep=0" in line for line in startup if "[jieqi_uci]" in line):
            raise RuntimeError("feature extraction engine was not CPU-only")
        for row in observations():
            engine.command(f"jqseed {row['seed']}", "ok seed", timeout=30)
            for ply, move in enumerate(row["moves"]):
                reply = next((x for x in engine.command(f"jqapply {move}", "apply ", timeout=30)
                              if x.startswith("apply ")), "")
                if not reply.startswith("apply ok ") or parse_fields(reply).get("ply") != str(ply + 1):
                    raise RuntimeError(f"failed to replay {row['game_id']} ply {ply}: {reply}")
            feature = next((x for x in engine.command("jqfeaturesv2", "featuresv2 ", timeout=30)
                            if x.startswith("featuresv2 ")), None)
            if not feature or " hex=" not in feature:
                raise RuntimeError(f"missing observer feature at game {row['game_id']} ply {row['ply']}")
            board, global_features = decode_v2_feature(feature.split(" hex=", 1)[1], np)
            row["board"], row["global_features"] = board, global_features
            row["feature_sha256"] = hashlib.sha256(board.tobytes() + global_features.tobytes()).hexdigest()
            legal_line = next((x for x in engine.command("jqlegal", "legal ", timeout=30)
                               if x.startswith("legal ")), "")
            row["legal_count"] = int(parse_fields(legal_line)["count"])
            result.append(row)
    finally:
        engine.close()
    return result


def batch_inputs(rows, np):
    selected = [rows[i % len(rows)] for i in range(BATCH)]
    return {
        "board": np.stack([row["board"] for row in selected]).astype(np.float32, copy=False),
        "global_features": np.stack([row["global_features"] for row in selected]).astype(np.float32, copy=False),
        "row_ids": [row["id"] for row in selected],
    }


def ort_session(ort, torch, np, path, name, cache_root, inputs):
    cache = cache_root / name
    engine_cache = cache / "engine"
    timing_cache = cache / "timing.cache"
    engine_cache.mkdir(parents=True, exist_ok=True)
    timing_cache.mkdir(parents=True, exist_ok=True)
    shape = f"board:{BATCH}x18x10x9,global_features:{BATCH}x20"
    trt_options = {
        "device_id": "0", "trt_fp16_enable": True, "trt_cuda_graph_enable": True,
        "trt_engine_cache_enable": True, "trt_engine_cache_path": str(engine_cache),
        "trt_timing_cache_enable": True, "trt_timing_cache_path": str(timing_cache),
        "trt_max_workspace_size": "2147483648", "trt_builder_optimization_level": "5",
        "trt_profile_min_shapes": shape, "trt_profile_opt_shapes": shape,
        "trt_profile_max_shapes": shape,
    }
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    started = time.perf_counter()
    session = ort.InferenceSession(
        str(path), options,
        providers=[("TensorrtExecutionProvider", trt_options),
                   ("CUDAExecutionProvider", {"device_id": 0, "use_tf32": 0}),
                   "CPUExecutionProvider"],
    )
    if "TensorrtExecutionProvider" not in session.get_providers():
        raise RuntimeError(f"TensorRT provider unavailable for {name}: {session.get_providers()}")
    binding = session.io_binding()
    binding.bind_cpu_input("board", inputs["board"])
    binding.bind_cpu_input("global_features", inputs["global_features"])
    value_output = torch.empty((BATCH,), dtype=torch.float32, device="cuda")
    policy_output = torch.empty((BATCH, 8100), dtype=torch.float32, device="cuda")
    binding.bind_output("value_probability", "cuda", 0, np.float32,
                        tuple(value_output.shape), value_output.data_ptr())
    binding.bind_output("policy_logits", "cuda", 0, np.float32,
                        tuple(policy_output.shape), policy_output.data_ptr())
    return session, binding, value_output, policy_output, (time.perf_counter() - started) * 1000, str(engine_cache)


def execute_bound(session, binding, value_output, policy_output):
    session.run_with_iobinding(binding)
    binding.synchronize_outputs()
    value = value_output.cpu().numpy()
    policy = policy_output.cpu().numpy()
    return value, policy


def max_abs(a, b):
    return float(abs(a - b).max())


def main():
    if OUT.exists():
        raise SystemExit(f"output exists: {OUT}")
    for path in (CHECKPOINT, ORIGINAL, ENGINE, RULES):
        if not path.is_file():
            raise SystemExit(f"missing input: {path}")
    hashes = {"checkpoint": digest(CHECKPOINT), "original_onnx": digest(ORIGINAL),
              "engine": digest(ENGINE)}
    if hashes != EXPECTED:
        raise SystemExit(f"input identity mismatch: {hashes}")
    OUT.mkdir(parents=True)
    paths = [Path(r"D:\JieqiTensorRT_ort1202\runtime\tensorrt_libs"), Path(r"D:\cuda_dll"),
             Path(r"C:\Users\64907\anaconda3\envs\jieqi\Lib\site-packages\torch\lib"),
             Path(r"C:\Users\64907\anaconda3\envs\jieqi\Lib\site-packages\onnxruntime\capi")]
    dll_handles = [os.add_dll_directory(str(path)) for path in paths if path.is_dir()]
    os.environ["PATH"] = os.pathsep.join(str(path) for path in paths if path.is_dir()) + os.pathsep + os.environ.get("PATH", "")

    import numpy as np
    import onnx
    import tensorrt as trt
    import torch
    import onnxruntime as ort
    if "TensorrtExecutionProvider" not in ort.get_available_providers():
        raise RuntimeError(f"TensorRT EP unavailable: {ort.get_available_providers()}")
    if not torch.cuda.is_available() or torch.cuda.get_device_name(0) != "NVIDIA GeForce RTX 3060":
        raise RuntimeError("expected local RTX 3060")
    torch.set_num_threads(2)

    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    from network_model_factory import export_checkpoint_model, load_checkpoint_model
    model = load_checkpoint_model(checkpoint, "cpu").eval()
    packed_model = OUT / "candidate_packed.onnx"
    export_checkpoint_model(model, packed_model, torch.device("cpu"))
    onnx.checker.check_model(onnx.load(str(packed_model), load_external_data=False))
    rows = make_observations(np)
    inputs = batch_inputs(rows, np)

    cpu_sessions = {
        "original": ort.InferenceSession(str(ORIGINAL), providers=["CPUExecutionProvider"]),
        "packed": ort.InferenceSession(str(packed_model), providers=["CPUExecutionProvider"]),
    }
    cpu_outputs = {name: session.run(None, {"board": inputs["board"],
                                            "global_features": inputs["global_features"]})
                   for name, session in cpu_sessions.items()}
    cpu_parity = {
        "value_max_abs": max_abs(cpu_outputs["original"][0], cpu_outputs["packed"][0]),
        "policy_logits_max_abs": max_abs(cpu_outputs["original"][1], cpu_outputs["packed"][1]),
        "policy_top1_match_fraction": float(np.mean(
            np.argmax(cpu_outputs["original"][1], axis=1) ==
            np.argmax(cpu_outputs["packed"][1], axis=1))),
    }
    if cpu_parity["value_max_abs"] > 2e-5 or cpu_parity["policy_logits_max_abs"] > 2e-4:
        raise RuntimeError(f"packed export CPU parity failed: {cpu_parity}")
    del model, checkpoint, cpu_sessions

    cache_root = RUNTIME_ROOT / "ort_trt"
    sessions = {}
    bindings = {}
    output_buffers = {}
    startup = {}
    for name, path in (("original", ORIGINAL), ("packed", packed_model)):
        session, binding, value_output, policy_output, startup[name], _ = ort_session(
            ort, torch, np, path, name, cache_root, inputs)
        sessions[name], bindings[name] = session, binding
        output_buffers[name] = (value_output, policy_output)
    warm_checks = {"original": None, "packed": None}
    for i in range(WARMUPS):
        order = ("original", "packed") if i % 2 == 0 else ("packed", "original")
        for name in order:
            result = execute_bound(sessions[name], bindings[name], *output_buffers[name])
            if warm_checks[name] is None:
                warm_checks[name] = result
    for result in warm_checks.values():
        if not all(np.isfinite(item).all() for item in result):
            raise RuntimeError("non-finite TensorRT warmup output")

    gpu_parity = {}
    gpu_outputs_finite = {"original": True, "packed": True}
    gpu_times = {"original": [], "packed": []}
    for trial in range(REPEATS):
        order = ("original", "packed") if trial % 2 == 0 else ("packed", "original")
        for name in order:
            begin = time.perf_counter()
            result = execute_bound(sessions[name], bindings[name], *output_buffers[name])
            if len(result) != 2 or result[0].shape != (BATCH,) or result[1].shape != (BATCH, 8100):
                raise RuntimeError(f"unexpected TensorRT outputs for {name}: "
                                   f"{[(getattr(item, 'shape', None)) for item in result]}")
            gpu_times[name].append((time.perf_counter() - begin) * 1000)
            if trial == 0:
                gpu_outputs_finite[name] = all(np.isfinite(item).all() for item in result)
                gpu_parity[name] = {
                    "value_vs_own_cpu_max_abs": max_abs(result[0], cpu_outputs[name][0]),
                    "policy_logits_vs_own_cpu_max_abs": max_abs(result[1], cpu_outputs[name][1]),
                    "policy_top1_match_fraction": float(np.mean(
                        np.argmax(result[1], axis=1) == np.argmax(cpu_outputs[name][1], axis=1))),
                }
    if not all(gpu_outputs_finite.values()):
        raise RuntimeError(f"non-finite TensorRT output: {gpu_parity}")

    profiles = {}
    for name, session in sessions.items():
        profiles[name] = []
        for profile in sorted(OUT.glob(f"{name}*.json")):
            if profile.name not in ("plan.json", "summary.json"):
                profiles[name].append(str(profile))
        # Retrieve the engine files for layer fusion metadata without changing them.
    layer_info = {}
    for name in ("original", "packed"):
        engine_dir = cache_root / name / "engine"
        files = sorted(engine_dir.glob("*.engine"))
        if len(files) != 1:
            raise RuntimeError(f"expected one TensorRT engine for {name}, found {len(files)}")
        runtime = trt.Runtime(trt.Logger(trt.Logger.ERROR))
        engine = runtime.deserialize_cuda_engine(files[0].read_bytes())
        if engine is None:
            raise RuntimeError(f"failed to deserialize {files[0]}")
        info = engine.create_engine_inspector().get_engine_information(trt.LayerInformationFormat.JSON)
        layer_info[name] = {
            "engine_sha256": digest(files[0]), "engine_bytes": files[0].stat().st_size,
            "layer_count": engine.num_layers,
            "gemm_mha_v2_layers": info.lower().count("_gemm_mha_v2"),
            "reformat_layers": info.lower().count("reformatting copynode"),
            "inspector": json.loads(info),
        }

    def timings(values):
        return {"p50_ms": statistics.median(values), "mean_ms": statistics.mean(values),
                "p90_ms": sorted(values)[int((len(values) - 1) * .9)], "runs": len(values)}

    speedup = timings(gpu_times["original"])["p50_ms"] / timings(gpu_times["packed"])["p50_ms"]
    result = {
        "state": "COMPLETE", "protocol": "trained_nbt2_packed_export_ab_v1",
        "gpu": gpu_info(), "ort_version": ort.__version__, "providers": ort.get_available_providers(),
        "tensorrt": trt.__version__, "torch": torch.__version__, "cuda": torch.version.cuda,
        "input": {"batch": BATCH, "real_observations": len(rows), "seed": SEED,
                  "features": [{k: row[k] for k in ("id", "game_id", "seed", "ply", "phase", "feature_sha256", "legal_count")}
                               for row in rows], "batch_row_ids": inputs["row_ids"]},
        "identity": {**hashes, "packed_onnx_sha256": digest(packed_model),
                     "search_engine_sha256": digest(ENGINE),
                     "rulespec_sha256": digest(RULES)},
        "cpu_export_parity": cpu_parity, "gpu_vs_cpu_parity": gpu_parity,
        "models": {
            "original": {"path": str(ORIGINAL), "startup_ms": startup["original"],
                         "latency": timings(gpu_times["original"]), "engine": layer_info["original"]},
            "packed": {"path": str(packed_model), "startup_ms": startup["packed"],
                       "latency": timings(gpu_times["packed"]), "engine": layer_info["packed"]},
        },
        "packed_speedup_p50": speedup,
        "cache_root": str(cache_root), "champion_or_baseline_modified": False,
    }
    (OUT / "summary.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"state": result["state"], "cpu_export_parity": cpu_parity,
                      "gpu_parity": gpu_parity, "original": {"latency": result["models"]["original"]["latency"],
                                                               "layers": layer_info["original"]["layer_count"],
                                                               "mha": layer_info["original"]["gemm_mha_v2_layers"]},
                      "packed": {"latency": result["models"]["packed"]["latency"],
                                 "layers": layer_info["packed"]["layer_count"],
                                 "mha": layer_info["packed"]["gemm_mha_v2_layers"]},
                      "packed_speedup_p50": speedup, "output": str(OUT)},
                     indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
