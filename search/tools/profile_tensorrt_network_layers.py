#!/usr/bin/env python3
"""Profile cached batch-32 TensorRT engine layers for r5 and NBT2."""
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import time

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "search/experiments/operator_profile_nbt2_r5_20261125_clean"
ENGINE_HASH = "4f8050039a1971542c34fee7098cbf5a656dd67db252a5ef8eb28bbfb91f1bca"
MODELS = {
    "r5": {
        "path": ROOT / "search/experiments/cloud_champion_r5_20261123/download/champion_r5.onnx",
        "sha256": "83c6e9c4068adb6c550c33fbdccdbdb47c9d867d7d171d80de6d9a12ab232c5c",
        "cache": Path(r"D:\JieqiArchitectureTiming20261125\r5\engine"),
    },
    "nbt2": {
        "path": ROOT / "search/experiments/nbt2_transformer_20261123/cloud_best_epoch05/candidate.onnx",
        "sha256": "46b8301808936994a59aa213a487c84a822d3b4a42d3c2696e2e9f565de0e132",
        "cache": Path(r"D:\JieqiArchitectureTiming20261125\nbt2\engine"),
    },
}
SIMILAR_INPUTS = 0x1125A7
BATCH = 32
WARMUP = 30
PROFILED_RUNS = 50
UNPROFILED_RUNS = 40


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def gpu_info():
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.used,utilization.gpu,temperature.gpu",
         "--format=csv,noheader,nounits"], capture_output=True, text=True,
        timeout=10, check=True)
    return result.stdout.strip()


def make_engine(trt, spec):
    matches = sorted(spec["cache"].glob("*.engine"))
    if len(matches) != 1:
        raise RuntimeError(f"expected one cached TensorRT engine in {spec['cache']}, found {len(matches)}")
    engine_path = matches[0]
    logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(engine_path.read_bytes())
    if engine is None:
        raise RuntimeError(f"TensorRT failed to deserialize {engine_path}")
    return runtime, engine, engine_path


def make_profiler(trt):
    class LayerProfiler(trt.IProfiler):
        def __init__(self):
            super().__init__()
            self.events = []

        def report_layer_time(self, name, milliseconds):
            self.events.append((str(name), float(milliseconds)))

        def clear(self):
            self.events.clear()

    return LayerProfiler()


def make_inputs(torch, engine, seed):
    generator = torch.Generator(device="cuda")
    generator.manual_seed(seed)
    values = {}
    for index in range(engine.num_io_tensors):
        name = engine.get_tensor_name(index)
        if engine.get_tensor_mode(name).name != "INPUT":
            continue
        shape = tuple(engine.get_tensor_shape(name))
        if name == "board":
            tensor = torch.zeros(shape, device="cuda", dtype=torch.float32)
            choice = torch.randint(0, 17, (shape[0], shape[2], shape[3]),
                                   generator=generator, device="cuda")
            for channel in range(16):
                tensor[:, channel] = (choice == channel).to(torch.float32)
            rows = torch.linspace(-1.0, 1.0, shape[2], device="cuda")
            cols = torch.linspace(-1.0, 1.0, shape[3], device="cuda")
            tensor[:, 16] = rows.view(1, -1, 1)
            tensor[:, 17] = cols.view(1, 1, -1)
        else:
            tensor = torch.rand(shape, generator=generator, device="cuda", dtype=torch.float32)
        values[name] = tensor.contiguous()
    return values


def classify_cnn(name):
    low = name.lower()
    if "reformatting copynode" in low:
        return "reformat_copy"
    if "stem/conv" in low:
        return "stem"
    if "/blocks." in low and "/conv" in low:
        return "residual_convolutions"
    if "policy_head" in low or "/policy" in low:
        return "policy_head"
    if "value_head" in low or "/value" in low:
        return "value_head"
    if "global_encoder" in low:
        return "global_encoder"
    return "fused_elementwise_other"


def classify_nbt2_layers(names):
    categories = [None] * len(names)
    starts = []
    for index, name in enumerate(names):
        if "/project_in/MatMul" in name:
            starts.append((index, name.split("/project_in/", 1)[0].split("/blocks_", 1)[-1]))
    block_starts = [index for index, _ in starts]
    if len(block_starts) != 6:
        raise RuntimeError(f"expected six nested blocks, found {len(block_starts)}")

    for block_number, begin in enumerate(block_starts):
        if block_number + 1 < len(block_starts):
            end = block_starts[block_number + 1]
        else:
            end = next((i for i in range(begin, len(names)) if "/policy_to_bias/" in names[i]), len(names))
        boundaries = {}
        marker_pairs = [
            ("attention_0", f"/blocks_{block_number}/attention_0/qkv/MatMul"),
            ("ffn_0", f"/blocks_{block_number}/ffn_0/up_gate/MatMul"),
            ("attention_1", f"/blocks_{block_number}/attention_1/qkv/MatMul"),
            ("ffn_1", f"/blocks_{block_number}/ffn_1/up_gate/MatMul"),
        ]
        for category, marker in marker_pairs:
            found = next((i for i in range(begin, end) if marker in names[i]), None)
            if found is None:
                raise RuntimeError(f"missing layer boundary {marker}")
            boundaries[category] = found
        out_proj = next((i for i in range(begin, end)
                         if f"/blocks_{block_number}/project_out/MatMul" in names[i]), None)
        if out_proj is None:
            raise RuntimeError(f"missing project_out boundary for block {block_number}")
        ordered = [
            ("attention_0_and_norm", boundaries["attention_0"], boundaries["ffn_0"]),
            ("ffn_0_and_norm", boundaries["ffn_0"], boundaries["attention_1"]),
            ("attention_1_and_norm", boundaries["attention_1"], boundaries["ffn_1"]),
            ("ffn_1_and_norm", boundaries["ffn_1"], out_proj),
            ("block_projection_and_residual", begin, boundaries["attention_0"]),
            ("block_projection_and_residual", out_proj, end),
        ]
        for category, left, right in ordered:
            for i in range(left, right):
                categories[i] = category
    for i, name in enumerate(names):
        if categories[i] is not None:
            continue
        low = name.lower()
        if i == 0 or "reformatting copynode" in low:
            categories[i] = "reformat_copy"
        elif i < block_starts[0]:
            categories[i] = "stem_global_encoder"
        elif "policy" in low:
            categories[i] = "policy_head"
        elif "value_head" in low:
            categories[i] = "value_head"
        else:
            categories[i] = "post_trunk_heads_and_fused_other"
    return categories


def run_model(trt, torch, np, model_name, spec):
    runtime, engine, engine_path = make_engine(trt, spec)
    context = engine.create_execution_context()
    if context is None:
        raise RuntimeError(f"failed to create execution context: {model_name}")
    names = json.loads(engine.create_engine_inspector().get_engine_information(
        trt.LayerInformationFormat.JSON))["Layers"]
    if len(names) != engine.num_layers:
        raise RuntimeError(f"layer inspector mismatch for {model_name}")
    categories = ([classify_cnn(name) for name in names] if model_name == "r5"
                  else classify_nbt2_layers(names))
    profiler = make_profiler(trt)
    context.set_input_shape("board", (BATCH, 18, 10, 9))
    context.set_input_shape("global_features", (BATCH, 20))
    tensors = make_inputs(torch, engine, SIMILAR_INPUTS)
    for index in range(engine.num_io_tensors):
        name = engine.get_tensor_name(index)
        shape = tuple(engine.get_tensor_shape(name))
        if engine.get_tensor_mode(name).name == "OUTPUT":
            tensors[name] = torch.empty(shape, device="cuda", dtype=torch.float32)
        context.set_tensor_address(name, tensors[name].data_ptr())
    stream = torch.cuda.Stream()

    def execute():
        if not context.execute_async_v3(stream.cuda_stream):
            raise RuntimeError(f"TensorRT execution failed: {model_name}")

    for _ in range(WARMUP):
        with torch.cuda.stream(stream):
            execute()
    stream.synchronize()

    unprofiled_ms = []
    for _ in range(UNPROFILED_RUNS):
        begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        with torch.cuda.stream(stream):
            begin.record(stream)
            execute()
            end.record(stream)
        end.synchronize()
        unprofiled_ms.append(float(begin.elapsed_time(end)))

    context.profiler = profiler
    profiler_rows = []
    profiled_wall_ms = []
    for _ in range(PROFILED_RUNS):
        profiler.clear()
        begin = time.perf_counter()
        with torch.cuda.stream(stream):
            execute()
        stream.synchronize()
        profiled_wall_ms.append((time.perf_counter() - begin) * 1000.0)
        events = list(profiler.events)
        if len(events) != len(names):
            raise RuntimeError(f"profiler callback count mismatch {model_name}: {len(events)} vs {len(names)}")
        if any(events[index][0] != names[index] for index in range(len(names))):
            mismatch = next(index for index in range(len(names)) if events[index][0] != names[index])
            raise RuntimeError(f"profiler/inspector layer order mismatch {model_name} at {mismatch}: "
                               f"{events[mismatch][0]} != {names[mismatch]}")
        profiler_rows.append(events)
    layer_stats = []
    for index, name in enumerate(names):
        values = [row[index][1] for row in profiler_rows]
        layer_stats.append({"index": index, "name": name, "category": categories[index],
                            "mean_ms": statistics.mean(values),
                            "median_ms": statistics.median(values),
                            "p90_ms": sorted(values)[int((len(values) - 1) * 0.90)],
                            "zero_fraction": sum(value == 0 for value in values) / len(values)})
    group_stats = {}
    for category in sorted(set(categories)):
        per_run = [sum(row[i][1] for i, cat in enumerate(categories) if cat == category)
                   for row in profiler_rows]
        group_stats[category] = {"mean_ms": statistics.mean(per_run),
                                 "median_ms": statistics.median(per_run),
                                 "share_of_reported_layer_ms": statistics.mean(per_run) /
                                     statistics.mean([sum(event[1] for event in row)
                                                      for row in profiler_rows])}
    total_layer_ms = [sum(event[1] for event in row) for row in profiler_rows]
    inspector_json = engine.create_engine_inspector().get_engine_information(
        trt.LayerInformationFormat.JSON)
    return {
        "model": model_name,
        "model_sha256": digest(spec["path"]),
        "engine_path": str(engine_path),
        "engine_sha256": digest(engine_path),
        "engine_layers": engine.num_layers,
        "inputs": {name: {"shape": list(tensor.shape), "dtype": str(tensor.dtype)}
                   for name, tensor in tensors.items() if name in ("board", "global_features")},
        "input_sha256": hashlib.sha256(b"".join(tensors[name].cpu().numpy().tobytes()
                                                   for name in ("board", "global_features"))).hexdigest(),
        "unprofiled_gpu_event_ms": {"median": statistics.median(unprofiled_ms),
                                    "mean": statistics.mean(unprofiled_ms),
                                    "p90": sorted(unprofiled_ms)[int((len(unprofiled_ms) - 1) * .90)],
                                    "runs": len(unprofiled_ms)},
        "profiled_wall_ms": {"median": statistics.median(profiled_wall_ms),
                             "mean": statistics.mean(profiled_wall_ms),
                             "runs": len(profiled_wall_ms)},
        "profiled_sum_layer_ms": {"median": statistics.median(total_layer_ms),
                                  "mean": statistics.mean(total_layer_ms),
                                  "runs": len(total_layer_ms)},
        "groups": group_stats,
        "top_layers": sorted(layer_stats, key=lambda x: x["median_ms"], reverse=True)[:35],
        "layers": layer_stats,
        "engine_inspector_json": inspector_json,
    }


def write_report(path, plan, results):
    lines = ["# r5 CNN 与训练后 NBT2 TensorRT 算子级计时", "",
             "本报告读取上一轮比较中同一 RTX 3060、batch32 的 TensorRT engine cache，未重新建引擎。使用 TensorRT 10.4 `IProfiler` 对 engine 内每个融合层计时；对每个模型生成相同 shape、同 seed、值域合理的合成输入。TensorRT 内部 profiling 关闭 CUDA Graph，单层时延不能与生产的 CUDA Graph/ORT Session.Run 毫秒数直接等同。另记录未开启 profiler 时的 CUDA event 端到端 engine 时间，作为实现校验。", "",
             f"RTX 3060 / driver: `{plan['gpu_before']}`。",
             f"搜索 exe SHA-256：`{plan.get('engine_sha256', plan.get('search_engine_sha256'))}`；冻结基线及生产文件均未修改。", "",
             f"固定 batch={BATCH}；无 profiler 预热 {WARMUP} 次、计时 {UNPROFILED_RUNS} 次；开启 IProfiler 后逐层采样 {PROFILED_RUNS} 次。层级测量会插入 profiler 同步，主要用于层间归因。", "",
             "## Aggregate Layer Groups", "", "分组耗时为每次推理报告的 TensorRT layer time 总和，单位 ms。NBT2 的 attention/FFN 分组按 engine layer 顺序中具名 QKV 与 FFN MatMul 边界切段，包含其间相关的融合、归一化和残差层，因此不是纯 attention kernel 分类。", "",
             "| 网络 | 分组 | 中位数 ms | 平均 ms | TRT layer 时间占比 |", "|---|---|---:|---:|---:|"]
    for result in results:
        for name, group in sorted(result["groups"].items(), key=lambda item: item[1]["mean_ms"], reverse=True):
            lines.append(f"| {result['model']} | {name} | {group['median_ms']:.4f} | {group['mean_ms']:.4f} | {group['share_of_reported_layer_ms'] * 100:.1f}% |")
    lines += ["", "## End-to-end", "", "| 网络 | 无 profiler CUDA event p50 ms | profiler callback 层耗时总和 p50 ms | profiler wall p50 ms | TRT 层数 |", "|---|---:|---:|---:|---:|"]
    for result in results:
        lines.append(f"| {result['model']} | {result['unprofiled_gpu_event_ms']['median']:.4f} | {result['profiled_sum_layer_ms']['median']:.4f} | {result['profiled_wall_ms']['median']:.4f} | {result['engine_layers']} |")
    lines += ["", "## Slowest Layers", "", "| 网络 | # | 中位数 ms | 均值 ms | 占总层时比例 | layer name |", "|---:|---:|---:|---:|---:|---|"]
    for result in results:
        total = result["profiled_sum_layer_ms"]["mean"]
        for layer in result["top_layers"][:20]:
            share = 100.0 * layer["mean_ms"] / total if total else 0.0
            lines.append(f"| {result['model']} | {layer['index']} | {layer['median_ms']:.4f} | {layer['mean_ms']:.4f} | {share:.1f}% | `{layer['name']}` |")
    lines += ["", "## Reading", "", "ORT profiling previously reported one `TRTKernel_graph_main_graph` event per invocation; TensorRT IProfiler now subdivides that fused provider node into engine layers. A high share in NBT2 attention/FFN ranges identifies where engineering should focus, but layer timings are diagnostic and subject to profiler overhead. Compare group shares and repeated-layer costs; do not sum this report with CPU search timing or treat IProfiler wall time as production throughput.", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    if OUT.exists():
        raise SystemExit(f"output exists: {OUT}")
    if digest(ROOT / "search/production_v2_20261114/jieqi_root_policy.exe") != ENGINE_HASH:
        raise SystemExit("frozen search executable identity mismatch")
    for name, spec in MODELS.items():
        if digest(spec["path"]) != spec["sha256"]:
            raise SystemExit(f"model identity mismatch: {name}")
    OUT.mkdir(parents=True)
    env_paths = [r"D:\JieqiTensorRT_ort1202\runtime\tensorrt_libs",
                 r"D:\cuda_dll",
                 r"C:\Users\64907\anaconda3\envs\jieqi\Lib\site-packages\torch\lib"]
    os.environ["PATH"] = os.pathsep.join(env_paths + [os.environ.get("PATH", "")])
    for path in env_paths:
        os.add_dll_directory(path)
    import tensorrt as trt
    import torch
    if torch.cuda.get_device_name(0) != "NVIDIA GeForce RTX 3060":
        raise RuntimeError(f"unexpected GPU: {torch.cuda.get_device_name(0)}")
    plan = {"protocol": "tensorrt_engine_layer_profile_v1",
            "created_local": time.strftime("%Y-%m-%d %H:%M:%S%z"),
            "gpu_before": gpu_info(), "tensorrt": trt.__version__,
            "torch": torch.__version__, "cuda": torch.version.cuda,
            "batch": BATCH, "warmup": WARMUP,
            "unprofiled_runs": UNPROFILED_RUNS, "profiled_runs": PROFILED_RUNS,
            "input_seed": SIMILAR_INPUTS,
            "search_engine_sha256": ENGINE_HASH,
            "production_and_frozen_baseline_modified": False}
    (OUT / "plan.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    results = []
    for name in ("r5", "nbt2"):
        print(f"PROFILE {name}: cached TensorRT engine", flush=True)
        result = run_model(trt, torch, None, name, MODELS[name])
        results.append(result)
        (OUT / f"{name}_layers.json").write_text(
            json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"DONE {name}: layers={result['engine_layers']} "
              f"event_ms={result['unprofiled_gpu_event_ms']['median']:.4f} "
              f"profile_layer_ms={result['profiled_sum_layer_ms']['median']:.4f}", flush=True)
        del result
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    summary = {"state": "COMPLETE", "plan": plan, "results": results,
               "gpu_after": gpu_info()}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    write_report(OUT / "report.md", plan, results)
    print(json.dumps({"state": summary["state"], "gpu_after": summary["gpu_after"],
                      "report": str(OUT / "report.md"),
                      "groups": {r["model"]: r["groups"] for r in results}},
                     indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
