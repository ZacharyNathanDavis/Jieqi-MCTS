"""Measure complete one-process, warmed production searches at a time budget."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import statistics
import time

from graph_runtime import UciProcess

ROOT = Path(__file__).resolve().parents[2]
PRODUCTION = ROOT / "search/production_v2_20261114"
MODEL_SHA = "f48941a940e460ce03c8660f73344a635900540add081f9aaae3ecd67fe1bc4a"


def fields(line):
    return dict(t.split("=", 1) for t in line.split()[1:] if "=" in t)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--engine", type=Path, default=PRODUCTION / "jieqi_root_policy.exe")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--trials", type=int, default=5)
    p.add_argument("--movetime-ms", type=int, default=1000)
    a = p.parse_args()
    if a.trials < 1 or a.movetime_ms < 1:
        p.error("positive trials and movetime required")
    a.out.mkdir(parents=True, exist_ok=False)
    model = PRODUCTION / "cnn128x6_lambda07_policy.onnx"
    rules = PRODUCTION / "rulespec.yaml"
    if sha(model) != MODEL_SHA:
        raise RuntimeError("expected the promoted 61% epoch 3 network")
    env = os.environ.copy()
    env.pop("JIEQI_ORT_PROFILE_PREFIX", None)
    env["PATH"] = os.pathsep.join([
        str(a.engine.resolve().parent),
        env.get("JIEQI_TENSORRT_LIB", r"D:\JieqiTensorRT_ort1202\runtime\tensorrt_libs"),
        env.get("JIEQI_CUDA_LIB", r"D:\cuda_dll"), env.get("PATH", "")])
    env["JIEQI_TRT_ENGINE_CACHE_PATH"] = str(PRODUCTION / "tensorrt_cache/epoch03_b32")
    env["JIEQI_TRT_TIMING_CACHE_PATH"] = str(PRODUCTION / "tensorrt_cache/timing.cache")
    options = ["--model", model, "--rulespec", rules, "--network-v2",
               "--graph-chance", "--worlds", "1", "--sims", "10000000",
               "--graph-depth", "16", "--batch-rounds", "32", "--graph-recursive-q",
               "--tensorrt-fixed-batch", "32", "--ort-io-binding",
               "--warmup-joint-batches", "--movetime", str(a.movetime_ms)]
    cases = [{"name": "opening", "seed": 410000000, "ply": 0, "moves": []}]
    for number, ply in [(10, 32), (14, 80), (16, 100)]:
        game = json.loads((ROOT / f"search/experiments/full_training_pika_20261114/game_{number:03d}.json").read_text())
        cases.append({"name": f"game_{number:03d}_ply{ply}", "seed": game["seed"],
                      "ply": ply, "moves": game["moves"][:ply]})
    engine = UciProcess(a.engine.resolve(), options, cwd=ROOT, env=env, name="trt-movetime")
    rows = []
    try:
        startup = engine.command("isready", "readyok", timeout=240)
        backend = next(line for line in startup if line.startswith("[jieqi_uci] cuda_ep="))
        if not all(s in backend.split() for s in ["tensorrt_ep=1", "trt_fixed_batch=32", "io_binding=1"]):
            raise RuntimeError("wrong inference backend: " + backend)
        config = engine.command("jqconfig", "config ")
        (a.out / "startup.log").write_text("\n".join(startup + config) + "\n", encoding="utf-8")
        # Warm the search and GPU clocks separately from session warmup.
        engine.command("jqseed 400000001", "ok seed")
        engine.command("jqdecide", "bestmove ", timeout=30)
        for trial in range(a.trials):
            # Interleave cases; reverse their order on alternate trials.
            for case in (cases if trial % 2 == 0 else list(reversed(cases))):
                seed = case["seed"] + trial * 7919 if not case["moves"] else case["seed"]
                engine.command(f"jqseed {seed}", "ok seed")
                for ply, move in enumerate(case["moves"]):
                    reply = engine.command(f"jqapply {move}", "apply ")[-1]
                    if not reply.startswith("apply ok ") or fields(reply)["ply"] != str(ply + 1):
                        raise RuntimeError(f"invalid history {case['name']} ply={ply}: {reply}")
                search_seed = 420000000 + trial * 104729
                engine.command(f"jqsearchseed {search_seed}", "ok searchseed")
                legal = fields(engine.command("jqlegal", "legal ")[-1])["moves"].split(",")
                started = time.perf_counter()
                lines = engine.command("jqdecide", "bestmove ", timeout=30)
                elapsed_ms = (time.perf_counter() - started) * 1000
                timing = fields(next(x for x in lines if x.startswith("graphtiming ")))
                stats = fields(next(x for x in lines if x.startswith("stats ")))
                cache = fields(next(x for x in lines if x.startswith("valuecache ")))
                bestmove = next(x.split()[1] for x in lines if x.startswith("bestmove "))
                if bestmove not in legal:
                    raise RuntimeError(f"illegal bestmove {bestmove}")
                completed = int(timing["simulations"])
                row = {"case": case["name"], "trial": trial, "search_seed": search_seed,
                       "completed_simulations": completed, "elapsed_ms": elapsed_ms,
                       "simulations_per_second": completed / (elapsed_ms / 1000),
                       "nn_evals": int(stats["nn_evals"]), "nn_ms": int(stats["nn_us"]) / 1000,
                       "physical_network_rows": int(cache["network_rows"]),
                       "network_calls": int(cache["calls"]), "bestmove": bestmove,
                       "graph_timing": timing}
                rows.append(row)
                (a.out / f"{case['name']}_{trial}.log").write_text("\n".join(lines) + "\n", encoding="utf-8")
                with (a.out / "progress.jsonl").open("a", encoding="utf-8") as log:
                    log.write(json.dumps(row) + "\n")
                print(f"{case['name']} trial={trial} sims={completed} elapsed_ms={elapsed_ms:.2f} nn_ms={row['nn_ms']:.2f} bestmove={bestmove}", flush=True)
    finally:
        engine.close()
    summary = {}
    for case in cases:
        r = [x for x in rows if x["case"] == case["name"]]
        summary[case["name"]] = {
            "trials": len(r),
            "simulations_median": statistics.median(x["completed_simulations"] for x in r),
            "simulations_min": min(x["completed_simulations"] for x in r),
            "simulations_max": max(x["completed_simulations"] for x in r),
            "elapsed_ms_median": statistics.median(x["elapsed_ms"] for x in r),
            "throughput_median": statistics.median(x["simulations_per_second"] for x in r),
            "nn_ms_median": statistics.median(x["nn_ms"] for x in r)}
    result = {"created_utc": datetime.now(timezone.utc).isoformat(),
              "movetime_ms": a.movetime_ms, "backend": backend, "batch": 32,
              "engine_sha256": sha(a.engine), "model_sha256": sha(model),
              "timed_region": "jqdecide through bestmove; includes CPU search, fresh H2D/D2H, inference, backup, cleanup and diagnostics; excludes initialization and warmup",
              "summary": summary, "rows": rows}
    (a.out / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
