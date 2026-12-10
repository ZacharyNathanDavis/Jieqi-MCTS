"""Matched fixed-simulation measurements for isolated CPU audit executables."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import statistics
import time

from graph_runtime import UciProcess
from measure_tensorrt_movetime import MODEL_SHA, PRODUCTION, ROOT, fields, sha

OUT = ROOT / "search/experiments/cpu_search_audit_20261118"


def cases():
    result = []
    previous = ROOT / "search/experiments/selfplay_3games_1s_phases_20261118"
    for f in sorted(previous.glob("game_???.json")):
        game = json.loads(f.read_text(encoding="utf-8"))
        for phase in ["opening", "middlegame", "endgame"]:
            steps = [r for r in game["steps"] if r["phase"] == phase]
            step = steps[len(steps) // 2]
            ply = step["ply"] - 1
            result.append({"name": f"game{game['game_id']}_{phase}_ply{ply}", "phase": phase,
                           "seed": game["seed"], "ply": ply, "moves": game["moves"][:ply]})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variants", nargs="+", default=["production", "profile"])
    parser.add_argument("--trials", type=int, default=2)
    parser.add_argument("--sims", type=int, default=4096)
    parser.add_argument("--tag", default="attribution")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--engine", action="append", default=[], metavar="NAME=PATH")
    parser.add_argument("--movetime-ms", type=int, default=0)
    args = parser.parse_args()
    if args.trials < 1 or args.sims < 1 or args.movetime_ms < 0:
        parser.error("positive trials/sims and nonnegative movetime required")
    overrides = {}
    for item in args.engine:
        name, separator, path = item.partition("=")
        if not separator or not name or not Path(path).is_file():
            parser.error("--engine requires NAME=PATH to an existing file")
        overrides[name] = Path(path).resolve()
    out = args.out.resolve() if args.out else OUT / args.tag
    out.mkdir(exist_ok=False)
    model = PRODUCTION / "cnn128x6_lambda07_policy.onnx"
    if sha(model) != MODEL_SHA:
        raise RuntimeError("wrong network")
    production_sha = sha(PRODUCTION / 'jieqi_root_policy.exe')
    env = os.environ.copy()
    env.pop("JIEQI_ORT_PROFILE_PREFIX", None)
    env["PATH"] = os.pathsep.join([str(PRODUCTION), r"D:\JieqiTensorRT_ort1202\runtime\tensorrt_libs", r"D:\cuda_dll", env.get("PATH", "")])
    env["JIEQI_TRT_ENGINE_CACHE_PATH"] = str(PRODUCTION / "tensorrt_cache/epoch03_b32")
    env["JIEQI_TRT_TIMING_CACHE_PATH"] = str(PRODUCTION / "tensorrt_cache/timing.cache")
    options = ["--model", model, "--rulespec", PRODUCTION / "rulespec.yaml", "--network-v2",
               "--graph-chance", "--worlds", "1", "--sims", str(args.sims), "--graph-depth", "16",
               "--batch-rounds", "32", "--graph-recursive-q", "--tensorrt-fixed-batch", "32",
               "--ort-io-binding", "--warmup-joint-batches"]
    if args.movetime_ms:
        options.extend(["--movetime", str(args.movetime_ms)])
    sample = cases()
    executables = {name: overrides.get(name) or (PRODUCTION / "jieqi_root_policy.exe" if name == "production" else OUT / name / "jieqi_root_policy.exe") for name in args.variants}
    engine_hashes = {name: sha(path) for name, path in executables.items()}
    (out / "plan.json").write_text(json.dumps({"utc": datetime.now(timezone.utc).isoformat(),
        "cases": sample, "trials": args.trials, "sims": args.sims, "movetime_ms": args.movetime_ms,
        "options": list(map(str, options)), "engine_overrides": {k: str(v) for k, v in overrides.items()},
        "production_sha256": production_sha, "model_sha256": sha(model), "engine_sha256": engine_hashes}, indent=2), encoding="utf-8")
    rows = []
    engines = {}
    try:
        # Warm every process before measurements; only one search runs at a time.
        for name in args.variants:
            exe = executables[name]
            env["PATH"] = str(exe.parent.resolve()) + os.pathsep + env["PATH"]
            engine = UciProcess(exe, options, cwd=ROOT, env=env, name=name)
            engines[name] = engine
            startup = engine.command("isready", "readyok", timeout=240)
            backend = next(x for x in startup if x.startswith("[jieqi_uci] cuda_ep="))
            if not all(x in backend.split() for x in ["tensorrt_ep=1", "trt_fixed_batch=32", "io_binding=1"]):
                raise RuntimeError(backend)
            (out / f"{name}_startup.log").write_text("\n".join(startup), encoding="utf-8")
            engine.command("jqseed 918179999", "ok seed")
            engine.command("jqdecide", "bestmove ", timeout=60)
        for trial in range(args.trials):
            for case in (sample if trial % 2 == 0 else list(reversed(sample))):
                names = args.variants if trial % 2 == 0 else list(reversed(args.variants))
                for name in names:
                    engine = engines[name]
                    engine.command(f"jqseed {case['seed']}", "ok seed")
                    for i, move in enumerate(case['moves']):
                        reply = engine.command(f"jqapply {move}", "apply ")[-1]
                        if not reply.startswith('apply ok ') or fields(reply).get('ply') != str(i + 1):
                            raise RuntimeError(reply)
                    legal = fields(engine.command('jqlegal', 'legal ')[-1])['moves'].split(',')
                    engine.command(f"jqsearchseed {810000000 + trial * 104729}", "ok searchseed")
                    started = time.perf_counter()
                    lines = engine.command('jqdecide', 'bestmove ', timeout=120)
                    wall = 1000 * (time.perf_counter() - started)
                    bestmove = next(x.split()[1] for x in lines if x.startswith('bestmove '))
                    if bestmove not in legal:
                        raise RuntimeError('illegal move')
                    graph = fields(next(x for x in lines if x.startswith('graphtiming ')))
                    stats = fields(next(x for x in lines if x.startswith('stats ')))
                    audit_lines = [x for x in lines if x.startswith('cpuaudit ')]
                    row = {"variant": name, "trial": trial, "case": case['name'], "phase": case['phase'],
                           "wall_ms": wall, "nn_ms": int(stats['nn_us']) / 1000,
                           "nn_evals": int(stats['nn_evals']), "bestmove": bestmove,
                           "graph": graph, "audit": fields(audit_lines[0]) if audit_lines else {},
                           "rootstats": [x for x in lines if x.startswith('rootstat ')]}
                    completed = int(graph['simulations'])
                    if completed < 1 or completed > args.sims or (not args.movetime_ms and completed != args.sims):
                        raise RuntimeError('wrong simulation count')
                    rows.append(row)
                    (out / f"{name}_{case['name']}_{trial}.log").write_text('\n'.join(lines) + '\n', encoding='utf-8')
                    with (out / 'progress.jsonl').open('a', encoding='utf-8') as f:
                        f.write(json.dumps(row) + '\n')
                    print(f"{name} {case['name']} trial={trial} wall={wall:.1f} nn={row['nn_ms']:.1f}", flush=True)
    finally:
        for engine in engines.values():
            engine.close()
    baseline = args.variants[0]
    equality = {}
    for name in args.variants[1:]:
        pairs = [(a, b) for a in rows if a['variant'] == baseline for b in rows
                 if b['variant'] == name and (a['trial'], a['case']) == (b['trial'], b['case'])]
        equality[name] = {'pairs': len(pairs),
                         'rootstats_equivalence_expected': not bool(args.movetime_ms),
                         'rootstats_equal': all(a['rootstats'] == b['rootstats'] for a, b in pairs),
                         'nn_evals_equal': all(a['nn_evals'] == b['nn_evals'] for a, b in pairs),
                         'bestmove_equal': all(a['bestmove'] == b['bestmove'] for a, b in pairs),
                         'wall_speedup_median': statistics.median(a['wall_ms'] / b['wall_ms'] for a, b in pairs),
                         'simulations_ratio_median': statistics.median(int(b['graph']['simulations']) / int(a['graph']['simulations']) for a, b in pairs),
                         'throughput_ratio_median': statistics.median((int(b['graph']['simulations']) / b['wall_ms']) / (int(a['graph']['simulations']) / a['wall_ms']) for a, b in pairs),
                         'cpu_residual_speedup_median': statistics.median((a['wall_ms'] - a['nn_ms']) / (b['wall_ms'] - b['nn_ms']) for a, b in pairs)}
    result = {'rows': rows, 'equivalence': equality, 'comparison_mode': 'fixed_time' if args.movetime_ms else 'fixed_simulations',
              'production_unchanged': sha(PRODUCTION / 'jieqi_root_policy.exe') == production_sha and sha(model) == MODEL_SHA,
              'engines_unchanged': all(sha(path) == engine_hashes[name] for name, path in executables.items())}
    (out / 'summary.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(equality, indent=2), flush=True)


if __name__ == '__main__':
    main()
