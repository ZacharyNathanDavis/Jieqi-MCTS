#!/usr/bin/env python3
"""Compare per-worker TensorRT sessions with one shared batched session."""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import threading
import time

ROOT = Path(__file__).resolve().parents[2]
BASELINE = ROOT / "baselines/B20261119_epoch03_graphchance"
DEFAULT_BUILD = ROOT / "search/shared_inference_benchmark_build"
DEFAULT_EXE = DEFAULT_BUILD / "shared_inference_selfplay_benchmark.exe"
DEFAULT_MODEL = BASELINE / "bundle/cnn128x6_lambda07_policy.onnx"
DEFAULT_RULES = BASELINE / "bundle/rulespec.yaml"
DEFAULT_SEED = BASELINE / "runtime_cache_seed"


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def free_ram_gib() -> float:
    class MemoryStatus(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
    status = MemoryStatus()
    status.dwLength = ctypes.sizeof(status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        return -1.0
    return status.ullAvailPhys / (1024 ** 3)


def gpu_snapshot():
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.used,utilization.gpu",
             "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5,
        )
        return result.stdout.strip().splitlines() if result.returncode == 0 else []
    except (OSError, subprocess.SubprocessError):
        return []


class ResourceSampler:
    def __init__(self):
        self.samples = []
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self.thread.start()

    def _run(self):
        while not self.stop_event.is_set():
            self.samples.append({"elapsed_seconds": time.monotonic() - self.started,
                                 "free_ram_gib": free_ram_gib(), "gpu": gpu_snapshot()})
            self.stop_event.wait(1.0)

    def stop(self):
        self.stop_event.set()
        self.thread.join()

    def __enter__(self):
        self.started = time.monotonic()
        self.start()
        return self

    def __exit__(self, *_):
        self.stop()


def prepare_session_cache(cache: Path, seed: Path):
    cache.mkdir(parents=True, exist_ok=False)
    if seed.is_dir():
        shutil.copytree(seed, cache, dirs_exist_ok=True)
        for path in cache.rglob("*"):
            if path.is_file():
                path.chmod(0o666)
    (cache / "epoch03_b32").mkdir(exist_ok=True)


def run_case(args, out: Path, mode: str, wait_us: int, repeat: int):
    case_dir = out / f"{mode}_wait{wait_us}_repeat{repeat:02d}"
    case_dir.mkdir()
    sessions = 1 if mode == "shared" else args.workers
    cache_root = case_dir / "cache"
    cache_root.mkdir()
    for index in range(sessions):
        prepare_session_cache(cache_root / ("shared" if mode == "shared" else f"worker_{index}"), args.cache_seed)
    # The C++ probe sets ORT cache variables itself. Keep this path ASCII so
    # the Windows narrow environment API does not corrupt the Chinese workspace path.
    cache_arg = cache_root.relative_to(ROOT).as_posix()
    command = [str(args.exe), mode, str(args.model), str(args.rulespec), cache_arg,
               str(args.workers), str(args.games_per_worker), str(args.simulations),
               str(wait_us if mode == "shared" else 0), str(args.seed_base), str(args.move_limit_plies)]
    env = os.environ.copy()
    trt_lib = Path(os.environ.get("JIEQI_TENSORRT_LIB", r"D:\JieqiTensorRT_ort1202\runtime\tensorrt_libs"))
    cuda_lib = Path(os.environ.get("JIEQI_CUDA_LIB", r"D:\cuda_dll"))
    env["PATH"] = os.pathsep.join(map(str, [args.exe.parent, BASELINE / "bundle", trt_lib,
                                             cuda_lib, env.get("PATH", "")]))
    sampler = ResourceSampler()
    started = time.monotonic()
    with sampler:
        proc = subprocess.run(command, cwd=ROOT, env=env, capture_output=True,
                              text=True, encoding="utf-8", errors="replace",
                              timeout=args.timeout_seconds)
    elapsed = time.monotonic() - started
    (case_dir / "stdout.log").write_text(proc.stdout, encoding="utf-8")
    (case_dir / "stderr.log").write_text(proc.stderr, encoding="utf-8")
    if proc.returncode != 0:
        raise RuntimeError(f"{mode} run failed ({proc.returncode}); see {case_dir}")
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    payload.update({"repeat": repeat, "wait_us": wait_us,
                    "wall_seconds": elapsed, "resource_samples": sampler.samples})
    (case_dir / "result.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--exe", type=Path, default=DEFAULT_EXE)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--rulespec", type=Path, default=DEFAULT_RULES)
    parser.add_argument("--cache-seed", type=Path, default=DEFAULT_SEED)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--games-per-worker", type=int, default=2)
    parser.add_argument("--simulations", type=int, default=1024)
    parser.add_argument("--wait-us", nargs="+", type=int, default=[0, 500])
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--seed-base", type=int, default=711200000)
    parser.add_argument("--move-limit-plies", type=int, default=400)
    parser.add_argument("--timeout-seconds", type=int, default=1800)
    args = parser.parse_args()
    if args.workers < 1 or args.workers > 4:
        parser.error("local self-play benchmark is limited to 1..4 workers")
    if args.games_per_worker < 1 or args.simulations < 1 or args.repeats < 1:
        parser.error("games, simulations, and repeats must be positive")
    if any(wait < 0 for wait in args.wait_us):
        parser.error("wait-us values must be nonnegative")
    for path in (args.exe, args.model, args.rulespec):
        if not path.is_file():
            parser.error(f"missing input: {path}")
    args.out = args.out.resolve()
    if args.out.exists():
        parser.error(f"output directory exists: {args.out}")
    args.out.mkdir(parents=True)
    plan = {
        "protocol": "shared_joint_inference_selfplay_v1",
        "workers": args.workers, "games_per_worker": args.games_per_worker,
        "simulations": args.simulations, "graph_depth": 16,
        "batch_rounds": 32, "movetime_ms": 0,
        "modes": ["independent", *[f"shared_wait_{x}us" for x in args.wait_us]],
        "wait_us": args.wait_us, "repeats": args.repeats,
        "seed_base": args.seed_base,
        "move_limit_plies": args.move_limit_plies,
        "engine_sha256": digest(args.exe), "model_sha256": digest(args.model),
        "rulespec_sha256": digest(args.rulespec),
        "runtime_cache_seed": str(args.cache_seed.resolve()),
        "production_baseline_modified": False,
    }
    (args.out / "plan.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    cases = []
    for repeat in range(args.repeats):
        mode_order = [("independent", 0), *(('shared', wait) for wait in args.wait_us)]
        if repeat % 2:
            mode_order.reverse()
        for mode, wait in mode_order:
            cases.append(run_case(args, args.out, mode, wait, repeat))

    independent = {row["repeat"]: row for row in cases if row["mode"] == "independent"}
    for row in cases:
        baseline = independent[row["repeat"]]
        row["throughput_ratio_to_independent"] = (
            row["positions_per_hour"] / baseline["positions_per_hour"]
            if baseline["positions_per_hour"] else None)
        row["same_trajectories_as_independent"] = (
            row["trajectory_hashes"] == baseline["trajectory_hashes"] and
            row["results"] == baseline["results"])
    summary = {"state": "COMPLETE", "plan": plan, "runs": cases,
               "trajectory_parity_all": all(row["same_trajectories_as_independent"] for row in cases),
               "results_path": str(args.out)}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"state": summary["state"],
                      "trajectory_parity_all": summary["trajectory_parity_all"],
                      "runs": [{key: row.get(key) for key in
                                ("mode", "wait_us", "repeat", "games", "plies", "run_seconds",
                                 "positions_per_hour", "throughput_ratio_to_independent",
                                 "same_trajectories_as_independent", "service")}
                               for row in cases]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
