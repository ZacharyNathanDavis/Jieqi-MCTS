"""Small dependency-free building blocks shared by the server and workers."""
import contextlib
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[2]
TOOLS = ROOT / "search/tools"
sys.path.insert(0, str(TOOLS))


def read_json(path, default=None):
    path = Path(path)
    if not path.exists() and default is not None:
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(value, stream, indent=2, allow_nan=False, ensure_ascii=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def object_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def available_ram():
    if sys.platform.startswith("linux"):
        info = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
        host = int(info["MemAvailable"].split()[0]) * 1024
        # Container limits can be much lower than the host's /proc/meminfo.
        for limit, current in [("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.current"),
                               ("/sys/fs/cgroup/memory/memory.limit_in_bytes", "/sys/fs/cgroup/memory/memory.usage_in_bytes")]:
            try:
                cap = int(Path(limit).read_text()) - int(Path(current).read_text())
                host = min(host, max(0, cap))
            except (OSError, ValueError):
                pass
        return host
    return 8 * 1024**3  # conservative test/dev fallback; production deploy is Linux


def cpu_count():
    count = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if quota != "max":
            count = min(count, max(1, math.ceil(int(quota) / int(period))))
    except (OSError, ValueError):
        pass
    return count


def load_config(path):
    config = read_json(path)
    config.setdefault("opening_budget_plies", 0)
    config.setdefault("opening_simulations", 2048)
    config.setdefault("gate_movetime_ms", 0)
    if config.get("schema") != "jieqi_training_platform_v1":
        raise ValueError("unsupported platform configuration")
    positive = ["games_per_round", "simulations", "window_rounds", "max_train_positions",
                "max_validation_positions", "epochs", "patience", "gate_games", "gate_workers", "gate_simulations"]
    for key in positive:
        if not isinstance(config[key], int) or isinstance(config[key], bool) or config[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if config["games_per_round"] < 20 or config["gate_games"] < 20 or config["gate_games"] % 2:
        raise ValueError("collect at least 20 games; gate requires an even number >=20")
    if config["backend"] not in ("cuda", "tensorrt") or config["movetime_ms"] != 0:
        raise ValueError("production uses cuda/tensorrt and a fixed simulation budget (movetime_ms=0)")
    for key in ("validation_fraction", "target_mix", "minimum_score"):
        if not math.isfinite(config[key]) or not 0 <= config[key] <= 1:
            raise ValueError(f"invalid {key}")
    if not 0 < config["validation_fraction"] < 0.5 or config["minimum_score"] < 0.5:
        raise ValueError("invalid validation split or promotion score")
    for key in ("learning_rate", "weight_decay", "policy_weight", "anchor_value_weight",
                "anchor_policy_weight", "surprise_cap", "max_validation_regression", "move_temperature"):
        if not math.isfinite(config[key]) or config[key] < 0:
            raise ValueError(f"invalid {key}")
    config.setdefault('training_mode','selfplay')
    config.setdefault('stall_timeout_seconds',1800)
    if not isinstance(config['stall_timeout_seconds'],int) or config['stall_timeout_seconds']<60:
        raise ValueError('stall timeout must be at least 60 seconds')
    config.setdefault('stage_retries',1)
    if not isinstance(config['stage_retries'],int) or not 0<=config['stage_retries']<=2:
        raise ValueError('stage retries must be 0..2')
    if config['training_mode'] not in ('selfplay','mixed_abj20'):
        raise ValueError('unsupported training mode')
    epoch_limit=5 if config['training_mode']=='mixed_abj20' else 4
    if config["learning_rate"] == 0 or config["epochs"] > epoch_limit:
        raise ValueError(f"learning rate must be positive; epoch limit is {epoch_limit}")
    if config['training_mode']=='mixed_abj20' and not config.get('abj_dataset'):
        raise ValueError('mixed training needs an ABJ replay pool')
    if (config["surprise_cap"] < 1 or not isinstance(config["max_rounds"], int) or config["max_rounds"] < 0
            or not isinstance(config["temperature_plies"], int) or config["temperature_plies"] < 0
            or config["min_disk_free_gib"] < 1 or not math.isfinite(config["min_disk_free_gib"])):
        raise ValueError("invalid surprise cap, round limit, temperature length or disk reserve")
    if not isinstance(config["max_cloud_workers"], int) or not 1 <= config["max_cloud_workers"] <= 13:
        raise ValueError("max_cloud_workers must be 1..13")
    if (not isinstance(config["opening_budget_plies"], int) or config["opening_budget_plies"] < 0
            or not isinstance(config["opening_simulations"], int) or config["opening_simulations"] < 1
            or not isinstance(config["gate_movetime_ms"], int) or config["gate_movetime_ms"] < 0):
        raise ValueError("invalid opening schedule or arena time budget")
    for key in ("auto_promote", "require_paired_lower_bound", "mirror", "clearml"):
        if not isinstance(config[key], bool):
            raise ValueError(f"{key} must be true or false")
    if config["batch_size"] != "auto" and (not isinstance(config["batch_size"], int) or config["batch_size"] < 1):
        raise ValueError("batch_size must be auto or a positive integer")
    if config["workers"] != "auto" and (not isinstance(config["workers"], int) or config["workers"] < 1):
        raise ValueError("workers must be auto or a positive integer")
    return config


def writable(path):
    path = Path(path).resolve()
    if path == ROOT or path == ROOT / "baselines" or path.is_relative_to(ROOT / "baselines"):
        raise ValueError("platform writes must stay outside the frozen baseline")
    return path


def select_data_root(value):
    if value != "auto":
        return writable(value)
    manifest = read_json(ROOT / "manifest.json", {})
    folder = "jieqi-platform-mistboard" if manifest.get("rule_family") == "mistboard_jieqi" else "jieqi-platform"
    candidates = [ROOT / "runs/platform"]
    if sys.platform.startswith("linux") and Path("/root/autodl-tmp").is_dir():
        candidates.append(Path("/root/autodl-tmp") / folder)
    if sys.platform.startswith("linux") and Path("/localdisk-tmp").is_dir():
        candidates.append(Path("/localdisk-tmp") / folder)
    return max(candidates, key=lambda p: shutil.disk_usage(next(a for a in [p, *p.parents] if a.exists())).free).resolve()


def resolve_profile(config, gpu_memory=0):
    linux_cloud = sys.platform.startswith("linux") and (ROOT / "manifest.json").is_file()
    limit = min(13, int(config.get("max_cloud_workers", 13))) if linux_cloud else 4
    # Initial safe recommendation, not a claim of measured optimum. User may override.
    recommendation = max(1, min(limit, cpu_count() // 2, int(gpu_memory / 1024**3) // 2 or 1))
    workers = recommendation if config["workers"] == "auto" else config["workers"]
    if not 1 <= workers <= limit or config["gate_workers"] > limit:
        raise ValueError(f"worker count exceeds this host's limit {limit}")
    batch = config["batch_size"]
    if batch == "auto":
        batch = 256 if gpu_memory >= 22 * 1024**3 else 128 if gpu_memory >= 11 * 1024**3 else 64
    return {"workers": workers, "batch_size": batch, "cloud_workers": linux_cloud,
            "cpu_threads": min(8, max(1, cpu_count() // 2))}


@contextlib.contextmanager
def exclusive_lock(path):
    """OS lock survives stale PID files and is released after crashes."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as stream:
        stream.seek(0)
        if os.name == "nt":
            import msvcrt
            if path.stat().st_size == 0:
                stream.write(b"0")
                stream.flush()
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            if os.name == "nt":
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)


def model_record(onnx, checkpoint, **extra):
    return {"onnx": str(Path(onnx).resolve()), "checkpoint": str(Path(checkpoint).resolve()),
            "onnx_sha256": digest(onnx), "checkpoint_sha256": digest(checkpoint), **extra}


def verify_model(record):
    for key, hash_key in [("onnx", "onnx_sha256"), ("checkpoint", "checkpoint_sha256")]:
        if digest(record[key]) != record[hash_key]:
            raise ValueError(f"model artifact changed: {record[key]}")
    return record
