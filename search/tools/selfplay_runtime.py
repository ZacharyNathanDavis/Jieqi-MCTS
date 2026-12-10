"""Configure and verify the persistent inference backend used by self-play."""
import hashlib
import json
import ctypes
import ctypes.util
import os
from pathlib import Path
import shutil
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]


def verify_worker_count(workers, cloud_workers=False, *, root=None, platform=None):
    if workers < 1:
        raise ValueError("workers must be positive")
    if not cloud_workers:
        if workers > 4:
            raise ValueError("this workstation is limited to 4 self-play workers by user request")
        return
    root = Path(root) if root is not None else ROOT
    platform = sys.platform if platform is None else platform
    manifest = root / "manifest.json"
    if (not platform.startswith("linux") or not manifest.is_file()
            or json.loads(manifest.read_text(encoding="utf-8")).get("schema")
            != "jieqi_cloud_selfplay_package_v1"):
        raise ValueError("--cloud-workers is allowed only in a Linux cloud self-play package")
    if workers > 13:
        raise ValueError("cloud worker count must be in 1..13 for this instance")


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _shared_library_available(soname, directory=None):
    if directory is not None:
        directory = Path(directory)
        if not directory.is_dir():
            return False
        return (directory / soname).is_file()
    try:
        ctypes.CDLL(soname)
        return True
    except OSError:
        return ctypes.util.find_library(Path(soname).name.removeprefix("lib").split(".so")[0]) is not None


def writable_outside_baselines(path):
    path = Path(path).resolve()
    if path.is_relative_to((ROOT / "baselines").resolve()):
        raise ValueError(f"write location is inside a frozen baseline: {path}")
    return path


def inference_settings(args):
    backend = "cpu" if args.device == "cpu" else args.gpu_backend
    settings = {"backend": backend, "fixed_batch": 32 if backend == "tensorrt" else 0,
                "precision": "fp16" if backend == "tensorrt" else "fp32",
                "cuda_graph": backend == "tensorrt",
                "io_binding": backend in ("tensorrt", "cuda"),
                "warmup_batches": backend in ("tensorrt", "cuda"), "warmup_search": True,
                "cache_root": None, "cache_seed": None, "tensorrt_lib": None, "cuda_lib": None}
    if backend == "cpu":
        return settings
    if os.name == "nt":
        cuda = Path(os.environ.get("JIEQI_CUDA_LIB", r"D:\cuda_dll")).resolve()
        if not (cuda / "cudart64_12.dll").is_file():
            raise ValueError(f"CUDA 12 runtime is missing: {cuda}")
        settings["cuda_lib"] = str(cuda)
        if backend == "tensorrt":
            trt = Path(os.environ.get("JIEQI_TENSORRT_LIB", r"D:\JieqiTensorRT_ort1202\runtime\tensorrt_libs")).resolve()
            if not (trt / "nvinfer_10.dll").is_file():
                raise ValueError(f"TensorRT 10 runtime is missing: {trt}")
            settings["tensorrt_lib"] = str(trt)
    else:
        cuda_value = os.environ.get("JIEQI_CUDA_LIB")
        cuda = Path(cuda_value).resolve() if cuda_value else None
        if not _shared_library_available("libcudart.so.12", cuda):
            raise ValueError("CUDA 12 runtime libcudart.so.12 is not loadable; set JIEQI_CUDA_LIB or LD_LIBRARY_PATH")
        settings["cuda_lib"] = str(cuda) if cuda else None
        ort_value = os.environ.get("JIEQI_ORT_LIB")
        ort = Path(ort_value).resolve() if ort_value else Path(args.engine).resolve().parent
        cuda_provider = ort / "libonnxruntime_providers_cuda.so"
        if not cuda_provider.is_file():
            raise ValueError(f"ONNX Runtime CUDA provider is missing: {cuda_provider}")
        try:
            import onnxruntime
        except ImportError as exc:
            raise ValueError("the Python onnxruntime-gpu package is required to report runtime identity") from exc
        providers = onnxruntime.get_available_providers()
        if "CUDAExecutionProvider" not in providers:
            raise ValueError(f"ONNX Runtime CUDA provider is unavailable: {providers}")
        settings["ort_version"] = onnxruntime.__version__
        settings["ort_providers"] = providers
        settings["ort_core_sha256"] = file_hash(ort / "libonnxruntime.so")
        settings["ort_cuda_provider_sha256"] = file_hash(cuda_provider)
        settings["ort_lib"] = str(ort)
        if backend == "tensorrt":
            trt_value = os.environ.get("JIEQI_TENSORRT_LIB")
            trt = Path(trt_value).resolve() if trt_value else None
            if not _shared_library_available("libnvinfer.so.10", trt):
                raise ValueError("TensorRT 10 runtime libnvinfer.so.10 is not loadable; set JIEQI_TENSORRT_LIB or LD_LIBRARY_PATH")
            tensorrt_provider = ort / "libonnxruntime_providers_tensorrt.so"
            if not tensorrt_provider.is_file():
                raise ValueError(f"ONNX Runtime TensorRT provider is missing: {tensorrt_provider}")
            if "TensorrtExecutionProvider" not in providers:
                raise ValueError(f"ONNX Runtime TensorRT provider is unavailable: {providers}")
            settings["ort_tensorrt_provider_sha256"] = file_hash(tensorrt_provider)
            settings["tensorrt_lib"] = str(trt) if trt else None

    if backend == "tensorrt":
        model_hash = file_hash(args.model)
        run_key = hashlib.sha256(str(args.out.resolve()).encode("utf-8")).hexdigest()[:12]
        cache = (args.trt_cache_root or ROOT / "search/cache/selfplay" / model_hash[:16] / run_key)
        settings["cache_root"] = str(writable_outside_baselines(cache))
        linux_seed = os.environ.get("JIEQI_TRT_CACHE_SEED")
        registry=ROOT/'runtime/trt_seed_registry.json'
        if os.name!='nt' and registry.exists():
            known=json.loads(registry.read_text(encoding='utf-8'))
            linux_seed=known.get(model_hash,linux_seed)
        if os.name != "nt" and linux_seed:
            seed = Path(linux_seed).resolve()
            identity = json.loads((seed / "identity.json").read_text(encoding="utf-8"))
            # A promoted model must build its own engines, not reuse the old net.
            if identity.get("model_sha256") == model_hash:
                gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name,uuid,driver_version", "--format=csv,noheader"], text=True).strip()
                required = {"model_sha256": model_hash, "ort_core_sha256": settings["ort_core_sha256"],
                            "ort_tensorrt_provider_sha256": settings["ort_tensorrt_provider_sha256"],
                            "gpu": gpu, "fixed_batch": 32, "precision": "fp16", "changed_input_replay": "PASS"}
                if any(identity.get(k) != v for k, v in required.items()):
                    raise ValueError("TensorRT seed does not match this model/runtime/GPU")
                if not list((seed / "epoch03_b32").glob("*.engine")):
                    raise ValueError("TensorRT cache seed has no validated engine")
                settings["cache_seed"] = str(seed)
        pointer = ROOT / "BASELINE.json"
        if os.name == "nt" and pointer.is_file():
            baseline = json.loads(pointer.read_text(encoding="utf-8"))
            if model_hash == baseline["network_sha256"]:
                seed = ROOT / baseline["path"] / "runtime_cache_seed"
                if seed.is_dir():
                    settings["cache_seed"] = str(seed)
    return settings


def engine_runtime(args, index):
    settings = args.inference
    backend = settings["backend"]
    env = os.environ.copy()
    # Do not inherit unrelated profiling/provider overrides into a production run.
    env.pop("JIEQI_ORT_PROFILE_PREFIX", None)
    env.pop("JIEQI_ORT_EP", None)
    directories = [str(Path(args.engine).parent)]
    if os.name == "nt":
        if settings["tensorrt_lib"]:
            directories.append(settings["tensorrt_lib"])
        if settings["cuda_lib"]:
            directories.append(settings["cuda_lib"])
        env["PATH"] = os.pathsep.join([*directories, env.get("PATH", "")])
    else:
        for key in ("ort_lib", "tensorrt_lib", "cuda_lib"):
            if settings.get(key):
                directories.append(settings[key])
        existing = [item for item in env.get("LD_LIBRARY_PATH", "").split(os.pathsep) if item]
        env["LD_LIBRARY_PATH"] = os.pathsep.join(dict.fromkeys([*directories, *existing]))
    options, cache = [], None
    if backend == "cpu":
        options.append("--cpu")
    elif backend == "tensorrt":
        cache = writable_outside_baselines(Path(settings["cache_root"]) / f"worker_{index:02d}")
        if not cache.exists():
            if settings["cache_seed"]:
                shutil.copytree(settings["cache_seed"], cache)
                # copytree preserves the frozen seed's read-only attribute.
                for path in cache.rglob("*"):
                    if path.is_file():
                        path.chmod(0o666)
            else:
                cache.mkdir(parents=True)
        engine_cache = cache / "epoch03_b32"
        engine_cache.mkdir(exist_ok=True)
        env["JIEQI_TRT_ENGINE_CACHE_PATH"] = str(engine_cache)
        env["JIEQI_TRT_TIMING_CACHE_PATH"] = str(cache / "timing.cache")
        options += ["--tensorrt-fixed-batch", "32", "--ort-io-binding", "--warmup-joint-batches"]
    elif backend == "cuda":
        options += ["--joint-batch-buckets", "--ort-io-binding", "--warmup-joint-batches"]
    return options, env, str(cache) if cache else None


def verify_backend(lines, expected, *, require_trt_diagnostics=None,
                   require_io_binding=False, require_cuda_warmup=False):
    if require_trt_diagnostics is None:
        require_trt_diagnostics = os.name == "nt"
    def values(line):
        return dict(word.split("=", 1) for word in line.split() if "=" in word)
    line = next((line for line in lines if line.startswith("[jieqi_uci] cuda_ep=")), "")
    actual = values(line)
    required = {"cuda_ep": "0" if expected == "cpu" else "1",
                "tensorrt_ep": "1" if expected == "tensorrt" else "0",
                "trt_fixed_batch": "32" if expected == "tensorrt" else "0"}
    if expected == "tensorrt":
        required["io_binding"] = "1"
        trt = next((values(row) for row in lines if row.startswith("[onnx] tensorrt_ep=")), {})
        warm = next((values(row) for row in lines if row.startswith("[jieqi_uci] joint_batch_warmup=")), {})
        trt_options = {"fp16": "1", "cuda_graph": "1", "fixed_batch": "32"}
        if trt and any(trt.get(k) != v for k, v in trt_options.items()):
            raise RuntimeError(f"TensorRT FP16/CUDA Graph was not confirmed: {trt}")
        if require_trt_diagnostics and not trt:
            raise RuntimeError("TensorRT FP16/CUDA Graph diagnostics are missing")
        if warm.get("joint_batch_warmup") != "1" or warm.get("fixed_batch") != "32":
            raise RuntimeError(f"exact batch32 warmup was not confirmed: {warm}")
    elif expected == "cuda":
        warm = next((values(row) for row in lines if row.startswith("[jieqi_uci] joint_batch_warmup=")), {})
        if require_io_binding and actual.get("io_binding") != "1":
            raise RuntimeError(f"CUDA IO binding was not activated: {line}")
        if require_cuda_warmup and (warm.get("joint_batch_warmup") != "1"
                                    or warm.get("max_batch") != "32"):
            raise RuntimeError(f"CUDA batch warmup was not confirmed: {warm}")
    if any(actual.get(key) != value for key, value in required.items()):
        raise RuntimeError(f"requested {expected} backend was not activated: {line}")
    return actual


def simulations_for_ply(plan, ply):
    if int(plan.get("opening_budget_plies", 0)) > 0 and ply is not None and int(ply) < int(plan["opening_budget_plies"]):
        return int(plan["opening_simulations"])
    return int(plan["simulations"])


def verify_search_budget(plan, simulations, visit_total, ply=None):
    """Rows store actual work; the plan stores a fixed count or a timed ceiling."""
    ceiling = simulations_for_ply(plan, ply)
    if visit_total != simulations or simulations <= 0:
        raise ValueError(f"root visits {visit_total} do not match completed simulations {simulations}")
    if int(plan.get("movetime_ms", 0)) > 0:
        if plan.get("simulation_limit_mode", "safety") == "cap":
            if simulations > ceiling:
                raise ValueError(f"timed search exceeded its simulation cap: {simulations}/{ceiling}")
        elif simulations >= ceiling:
            raise ValueError(f"timed search hit its simulation ceiling: {simulations}/{ceiling}")
    elif simulations != ceiling:
        raise ValueError(f"fixed search budget changed: {simulations}/{ceiling}")
