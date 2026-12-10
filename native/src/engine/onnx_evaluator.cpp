// SPDX-License-Identifier: MIT
#include "onnx_evaluator.h"
#include "finite_values.h"
#include "gpu_policy_gather.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <iterator>
#include <stdexcept>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
// CUDA EP 工厂由 onnxruntime_c_api.h 声明、onnxruntime_cuda.lib 导出；
// DirectML 工厂改为运行时 GetProcAddress（仅当部署 DML 版 onnxruntime.dll 时可用）。
#endif
#if !defined(_WIN32)
#include <dlfcn.h>
#endif

namespace jieqi {

// A single explicit stream establishes H2D -> Run -> D2H ordering. Stable
// pinned staging is owned by this evaluator, while returned predictions own
// their copies. No next call can overwrite data held by search consumers.
struct OnnxEvaluator::CudaTransfer {
  using Create = int (*)(void**, unsigned);
  using Destroy = int (*)(void*);
  using Copy = int (*)(void*, const void*, size_t, int, void*);
  using Record = int (*)(void*, void*);
  using Elapsed = int (*)(float*, void*, void*);
  using HostAlloc = int (*)(void**, size_t, unsigned);
  using HostFree = int (*)(void*);
  using StreamSync = int (*)(void*);
  using SetDevice = int (*)(int);
  Create create_stream{}, create_event{};
  Destroy destroy_stream{}, destroy_event{}, wait_event{};
  Copy copy{};
  Record record{};
  Elapsed elapsed{};
  HostAlloc allocate{};
  HostFree free_host{};
  StreamSync sync_stream{};
  SetDevice set_device{};
  void* stream = nullptr;
  void* events[4]{};
  float *host_input = nullptr, *host_output = nullptr;
  bool profile;

  static void check(int status, const char* operation) {
    if (status) throw std::runtime_error(std::string("CUDA transfer ") + operation +
                                        " failed: " + std::to_string(status));
  }
  CudaTransfer(int batch, bool timings) : profile(timings) {
#if defined(_WIN32)
    auto library = LoadLibraryA("cudart64_12.dll");
    auto symbol = [&](const char* name) -> void* {
      return library ? reinterpret_cast<void*>(GetProcAddress(library, name)) : nullptr;
    };
#else
    auto library = dlopen("libcudart.so.12", RTLD_NOW | RTLD_LOCAL);
    auto symbol = [&](const char* name) -> void* { return library ? dlsym(library, name) : nullptr; };
#endif
    create_stream = reinterpret_cast<Create>(symbol("cudaStreamCreateWithFlags"));
    create_event = reinterpret_cast<Create>(symbol("cudaEventCreateWithFlags"));
    destroy_stream = reinterpret_cast<Destroy>(symbol("cudaStreamDestroy"));
    destroy_event = reinterpret_cast<Destroy>(symbol("cudaEventDestroy"));
    wait_event = reinterpret_cast<Destroy>(symbol("cudaEventSynchronize"));
    sync_stream = reinterpret_cast<StreamSync>(symbol("cudaStreamSynchronize"));
    set_device = reinterpret_cast<SetDevice>(symbol("cudaSetDevice"));
    copy = reinterpret_cast<Copy>(symbol("cudaMemcpyAsync"));
    record = reinterpret_cast<Record>(symbol("cudaEventRecord"));
    elapsed = reinterpret_cast<Elapsed>(symbol("cudaEventElapsedTime"));
    allocate = reinterpret_cast<HostAlloc>(symbol("cudaHostAlloc"));
    free_host = reinterpret_cast<HostFree>(symbol("cudaFreeHost"));
    if (!create_stream || !create_event || !destroy_stream || !destroy_event ||
        !wait_event || !sync_stream || !set_device || !copy || !record || !elapsed || !allocate || !free_host)
      throw std::runtime_error("asynchronous transfers require CUDA12 stream/event/pinned APIs");
    try {
      check(create_stream(&stream, 1), "create stream");
      for (auto& event : events) check(create_event(&event, profile ? 0 : 2), "create event");
      void* input = nullptr;
      check(allocate(&input, size_t(batch) * (NET2_BOARD_SIZE + NET2_GLOBAL_DIM) * sizeof(float), 0), "allocate pinned input");
      host_input = static_cast<float*>(input);
      void* output = nullptr;
      check(allocate(&output, size_t(batch) * (8100 + 1) * sizeof(float), 0), "allocate pinned output");
      host_output = static_cast<float*>(output);
    } catch (...) { release(); throw; }
  }
  void release() noexcept {
    if (stream && sync_stream) sync_stream(stream);
    if (host_input) free_host(host_input);
    if (host_output) free_host(host_output);
    host_input = host_output = nullptr;
    for (auto& event : events) { if (event) destroy_event(event); event = nullptr; }
    if (stream) destroy_stream(stream);
    stream = nullptr;
  }
  ~CudaTransfer() { release(); }
  void mark(int i) { if (profile || i == 3) check(record(events[i], stream), "record event"); }
  void wait() { check(wait_event(events[3]), "wait output"); }
  void upload(void* dst, const void* src, size_t bytes) { check(copy(dst, src, bytes, 1, stream), "H2D"); }
  void download(void* dst, const void* src, size_t bytes) { check(copy(dst, src, bytes, 2, stream), "D2H"); }
  double duration(int a, int b) {
    float ms = 0;
    check(elapsed(&ms, events[a], events[b]), "elapsed event");
    return 1000. * ms;
  }
};

struct OnnxEvaluator::TensorRTBuffers {
  using MemcpyFn = int (*)(void*, const void*, size_t, int);
  using SynchronizeFn = int (*)();
  MemcpyFn copy = nullptr;
  SynchronizeFn synchronize = nullptr;
  Ort::Allocator allocator{nullptr};
  Ort::Value board{nullptr}, global{nullptr}, value{nullptr}, policy{nullptr};

  TensorRTBuffers(Ort::Session& session, int batch) {
#if defined(_WIN32)
    HMODULE runtime = GetModuleHandleA("cudart64_12.dll");
    if (!runtime) runtime = LoadLibraryA("cudart64_12.dll");
    if (runtime) {
      copy = reinterpret_cast<MemcpyFn>(GetProcAddress(runtime, "cudaMemcpy"));
      synchronize = reinterpret_cast<SynchronizeFn>(
          GetProcAddress(runtime, "cudaDeviceSynchronize"));
    }
#else
    void* runtime = dlopen("libcudart.so.12", RTLD_NOW | RTLD_LOCAL);
    if (runtime) {
      copy = reinterpret_cast<MemcpyFn>(dlsym(runtime, "cudaMemcpy"));
      synchronize = reinterpret_cast<SynchronizeFn>(
          dlsym(runtime, "cudaDeviceSynchronize"));
    }
#endif
    if (!copy || !synchronize)
      throw std::runtime_error("TensorRT device buffers require CUDA runtime copy/sync APIs");
    Ort::MemoryInfo memory("Cuda", OrtDeviceAllocator, 0, OrtMemTypeDefault);
    allocator = Ort::Allocator(session, memory);
    const int64_t board_shape[] = {batch, 18, 10, 9};
    const int64_t global_shape[] = {batch, 20};
    const int64_t value_shape[] = {batch};
    const int64_t policy_shape[] = {batch, 8100};
    board = Ort::Value::CreateTensor<float>(allocator, board_shape, 4);
    global = Ort::Value::CreateTensor<float>(allocator, global_shape, 2);
    value = Ort::Value::CreateTensor<float>(allocator, value_shape, 1);
    policy = Ort::Value::CreateTensor<float>(allocator, policy_shape, 2);
  }

  void checked_copy(void* dst, const void* src, size_t bytes, int direction) {
    const int status = copy(dst, src, bytes, direction);
    if (status != 0)
      throw std::runtime_error("TensorRT cudaMemcpy failed: " + std::to_string(status));
  }
  void sync() {
    const int status = synchronize();
    if (status != 0)
      throw std::runtime_error("TensorRT CUDA synchronization failed: " + std::to_string(status));
  }
};

// Keep the legacy model's provider options unchanged; the v2 adapter uses the
// same strict FP32 CUDA contract as its PyTorch/ONNX parity audit.
static bool env_flag(const char* name) {
  const char* value = std::getenv(name);
  if (!value) return false;
  return std::strcmp(value, "1") == 0 || std::strcmp(value, "true") == 0 ||
         std::strcmp(value, "TRUE") == 0 || std::strcmp(value, "on") == 0 ||
         std::strcmp(value, "ON") == 0;
}

static OrtStatus* append_cuda_legacy(OrtSessionOptions* options, int device) {
  OrtCUDAProviderOptions config{};
  config.device_id = device;
  return Ort::GetApi().SessionOptionsAppendExecutionProvider_CUDA(options, &config);
}

static OrtStatus* append_value_cuda(Ort::SessionOptions& options, bool strict,
                                    void* user_stream = nullptr) {
  if (!strict)
    return append_cuda_legacy((OrtSessionOptions*)options, 0);
  const auto& api = Ort::GetApi();
  OrtCUDAProviderOptionsV2* cuda = nullptr;
  OrtStatus* status = api.CreateCUDAProviderOptions(&cuda);
  if (status) return status;
  // Keep the production default unchanged. A diagnostic override lets us
  // compare cuDNN's exhaustive shape tuning with its heuristic choice without
  // baking an unvalidated provider setting into the normal search profile.
  const char* algo = std::getenv("JIEQI_CUDNN_CONV_ALGO");
  std::vector<std::string> key_storage = {
      "device_id", "use_tf32", "cudnn_conv_algo_search"};
  std::vector<std::string> value_storage = {
      "0", "0", algo && *algo ? algo : "EXHAUSTIVE"};
  // TunableOp is deliberately opt-in. It performs provider-side kernel
  // selection and can change both startup cost and steady-state timing.
  if (env_flag("JIEQI_CUDA_TUNABLE_OP")) {
    key_storage.push_back("tunable_op_enable");
    value_storage.push_back("1");
    key_storage.push_back("tunable_op_tuning_enable");
    value_storage.push_back("1");
    key_storage.push_back("tunable_op_max_tuning_duration_ms");
    const char* limit = std::getenv("JIEQI_CUDA_TUNABLE_OP_MS");
    value_storage.push_back(limit && *limit ? limit : "0");
  }
  // Keep the provider defaults unless a benchmark explicitly requests a
  // different copy-stream or arena policy.
  const char* copy_stream = std::getenv("JIEQI_CUDA_COPY_DEFAULT_STREAM");
  if (copy_stream && *copy_stream) {
    key_storage.push_back("do_copy_in_default_stream");
    value_storage.push_back(copy_stream);
  }
  const char* arena = std::getenv("JIEQI_CUDA_ARENA_EXTEND_STRATEGY");
  if (arena && *arena) {
    key_storage.push_back("arena_extend_strategy");
    value_storage.push_back(arena);
  }
  std::vector<const char*> keys, values;
  keys.reserve(key_storage.size());
  values.reserve(value_storage.size());
  for (const auto& key : key_storage) keys.push_back(key.c_str());
  for (const auto& value : value_storage) values.push_back(value.c_str());
  status = api.UpdateCUDAProviderOptions(cuda, keys.data(), values.data(),
                                         keys.size());
  if (!status && user_stream)
    status = api.UpdateCUDAProviderOptionsWithValue(cuda, "user_compute_stream", user_stream);
  if (!status) {
    std::fprintf(stderr,
                 "[onnx] cuda_plan algo=%s tunable=%d copy_default_stream=%s arena=%s\n",
                 value_storage[2].c_str(),
                 env_flag("JIEQI_CUDA_TUNABLE_OP") ? 1 : 0,
                 copy_stream && *copy_stream ? copy_stream : "default",
                 arena && *arena ? arena : "default");
  }
  if (!status) status = api.SessionOptionsAppendExecutionProvider_CUDA_V2(
      (OrtSessionOptions*)options, cuda);
  api.ReleaseCUDAProviderOptions(cuda);
  return status;
}

static OrtStatus* append_value_tensorrt(Ort::SessionOptions& options,
                                        int fixed_batch, void* user_stream = nullptr) {
  const auto& api = Ort::GetApi();
  OrtTensorRTProviderOptionsV2* trt = nullptr;
  OrtStatus* status = api.CreateTensorRTProviderOptions(&trt);
  if (status) return status;

  const char* cache_env = std::getenv("JIEQI_TRT_ENGINE_CACHE_PATH");
  const std::string engine_cache =
      cache_env && *cache_env ? cache_env : "tensorrt_cache";
  const char* timing_env = std::getenv("JIEQI_TRT_TIMING_CACHE_PATH");
  const std::string timing_cache =
      timing_env && *timing_env ? timing_env : engine_cache + "/timing.cache";
  const std::string shape = "board:" + std::to_string(fixed_batch) +
      "x18x10x9,global_features:" + std::to_string(fixed_batch) + "x20";
  const std::vector<std::string> key_storage = {
      "device_id", "trt_fp16_enable", "trt_cuda_graph_enable",
      "trt_engine_cache_enable", "trt_engine_cache_path",
      "trt_timing_cache_enable", "trt_timing_cache_path",
      "trt_max_workspace_size", "trt_builder_optimization_level",
      "trt_profile_min_shapes", "trt_profile_opt_shapes",
      "trt_profile_max_shapes"};
  const std::vector<std::string> value_storage = {
      "0", "1", "1", "1", engine_cache, "1", timing_cache,
      "2147483648", "5", shape, shape, shape};
  std::vector<const char*> keys, values;
  keys.reserve(key_storage.size());
  values.reserve(value_storage.size());
  for (const auto& key : key_storage) keys.push_back(key.c_str());
  for (const auto& value : value_storage) values.push_back(value.c_str());
  status = api.UpdateTensorRTProviderOptions(trt, keys.data(), values.data(),
                                             keys.size());
  if (!status && user_stream)
    status = api.UpdateTensorRTProviderOptionsWithValue(trt, "user_compute_stream", user_stream);
  if (!status)
    status = api.SessionOptionsAppendExecutionProvider_TensorRT_V2(
        static_cast<OrtSessionOptions*>(options), trt);
  api.ReleaseTensorRTProviderOptions(trt);
  return status;
}

static std::wstring to_wpath(const std::string& s) {
#if defined(_WIN32)
  // argv 编码随启动方式不同：Python subprocess 传 Unicode（/utf-8 下为 UTF-8
  // 字节），cmd/资源管理器走 ANSI(GBK)。逐字节 widen 会让中文路径（如
  // 含空格的目录）变成非法路径，模型加载抛 Ort::Exception 后 fastfail。
  // 先严格按 UTF-8 解码，失败再按系统 ANSI 解码，最后退回逐字节。
  if (!s.empty()) {
    int n = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s.c_str(),
                                static_cast<int>(s.size()), nullptr, 0);
    if (n > 0) {
      std::wstring w(n, L'\0');
      MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s.c_str(),
                          static_cast<int>(s.size()), w.data(), n);
      return w;
    }
    n = MultiByteToWideChar(CP_ACP, 0, s.c_str(), static_cast<int>(s.size()),
                            nullptr, 0);
    if (n > 0) {
      std::wstring w(n, L'\0');
      MultiByteToWideChar(CP_ACP, 0, s.c_str(), static_cast<int>(s.size()),
                          w.data(), n);
      return w;
    }
  }
  return std::wstring(s.begin(), s.end());
#else
  // Linux：路径以 UTF-8 const char* 直接传给 ORT，无需 widen。
  return std::wstring();
#endif
}

#if defined(_WIN32)
static void add_dll_search_dir(const wchar_t* dir) {
  if (!dir || !*dir) return;
  AddDllDirectory(dir);  // 失败忽略（PATH 中也可能已存在）
}
#endif

OnnxEvaluator::OnnxEvaluator(const std::string& model_path, int intra_threads,
                             bool use_cuda, bool network_v2,
                             int tensorrt_fixed_batch)
    : env_(ORT_LOGGING_LEVEL_WARNING, "jieqi_value"),
      session_(nullptr),
      mem_(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)),
      network_v2_(network_v2), tensorrt_fixed_batch_(tensorrt_fixed_batch) {
  pipeline_profile_ = env_flag("JIEQI_PIPELINE_PROFILE");
  if (tensorrt_fixed_batch_ < 0 || tensorrt_fixed_batch_ > 128)
    throw std::invalid_argument("TensorRT fixed batch must be in 1..128");
  if (tensorrt_fixed_batch_ > 0 && (!use_cuda || !network_v2_))
    throw std::invalid_argument(
        "TensorRT fixed-batch mode requires GPU network-v2");
  if (tensorrt_fixed_batch_ > 0 && env_flag("JIEQI_TRT_ASYNC"))
    cuda_transfer_ = std::make_unique<CudaTransfer>(tensorrt_fixed_batch_, pipeline_profile_);
  void* user_stream = cuda_transfer_ ? cuda_transfer_->stream : nullptr;
  auto base_options = [&]() {
    Ort::SessionOptions o;
    o.SetIntraOpNumThreads(intra_threads);
    o.SetInterOpNumThreads(1);
    o.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    const char* profile = std::getenv("JIEQI_ORT_PROFILE_PREFIX");
    if (profile && *profile) {
#if defined(_WIN32)
      const std::wstring profile_path = to_wpath(profile);
      o.EnableProfiling(profile_path.c_str());
#else
      o.EnableProfiling(profile);
#endif
      profiling_enabled_ = true;
    }
    return o;
  };

#if defined(_WIN32)
  // 模型路径：Windows 用 wchar_t（中文/空格路径安全），Linux 用 const char*。
  std::wstring model_wpath = to_wpath(model_path);
  const auto* model_cstr = model_wpath.c_str();
#else
  const char* model_cstr = model_path.c_str();
#endif
#if defined(_WIN32)
  // GPU 优先 CUDA EP（pip onnxruntime-gpu，torch/lib 提供 CUDA12/cuDNN9）；
  // 不可用时运行时尝试 DirectML EP；Session 创建失败（设备消失/驱动异常/
  // providers_cuda 依赖缺失）必须捕获 Ort::Exception 回退 CPU，否则未捕获
  // 异常会直接 fastfail(0xC0000409) 终止整个对局进程。
  if (tensorrt_fixed_batch_ > 0) {
    bool cuda_device_present = false;
    HMODULE hcudart = LoadLibraryA("cudart64_12.dll");
    if (hcudart) {
      using CudaGetDeviceCount = int (*)(int*);
      auto get_count = reinterpret_cast<CudaGetDeviceCount>(
          GetProcAddress(hcudart, "cudaGetDeviceCount"));
      int ndev = 0;
      if (get_count && get_count(&ndev) == 0 && ndev > 0)
        cuda_device_present = true;
    }
    if (!cuda_device_present)
      throw std::runtime_error(
          "TensorRT was requested, but no CUDA 12 device is available");

    Ort::SessionOptions so = base_options();
    OrtStatus* trt_status = append_value_tensorrt(so, tensorrt_fixed_batch_, user_stream);
    if (trt_status) {
      const char* message = Ort::GetApi().GetErrorMessage(trt_status);
      const std::string error = message ? message : "unknown provider error";
      Ort::GetApi().ReleaseStatus(trt_status);
      throw std::runtime_error("TensorRT EP configuration failed: " + error);
    }
    OrtStatus* cuda_status = append_value_cuda(so, true, user_stream);
    if (cuda_status) {
      const char* message = Ort::GetApi().GetErrorMessage(cuda_status);
      const std::string error = message ? message : "unknown provider error";
      Ort::GetApi().ReleaseStatus(cuda_status);
      throw std::runtime_error("CUDA fallback EP configuration failed: " +
                               error);
    }
    try {
      session_ = Ort::Session(env_, model_cstr, so);
    } catch (const Ort::Exception& e) {
      throw std::runtime_error(std::string("TensorRT session creation failed: ") +
                               e.what());
    }
    cuda_active_ = true;
    tensorrt_active_ = true;
    std::fprintf(stderr,
                 "[onnx] tensorrt_ep=1 fp16=1 cuda_graph=1 fixed_batch=%d profile=min=opt=max cache=%s\n",
                 tensorrt_fixed_batch_,
                 std::getenv("JIEQI_TRT_ENGINE_CACHE_PATH")
                     ? std::getenv("JIEQI_TRT_ENGINE_CACHE_PATH")
                     : "tensorrt_cache");
  } else if (use_cuda) {
    bool gpu_configured = false;
    {
      Ort::SessionOptions so = base_options();
      // 预检 CUDA：只探测 cudart64_12.dll 与设备数。
      // 绝不手动 LoadLibrary(onnxruntime_providers_cuda.dll)——其 DllMain 在
      // ORT 工厂之外加载会报 1114；provider 由工厂注册后 Session 内部加载。
      // 无设备时提前加载 provider 会在后台线程 AV(0xC0000005)→fastfail。
      bool cuda_device_present = false;
      {
        HMODULE hcudart = LoadLibraryA("cudart64_12.dll");
        if (hcudart) {
          using CudaGetDeviceCount = int (*)(int*);
          auto get_count = reinterpret_cast<CudaGetDeviceCount>(
              GetProcAddress(hcudart, "cudaGetDeviceCount"));
          int ndev = 0;
          if (get_count && get_count(&ndev) == 0 && ndev > 0)
            cuda_device_present = true;
        }
      }
      bool cuda_dlls_ok = cuda_device_present;
      OrtStatus* st = nullptr;
      if (cuda_dlls_ok)
        st = append_value_cuda(so, network_v2_);
      if (cuda_dlls_ok && st == nullptr) {
        gpu_configured = true;
      } else {
        if (st) Ort::GetApi().ReleaseStatus(st);
        HMODULE h = GetModuleHandleA("onnxruntime.dll");
        if (!h) h = LoadLibraryA("onnxruntime.dll");
        using DmlFn = OrtStatus* (*)(OrtSessionOptions*, int);
        auto dml = h ? reinterpret_cast<DmlFn>(GetProcAddress(
                           h, "OrtSessionOptionsAppendExecutionProvider_DML"))
                     : nullptr;
        if (dml && dml((OrtSessionOptions*)so, 0) == nullptr) {
          gpu_configured = true;
        }
      }
      if (gpu_configured) {
        try {
          session_ = Ort::Session(env_, model_cstr, so);
          cuda_active_ = true;
        } catch (const Ort::Exception& e) {
          fprintf(stderr, "[onnx] GPU EP session failed (%s); fallback CPU\n",
                  e.what());
          // 构造抛异常时 session_ 保持初始化的 nullptr 状态
        }
      } else {
        fprintf(stderr, "[onnx] CUDA/DirectML EP unavailable, using CPU EP\n");
      }
    }
    if (!cuda_active_) {
      Ort::SessionOptions so = base_options();
      try {
        session_ = Ort::Session(env_, model_cstr, so);
      } catch (const Ort::Exception& e) {
        fprintf(stderr, "[onnx] CPU fallback session failed: %s\n", e.what());
        throw;
      }
    }
  } else {
    // 显式 --cpu：只用 CPU EP。
    Ort::SessionOptions so = base_options();
    try {
      session_ = Ort::Session(env_, model_cstr, so);
    } catch (const Ort::Exception& e) {
      fprintf(stderr, "[onnx] CPU session failed: %s\n", e.what());
      throw;
    }
  }
#else
  // Linux：EP 选择顺序
  //   ① JIEQI_ORT_EP=rocm → ROCm EP（海光 DCU / AMD；需 onnxruntime-rocm 构建）
  //   ② use_cuda          → CUDA EP（ORT GPU tgz，CUDA12/cuDNN9 由 torch/lib 与
  //                          site-packages/nvidia/*/lib 经 LD_LIBRARY_PATH 提供）
  //   ③ 都不可用           → CPU EP
  // ROCm 用 OrtApi 的成员函数指针调用：不产生链接期依赖，缺 ROCm 时返回状态码即可
  // 优雅回退（若直接引用 OrtSessionOptionsAppendExecutionProvider_ROCM 符号，
  // 非 ROCm 构建的 libonnxruntime.so 会在链接期直接失败 ✗）。
  {
    const char* ep_env = std::getenv("JIEQI_ORT_EP");
    if (ep_env && std::string(ep_env) == "rocm") {
      try {
        Ort::SessionOptions so = base_options();
        OrtROCMProviderOptions ropts{};
        ropts.device_id = 0;
        const OrtApi& api = Ort::GetApi();
        OrtStatus* st = api.SessionOptionsAppendExecutionProvider_ROCM(
            static_cast<OrtSessionOptions*>(so), &ropts);
        if (st != nullptr) {
          std::string msg = api.GetErrorMessage(st);
          api.ReleaseStatus(st);
          fprintf(stderr, "[onnx] ROCm EP unavailable (%s); next EP\n",
                  msg.c_str());
        } else {
          session_ = Ort::Session(env_, model_cstr, so);
          cuda_active_ = true;  // 复用该标志：表示"已用加速器"
          fprintf(stderr, "[onnx] ROCm EP active (DCU)\n");
        }
      } catch (const Ort::Exception& e) {
        fprintf(stderr, "[onnx] ROCm EP session failed (%s); fallback\n",
                e.what());
      }
    }
  }
  if (tensorrt_fixed_batch_ > 0) {
    Ort::SessionOptions so = base_options();
    Ort::ThrowOnError(append_value_tensorrt(so, tensorrt_fixed_batch_, user_stream));
    Ort::ThrowOnError(append_value_cuda(so, true, user_stream));
    session_ = Ort::Session(env_, model_cstr, so);
    cuda_active_ = true;
    tensorrt_active_ = true;
  } else if (use_cuda && !cuda_active_) {
    try {
      Ort::SessionOptions so = base_options();
      Ort::ThrowOnError(append_value_cuda(so, network_v2_));
      session_ = Ort::Session(env_, model_cstr, so);
      cuda_active_ = true;
    } catch (const Ort::Exception& e) {
      fprintf(stderr, "[onnx] CUDA EP session failed (%s); fallback CPU\n",
              e.what());
    }
  }
  if (!cuda_active_) {
    Ort::SessionOptions so = base_options();
    session_ = Ort::Session(env_, model_cstr, so);
  }
#endif

  const char* required_ep = std::getenv("JIEQI_REQUIRED_EP");
  if (required_ep && std::string(required_ep) == "cuda" && !cuda_active_)
    throw std::runtime_error("CUDA was explicitly requested but is not active; CPU fallback refused");
  if (required_ep && std::string(required_ep) == "tensorrt" && !tensorrt_active_)
    throw std::runtime_error("TensorRT was explicitly requested but is not active; fallback refused");
  size_t ni = session_.GetInputCount();
  size_t no = session_.GetOutputCount();
  for (size_t i = 0; i < ni; ++i) {
    auto n = session_.GetInputNameAllocated(i, alloc_);
    in_names_.emplace_back(n.get());
  }
  for (size_t i = 0; i < no; ++i) {
    auto n = session_.GetOutputNameAllocated(i, alloc_);
    out_names_.emplace_back(n.get());
  }
  if (network_v2_) {
    auto shape_is = [&](bool input, size_t i, std::vector<int64_t> expected) {
      auto type = input ? session_.GetInputTypeInfo(i) : session_.GetOutputTypeInfo(i);
      auto info = type.GetTensorTypeAndShapeInfo();
      auto shape = info.GetShape();
      if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
          shape.size() != expected.size()) return false;
      // Exact-batch models are safe only on the adapter that always pads
      // logical requests to that same physical TensorRT batch. Dynamic CUDA
      // and CPU keep requiring dynamic batch, as before.
      if (shape[0] != -1 &&
          !(tensorrt_fixed_batch_ > 0 && shape[0] == tensorrt_fixed_batch_)) return false;
      return std::equal(shape.begin() + 1, shape.end(), expected.begin() + 1);
    };
    if (ni != 2 || no != 2 ||
        in_names_ != std::vector<std::string>{"board", "global_features"} ||
        out_names_ != std::vector<std::string>{"value_probability", "policy_logits"} ||
        !shape_is(true, 0, {-1,18,10,9}) || !shape_is(true, 1, {-1,20}) ||
        !shape_is(false, 0, {-1}) || !shape_is(false, 1, {-1,8100}))
      throw std::invalid_argument("network v2: incompatible ONNX signature");
  } else if (ni != 1) {
    throw std::invalid_argument("legacy evaluator requires one input; use --network-v2 with graph-chance");
  }

  if (network_v2_) {
    // Keep the normal graph-search batch buckets resident between calls.
    joint_boards_.reserve(static_cast<size_t>(128) * NET2_BOARD_SIZE);
    joint_globals_.reserve(static_cast<size_t>(128) * NET2_GLOBAL_DIM);
    joint_value_outputs_.reserve(128);
    joint_policy_outputs_.reserve(static_cast<size_t>(128) * 8100);
  }
  if (tensorrt_fixed_batch_ > 0) {
    set_io_binding(true);
    tensorrt_buffers_ = std::make_unique<TensorRTBuffers>(
        session_, tensorrt_fixed_batch_);
    joint_io_binding_->BindInput("board", tensorrt_buffers_->board);
    joint_io_binding_->BindInput("global_features", tensorrt_buffers_->global);
    joint_io_binding_->BindOutput("value_probability", tensorrt_buffers_->value);
    joint_io_binding_->BindOutput("policy_logits", tensorrt_buffers_->policy);
  }
  if (env_flag("JIEQI_TRT_POLICY_GATHER")) {
    if (!tensorrt_active_ || !cuda_transfer_ || !tensorrt_buffers_)
      throw std::invalid_argument("GPU policy gather requires asynchronous fixed-batch TensorRT");
    gpu_policy_gather_ = std::make_unique<GpuPolicyGather>(tensorrt_fixed_batch_);
    std::fprintf(stderr, "[onnx] gpu_policy_gather=2550 full8100_finite_guard=1\n");
  }
}

OnnxEvaluator::~OnnxEvaluator() {
  if (cross_request_thread_.joinable()) {
    {
      std::lock_guard<std::mutex> lock(cross_request_mutex_);
      cross_request_stop_ = true;
    }
    cross_request_cv_.notify_all();
    cross_request_thread_.join();
  }
  cross_request_batching_active_.store(false, std::memory_order_release);
  if (cuda_transfer_ && cuda_transfer_->stream)
    cuda_transfer_->sync_stream(cuda_transfer_->stream);
  try {
    // Release IoBinding's tensor references while their device allocator is
    // still alive; members are destroyed after this destructor body.
    if (tensorrt_active_ && joint_io_binding_) {
      joint_io_binding_->ClearBoundInputs();
      joint_io_binding_->ClearBoundOutputs();
    }
    if (!profiling_enabled_) return;
    auto path = session_.EndProfilingAllocated(alloc_);
    if (path && path.get())
      std::fprintf(stderr, "[onnx] profiling_file=%s\n", path.get());
  } catch (const Ort::Exception& e) {
    std::fprintf(stderr, "[onnx] profiling finalization failed: %s\n",
                 e.what());
  }
}

void OnnxEvaluator::enable_cross_request_batching(int max_rows,
                                                   int max_wait_us) {
  if (!network_v2_)
    throw std::invalid_argument("cross-request batching needs --network-v2");
  const int limit = tensorrt_fixed_batch_ > 0 ? tensorrt_fixed_batch_ : 128;
  if (max_rows < 1 || max_rows > limit || max_wait_us < 0)
    throw std::invalid_argument("invalid cross-request batching limits");
  if (cross_request_thread_.joinable() ||
      cross_request_batching_active_.load(std::memory_order_acquire))
    throw std::logic_error("cross-request batching is already enabled");
  cross_request_max_rows_ = max_rows;
  cross_request_wait_us_ = max_wait_us;
  cross_request_split_rows_ = env_flag("JIEQI_SHARED_SPLIT_ROWS");
  cross_request_stop_ = false;
  cross_request_thread_ = std::thread(&OnnxEvaluator::serve_cross_requests, this);
  cross_request_batching_active_.store(true, std::memory_order_release);
}

OnnxEvaluator::CrossRequestBatchStats
OnnxEvaluator::cross_request_batch_stats() const {
  std::lock_guard<std::mutex> lock(cross_request_mutex_);
  return cross_request_stats_;
}

void OnnxEvaluator::serve_cross_requests() {
  std::exception_ptr thread_setup_failure;
  try {
    // All device tensors and the EP stream belong to device0. Bind this
    // service thread before submitting work with the CUDA runtime/driver.
    if (cuda_transfer_) CudaTransfer::check(cuda_transfer_->set_device(0), "bind inference service device");
  } catch (...) { thread_setup_failure = std::current_exception(); }
  while (true) {
    std::vector<std::shared_ptr<JointRequest>> requests;
    std::vector<std::pair<size_t,size_t>> ranges;
    int logical_rows = 0;
    {
      std::unique_lock<std::mutex> lock(cross_request_mutex_);
      cross_request_cv_.wait(lock, [&] {
        return cross_request_stop_ || !cross_request_queue_.empty();
      });
      if (cross_request_queue_.empty() && cross_request_stop_) return;

      auto queued_rows = [&] {
        int rows = 0;
        const bool compact = cross_request_queue_.front()->compact_output;
        for (const auto& request : cross_request_queue_) {
          // A layout boundary should dispatch the front group now, rather
          // than wait for rows that cannot be served in the same batch.
          if (request->compact_output != compact) return cross_request_max_rows_;
          rows += static_cast<int>(request->inputs->size()-request->submitted_rows);
          if (rows >= cross_request_max_rows_) return rows;
        }
        return rows;
      };
      if (!cross_request_stop_ && cross_request_wait_us_ > 0 &&
          cross_request_queue_.front()->inputs->size()-cross_request_queue_.front()->submitted_rows <
              static_cast<size_t>(cross_request_max_rows_)) {
        // Waiting is bounded by the oldest request's enqueue time, so an
        // already-aged request never pays another full coalescing interval.
        cross_request_cv_.wait_until(
            lock, cross_request_queue_.front()->queued_at + std::chrono::microseconds(cross_request_wait_us_), [&] {
              return cross_request_stop_ ||
                     queued_rows() >= cross_request_max_rows_;
            });
      }

      while (!cross_request_queue_.empty()) {
        const auto next = cross_request_queue_.front();
        const int next_rows = static_cast<int>(next->inputs->size()-next->submitted_rows);
        if (!requests.empty() && next->compact_output != requests.front()->compact_output) break;
        if (!cross_request_split_rows_ && !requests.empty() && logical_rows + next_rows > cross_request_max_rows_)
          break;
        const size_t count=static_cast<size_t>((std::min)(next_rows,cross_request_max_rows_-logical_rows));
        requests.push_back(next);
        ranges.emplace_back(next->submitted_rows,count);
        next->submitted_rows += count;
        logical_rows += static_cast<int>(count);
        if(next->submitted_rows==next->inputs->size()) cross_request_queue_.pop_front();
        if (logical_rows >= cross_request_max_rows_) break;
      }
    }

    int64_t total_queue_wait_us = 0;
    for (const auto& request : requests) {
      total_queue_wait_us += std::chrono::duration_cast<std::chrono::microseconds>(
          std::chrono::steady_clock::now() - request->queued_at).count();
    }

    const auto service_started = std::chrono::steady_clock::now();
    std::vector<JointPrediction> predictions;
    std::exception_ptr failure;
    try {
      if (thread_setup_failure) std::rethrow_exception(thread_setup_failure);
      const bool compact = requests.front()->compact_output;
      if (requests.size() == 1 && ranges.front().first==0 && ranges.front().second==requests.front()->inputs->size()) {
        // Full32 and any unmerged request use the original input directly.
        // Only the service thread ever touches the session and staging.
        predictions = predict_joint_batch_direct(*requests.front()->inputs, compact);
      } else {
        std::vector<NetworkInputV2> combined;
        combined.reserve(static_cast<size_t>(logical_rows));
        for (size_t i=0;i<requests.size();++i) {
          const auto& input=*requests[i]->inputs;
          combined.insert(combined.end(),input.begin()+ranges[i].first,input.begin()+ranges[i].first+ranges[i].second);
        }
        predictions = predict_joint_batch_direct(combined, compact);
      }
      if (predictions.size() != static_cast<size_t>(logical_rows))
        throw std::runtime_error("cross-request batch returned the wrong row count");
      size_t output_offset = 0;
      for (size_t index=0;index<requests.size();++index) {
        const auto& request=requests[index];
        const auto [offset,count]=ranges[index];
        if (requests.size()==1 && offset==0 && count==request->inputs->size()) request->outputs=std::move(predictions);
        else {
          if(request->outputs.empty())request->outputs.resize(request->inputs->size());
          for (size_t i = 0; i < count; ++i)
            request->outputs[offset+i]=std::move(predictions[output_offset++]);
        }
        request->completed_rows += count;
      }
    } catch (...) {
      failure = std::current_exception();
    }
    const int64_t service_us = std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now() - service_started).count();

    {
      std::lock_guard<std::mutex> lock(cross_request_mutex_);
      if(failure) {
        // A failed batch may contain the first fragment of a queued request.
        // Remove its unserved tail before waking the caller, which owns inputs.
        std::erase_if(cross_request_queue_,[&](const auto& pending){
          return std::find(requests.begin(),requests.end(),pending)!=requests.end();
        });
      }
      ++cross_request_stats_.batches;
      cross_request_stats_.fragments += requests.size();
      cross_request_stats_.rows += static_cast<uint64_t>(logical_rows);
      for (size_t i=0;i<requests.size();++i) {
        const auto& request=requests[i];
        if(ranges[i].first>0 || ranges[i].second<request->inputs->size())++cross_request_stats_.split_fragments;
        if(failure || request->completed_rows==request->inputs->size()) {
          ++cross_request_stats_.requests;
          if (request->compact_output) ++cross_request_stats_.compact_requests;
          else ++cross_request_stats_.full_requests;
        }
      }
      if (failure) cross_request_stats_.failed_requests += requests.size();
      if (logical_rows==cross_request_max_rows_) ++cross_request_stats_.full_batches;
      cross_request_stats_.merged_requests += requests.size() > 1
          ? static_cast<uint64_t>(requests.size() - 1) : 0;
      cross_request_stats_.queue_wait_us += total_queue_wait_us;
      cross_request_stats_.service_us += service_us;
      if (logical_rows < static_cast<int>(cross_request_stats_.rows_by_batch.size())) {
        ++cross_request_stats_.rows_by_batch[logical_rows];
        cross_request_stats_.requests_by_batch[logical_rows] += requests.size();
      }
    }

    for (const auto& request : requests) {
      if(!failure && request->completed_rows!=request->inputs->size())continue;
      {
        std::lock_guard<std::mutex> lock(request->mutex);
        request->error = failure;
        request->done = true;
      }
      request->done_cv.notify_one();
    }
  }
}

int64_t OnnxEvaluator::warmup_joint_batch_shapes(int max_batch) {
  if (!network_v2_)
    throw std::invalid_argument("exact joint batch warmup needs --network-v2");
  if (tensorrt_fixed_batch_ == 0 && (max_batch < 1 || max_batch > 128))
    throw std::invalid_argument("exact joint batch warmup max_batch must be in 1..128");

  const bool saved_buckets = joint_batch_buckets_;
  const auto started = std::chrono::steady_clock::now();
  try {
    // Force exact shapes during warmup even when the caller also selected the
    // independent bucket candidate. Zero observer inputs are sufficient: the
    // purpose is CUDA/cuDNN shape/allocator setup, not model calibration.
    joint_batch_buckets_ = false;
    if (tensorrt_fixed_batch_ > 0) {
      std::vector<NetworkInputV2> inputs(
          static_cast<size_t>(tensorrt_fixed_batch_));
      PredictJointBatch(inputs);
      PredictJointBatch(inputs);
    } else {
      for (int batch = 1; batch <= max_batch; ++batch) {
        std::vector<NetworkInputV2> inputs(static_cast<size_t>(batch));
        PredictJointBatch(inputs);
      }
    }
  } catch (...) {
    joint_batch_buckets_ = saved_buckets;
    throw;
  }
  joint_batch_buckets_ = saved_buckets;
  // Warmup must be invisible to search diagnostics and throughput accounting.
  network_rows_ = 0;
  network_calls_ = 0;
  last_us_ = 0;
  return std::chrono::duration_cast<std::chrono::microseconds>(
             std::chrono::steady_clock::now() - started)
      .count();
}

void OnnxEvaluator::set_io_binding(bool enabled) {
  if (!enabled) {
    if (tensorrt_active_)
      throw std::invalid_argument("TensorRT CUDA Graph requires persistent GPU IO binding");
    io_binding_enabled_ = false;
    return;
  }
  if (!network_v2_ || !cuda_active_)
    throw std::invalid_argument("IO binding requires the CUDA network-v2 path");
  if (!joint_io_binding_)
    joint_io_binding_ = std::make_unique<Ort::IoBinding>(session_);
  io_binding_enabled_ = true;
}

std::vector<OnnxEvaluator::JointPrediction> OnnxEvaluator::PredictJointBatch(
    const std::vector<NetworkInputV2>& inputs) {
  return predict_joint_cached(inputs, false);
}

std::vector<OnnxEvaluator::JointPrediction> OnnxEvaluator::predict_joint_cached(
    const std::vector<NetworkInputV2>& inputs, bool compact_output) {
  if (!joint_cache_.enabled()) return predict_joint_request(inputs, compact_output);
  if (cross_request_batching_active())
    throw std::logic_error("joint cache does not support the shared service");
  last_us_ = 0;
  return joint_cache_.predict(inputs, compact_output, [&](const auto& missing) {
    return predict_joint_request(missing, compact_output);
  });
}

std::vector<OnnxEvaluator::JointPrediction> OnnxEvaluator::predict_joint_request(
    const std::vector<NetworkInputV2>& inputs, bool compact_output) {
  if (!cross_request_batching_active_.load(std::memory_order_acquire))
    return predict_joint_batch_direct(inputs, compact_output);
  if (inputs.empty()) return {};
  if (inputs.size() > static_cast<size_t>(cross_request_max_rows_))
    throw std::invalid_argument("request exceeds the cross-request batch limit");

  auto request = std::make_shared<JointRequest>();
  request->inputs = &inputs;
  request->compact_output = compact_output;
  request->queued_at = std::chrono::steady_clock::now();
  {
    std::lock_guard<std::mutex> lock(cross_request_mutex_);
    if (cross_request_stop_)
      throw std::runtime_error("cross-request inference service is stopping");
    cross_request_queue_.push_back(request);
  }
  cross_request_cv_.notify_one();
  {
    std::unique_lock<std::mutex> lock(request->mutex);
    request->done_cv.wait(lock, [&] { return request->done; });
  }
  if (request->error) std::rethrow_exception(request->error);
  return std::move(request->outputs);
}

std::vector<OnnxEvaluator::JointPrediction>
OnnxEvaluator::PredictJointCompactBatch(
    const std::vector<NetworkInputV2>& inputs) {
  if (!gpu_policy_gather_)
    throw std::logic_error("compact inference requires GPU policy gather");
  return predict_joint_cached(inputs, true);
}

std::vector<OnnxEvaluator::JointPrediction>
OnnxEvaluator::predict_joint_batch_direct(
    const std::vector<NetworkInputV2>& inputs, bool compact_output) {
  const auto pipeline_begin = std::chrono::steady_clock::now();
  PipelineStats stage;
  auto part_begin = pipeline_begin;
  const auto part_us = [](std::chrono::steady_clock::time_point begin) {
    return std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now() - begin).count();
  };
  if (!network_v2_) throw std::invalid_argument("joint inference needs --network-v2");
  if (compact_output && !gpu_policy_gather_)
    throw std::logic_error("compact output requires GPU policy gather");
  if (inputs.empty()) return {};
  const int64_t logical_batch = static_cast<int64_t>(inputs.size());
  int64_t batch = logical_batch;
  if (tensorrt_fixed_batch_ > 0) {
    if (logical_batch > tensorrt_fixed_batch_)
      throw std::invalid_argument(
          "network batch exceeds the active TensorRT fixed profile");
    batch = tensorrt_fixed_batch_;
  } else if (joint_batch_buckets_) {
    static constexpr int kBuckets[] = {1, 8, 16, 24, 32, 48, 64, 96, 128};
    static constexpr int kBucketsWith12[] = {
        1, 8, 12, 16, 24, 32, 48, 64, 96, 128};
    const int* buckets = joint_batch_include_12_ ? kBucketsWith12 : kBuckets;
    const size_t bucket_count = joint_batch_include_12_
                                    ? std::size(kBucketsWith12)
                                    : std::size(kBuckets);
    for (size_t i = 0; i < bucket_count; ++i) {
      if (logical_batch <= buckets[i]) {
        batch = buckets[i];
        break;
      }
    }
  }
  if (io_binding_enabled_ && !tensorrt_active_) {
    // IoBinding retains Ort::Value references to caller-owned buffers. Drop
    // those references before a resize can move or release the previous
    // vectors, then recreate the wrappers for this batch below.
    joint_io_binding_->ClearBoundInputs();
    joint_io_binding_->ClearBoundOutputs();
    joint_value_output_ = Ort::Value{nullptr};
    joint_policy_output_ = Ort::Value{nullptr};
  }
  joint_boards_.resize(static_cast<size_t>(batch) * NET2_BOARD_SIZE);
  joint_globals_.resize(static_cast<size_t>(batch) * NET2_GLOBAL_DIM);
  float* board_data = cuda_transfer_ ? cuda_transfer_->host_input : joint_boards_.data();
  float* global_data = cuda_transfer_ ? board_data + batch * NET2_BOARD_SIZE : joint_globals_.data();
  // Every logical row is overwritten below. Only padded rows need clearing;
  // this avoids touching the full tensor on every exact-size batch.
  if (batch > logical_batch) {
    std::fill(board_data + logical_batch * NET2_BOARD_SIZE,
              board_data + batch * NET2_BOARD_SIZE, 0.0f);
    std::fill(global_data + logical_batch * NET2_GLOBAL_DIM,
              global_data + batch * NET2_GLOBAL_DIM, 0.0f);
  }
  for (size_t i = 0; i < inputs.size(); ++i) {
    std::memcpy(board_data + i * NET2_BOARD_SIZE,
                inputs[i].board.data(),
                sizeof(float) * NET2_BOARD_SIZE);
    std::memcpy(global_data + i * NET2_GLOBAL_DIM,
                inputs[i].global.data(),
                sizeof(float) * NET2_GLOBAL_DIM);
  }
  std::array<int64_t,4> board_shape{batch,18,10,9};
  std::array<int64_t,2> global_shape{batch,20};
  std::vector<Ort::Value> tensors;
  tensors.reserve(2);
  tensors.push_back(Ort::Value::CreateTensor<float>(
      mem_, board_data, joint_boards_.size(), board_shape.data(), 4));
  tensors.push_back(Ort::Value::CreateTensor<float>(
      mem_, global_data, joint_globals_.size(), global_shape.data(), 2));
  const char* in[] = {"board", "global_features"};
  const char* out[] = {"value_probability", "policy_logits"};
  const auto started = std::chrono::steady_clock::now();
  if (pipeline_profile_) stage.prepare_us = part_us(pipeline_begin);
  const float* probabilities = nullptr;
  const float* logits = nullptr;
  const void* invalid_flags = nullptr;
  const size_t policy_stride = compact_output ? 2550 : 8100;
  std::vector<Ort::Value> values;
  if (tensorrt_active_) {
    auto& device = *tensorrt_buffers_;
    if (cuda_transfer_) {
      auto& transfer = *cuda_transfer_;
      part_begin = std::chrono::steady_clock::now();
      transfer.mark(0);
      transfer.upload(device.board.GetTensorMutableData<float>(), board_data,
                      joint_boards_.size() * sizeof(float));
      transfer.upload(device.global.GetTensorMutableData<float>(), global_data,
                      joint_globals_.size() * sizeof(float));
      transfer.mark(1);
      if (pipeline_profile_) stage.h2d_us = part_us(part_begin);
      part_begin = std::chrono::steady_clock::now();
      Ort::RunOptions run;
      run.AddConfigEntry("disable_synchronize_execution_providers", "1");
      try {
        session_.Run(run, *joint_io_binding_);
        // Run and gather share the EP user stream. This does not change the
        // cached TensorRT/CUDA graph; every logical row is overwritten.
        if (compact_output)
          gpu_policy_gather_->gather(device.policy.GetTensorData<float>(),
                                     static_cast<int>(logical_batch), transfer.stream);
        transfer.mark(2);
        if (pipeline_profile_) stage.run_us = part_us(part_begin);
        part_begin = std::chrono::steady_clock::now();
        transfer.download(transfer.host_output, device.value.GetTensorData<float>(),
                          static_cast<size_t>(logical_batch) * sizeof(float));
        transfer.download(transfer.host_output + batch,
                          compact_output ? gpu_policy_gather_->policy() : device.policy.GetTensorData<float>(),
                          static_cast<size_t>(logical_batch) * policy_stride * sizeof(float));
        if (compact_output) {
          // Existing pinned full8100 staging has ample space. Use memcpy on
          // the CPU below so uint flags do not alias float objects.
          auto* flags = transfer.host_output + batch + batch * policy_stride;
          transfer.download(flags, gpu_policy_gather_->invalid(),
                            static_cast<size_t>(logical_batch) * sizeof(uint32_t));
          invalid_flags = flags;
        }
        transfer.mark(3);
        transfer.wait();
      } catch (...) {
        // Submitted async work may still touch staging on exceptional exits.
        transfer.sync_stream(transfer.stream);
        throw;
      }
      if (pipeline_profile_) {
        stage.d2h_us = part_us(part_begin);
        stage.gpu_h2d_us = transfer.duration(0, 1);
        stage.gpu_compute_us = transfer.duration(1, 2);
        stage.gpu_d2h_us = transfer.duration(2, 3);
      }
      probabilities = transfer.host_output;
      logits = transfer.host_output + batch;
    } else {
    joint_value_outputs_.resize(static_cast<size_t>(batch));
    joint_policy_outputs_.resize(static_cast<size_t>(batch) * 8100);
    // Graph replay bypasses ORT's CPU->GPU feeds and GPU->CPU fetches. Bind
    // device tensors once, and transfer every new input/output explicitly.
    part_begin = std::chrono::steady_clock::now();
    device.checked_copy(device.board.GetTensorMutableData<float>(),
                        joint_boards_.data(), joint_boards_.size() * sizeof(float), 1);
    device.checked_copy(device.global.GetTensorMutableData<float>(),
                        joint_globals_.data(), joint_globals_.size() * sizeof(float), 1);
    device.sync();
    if (pipeline_profile_) stage.h2d_us = part_us(part_begin);
    part_begin = std::chrono::steady_clock::now();
    session_.Run(Ort::RunOptions{nullptr}, *joint_io_binding_);
    device.sync();
    if (pipeline_profile_) stage.run_us = part_us(part_begin);
    part_begin = std::chrono::steady_clock::now();
    device.checked_copy(joint_value_outputs_.data(), device.value.GetTensorData<float>(),
                        static_cast<size_t>(logical_batch) * sizeof(float), 2);
    device.checked_copy(joint_policy_outputs_.data(), device.policy.GetTensorData<float>(),
                        static_cast<size_t>(logical_batch) * 8100 * sizeof(float), 2);
    if (pipeline_profile_) stage.d2h_us = part_us(part_begin);
    probabilities = joint_value_outputs_.data();
    logits = joint_policy_outputs_.data();
    }
  } else if (io_binding_enabled_) {
    joint_value_outputs_.resize(static_cast<size_t>(batch));
    joint_policy_outputs_.resize(static_cast<size_t>(batch) * 8100);
    std::array<int64_t, 1> value_output_shape{batch};
    std::array<int64_t, 2> policy_output_shape{batch, 8100};
    joint_value_output_ = Ort::Value::CreateTensor<float>(
        mem_, joint_value_outputs_.data(), joint_value_outputs_.size(),
        value_output_shape.data(), value_output_shape.size());
    joint_policy_output_ = Ort::Value::CreateTensor<float>(
        mem_, joint_policy_outputs_.data(), joint_policy_outputs_.size(),
        policy_output_shape.data(), policy_output_shape.size());
    joint_io_binding_->BindInput(in[0], tensors[0]);
    joint_io_binding_->BindInput(in[1], tensors[1]);
    joint_io_binding_->BindOutput(out[0], joint_value_output_);
    joint_io_binding_->BindOutput(out[1], joint_policy_output_);
    session_.Run(Ort::RunOptions{nullptr}, *joint_io_binding_);
    joint_io_binding_->SynchronizeOutputs();
    probabilities = joint_value_outputs_.data();
    logits = joint_policy_outputs_.data();
  } else {
    try {
      values = session_.Run(Ort::RunOptions{nullptr}, in, tensors.data(), 2,
                            out, 2);
    } catch (const Ort::Exception& e) {
      std::fprintf(stderr, "[onnx] joint Session.Run failed: %s\n", e.what());
      throw;
    }
    try {
      if (values.size() != 2 ||
          values[0].GetTensorTypeAndShapeInfo().GetShape() !=
              std::vector<int64_t>{batch} ||
          values[1].GetTensorTypeAndShapeInfo().GetShape() !=
              std::vector<int64_t>{batch, 8100})
        throw std::runtime_error("network v2: unexpected output shapes");
    } catch (const Ort::Exception& e) {
      std::fprintf(stderr,
                   "[onnx] invalid joint output tensor; output_count=%zu: %s\n",
                   values.size(), e.what());
      throw;
    }
    probabilities = values[0].GetTensorData<float>();
    logits = values[1].GetTensorData<float>();
  }
  last_us_ = std::chrono::duration_cast<std::chrono::microseconds>(
      std::chrono::steady_clock::now() - started).count();
  if (pipeline_profile_ && !tensorrt_active_) stage.run_us = last_us_;
  part_begin = std::chrono::steady_clock::now();
  std::vector<JointPrediction> result(inputs.size());
  for (size_t i = 0; i < inputs.size(); ++i) {
    const float p = probabilities[i];
    if (!std::isfinite(p) || p < 0 || p > 1)
      throw std::runtime_error("network v2: invalid value probability");
    result[i].value = 2.0f * p - 1.0f;
    // A range assignment constructs the owned copy directly, avoiding the
    // resize's zero-fill before overwriting all 8100 floats. Never return a
    // view of the reusable pinned buffer: search holds predictions over calls.
    if (invalid_flags) {
      uint32_t invalid = 0;
      std::memcpy(&invalid, static_cast<const unsigned char*>(invalid_flags) + i*sizeof(uint32_t), sizeof(invalid));
      if (invalid) throw std::runtime_error("network v2: nonfinite policy (GPU full8100 guard)");
    }
    result[i].compact_geometry = compact_output;
    result[i].policy_logits.assign(logits + i * policy_stride, logits + (i + 1) * policy_stride);
    if (!all_finite(result[i].policy_logits.data(), result[i].policy_logits.size()))
      throw std::runtime_error("network v2: nonfinite policy");
  }
  network_rows_ += static_cast<uint64_t>(batch);
  ++network_calls_;
  if (pipeline_profile_) {
    stage.publish_us = part_us(part_begin);
    stage.total_us = part_us(pipeline_begin);
    std::lock_guard<std::mutex> lock(pipeline_mutex_);
    ++pipeline_stats_.calls;
    pipeline_stats_.logical_rows += logical_batch;
    pipeline_stats_.physical_rows += batch;
    pipeline_stats_.prepare_us += stage.prepare_us;
    pipeline_stats_.h2d_us += stage.h2d_us;
    pipeline_stats_.run_us += stage.run_us;
    pipeline_stats_.d2h_us += stage.d2h_us;
    pipeline_stats_.publish_us += stage.publish_us;
    pipeline_stats_.total_us += stage.total_us;
    pipeline_stats_.gpu_h2d_us += stage.gpu_h2d_us;
    pipeline_stats_.gpu_compute_us += stage.gpu_compute_us;
    pipeline_stats_.gpu_d2h_us += stage.gpu_d2h_us;
  }
  if (joint_batch_observer_) joint_batch_observer_(inputs, result);
  return result;
}

std::vector<float> OnnxEvaluator::PredictRaw(const float* data, int B) {
  if (network_v2_) throw std::invalid_argument("network v2 cannot use legacy 15-channel input");
  if (B <= 0) return {};
  std::array<int64_t, 4> shape{B, VN_CH, VN_H, VN_W};
  Ort::Value in = Ort::Value::CreateTensor<float>(
      mem_, const_cast<float*>(data),
      static_cast<size_t>(B) * VN_SIZE, shape.data(), shape.size());

  std::vector<const char*> inames, onames;
  for (auto& s : in_names_) inames.push_back(s.c_str());
  for (auto& s : out_names_) onames.push_back(s.c_str());

  auto t0 = std::chrono::steady_clock::now();
  auto outs = session_.Run(Ort::RunOptions{nullptr}, inames.data(), &in, 1,
                           onames.data(), 1);
  auto t1 = std::chrono::steady_clock::now();
  last_us_ =
      std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count();

  float* p = outs[0].GetTensorMutableData<float>();
  return std::vector<float>(p, p + B);
}

std::vector<float> OnnxEvaluator::PredictBatch(
    const std::vector<ValueInput>& inputs) {
  auto started = std::chrono::steady_clock::now();
  auto out = value_cache_.predict(inputs, [&](const std::vector<ValueInput>& unique) {
    return PredictUncached(unique);
  });
  last_us_ = std::chrono::duration_cast<std::chrono::microseconds>(
      std::chrono::steady_clock::now() - started).count();
  return out;
}

std::vector<float> OnnxEvaluator::PredictUncached(
    const std::vector<ValueInput>& inputs) {
  if (inputs.empty()) return {};
  // DirectML 对每个新 batch 形状会重新编译/调优内核：把 batch 量化到固定桶，
  // 零填充到桶大小，推理后只取前 N 个输出，避免对局中反复 JIT。
  static const int kBuckets[] = {1,  8,  16, 24, 32,  48,  64, 96,
                                 128, 192, 256, 320, 384, 512, 768};
  int B = static_cast<int>(inputs.size());
  int Bpad = B;
  for (int b : kBuckets) {
    if (B <= b) {
      Bpad = b;
      break;
    }
  }
  thread_local std::vector<float> flat;
  flat.assign(static_cast<size_t>(Bpad) * VN_SIZE, 0.0f);
  for (size_t i = 0; i < inputs.size(); ++i)
    std::copy(inputs[i].begin(), inputs[i].end(),
              flat.begin() + i * VN_SIZE);
  std::vector<float> out = PredictRaw(flat.data(), Bpad);
  network_rows_ += Bpad;
  ++network_calls_;
  out.resize(B);
  return out;
}


// ---------------- PolicyModel ----------------
PolicyModel::PolicyModel(const std::string& model_path, bool use_cuda)
    : env_(ORT_LOGGING_LEVEL_WARNING, "jieqi_policy"),
      session_(nullptr),
      mem_(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)) {
  auto base_options = [&]() {
    Ort::SessionOptions o;
    o.SetIntraOpNumThreads(1);
    o.SetInterOpNumThreads(1);
    o.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    return o;
  };
#if defined(_WIN32)
  std::wstring mp = to_wpath(model_path);
  const wchar_t* cstr = mp.c_str();
  if (use_cuda) {
    Ort::SessionOptions so = base_options();
    bool configured = false;
    HMODULE hcudart = LoadLibraryA("cudart64_12.dll");
    if (hcudart) {
      using Cfn = int (*)(int*);
      auto gc = reinterpret_cast<Cfn>(GetProcAddress(hcudart, "cudaGetDeviceCount"));
      int nd = 0;
      if (gc && gc(&nd) == 0 && nd > 0) {
        OrtStatus* st = append_cuda_legacy(
            (OrtSessionOptions*)so, 0);
        if (st == nullptr) configured = true;
        else Ort::GetApi().ReleaseStatus(st);
      }
    }
    if (configured) {
      try {
        session_ = Ort::Session(env_, cstr, so);
        cuda_active_ = true;
      } catch (const Ort::Exception& e) {
        fprintf(stderr, "[policy] GPU EP failed (%s); fallback CPU\n", e.what());
      }
    }
  }
  if (!cuda_active_) {
    Ort::SessionOptions so = base_options();
    session_ = Ort::Session(env_, cstr, so);
  }
#else
  (void)use_cuda;
  Ort::SessionOptions so = base_options();
  session_ = Ort::Session(env_, model_path.c_str(), so);
#endif
  Ort::AllocatorWithDefaultOptions alloc;
  for (size_t i = 0; i < session_.GetInputCount(); ++i)
    in_names_.push_back(session_.GetInputNameAllocated(i, alloc).get());
  for (size_t i = 0; i < session_.GetOutputCount(); ++i)
    out_names_.push_back(session_.GetOutputNameAllocated(i, alloc).get());
}

std::pair<std::vector<float>, std::vector<float>> PolicyModel::PredictBatch(
    const std::vector<ValueInput>& inputs) {
  const int B = static_cast<int>(inputs.size());
  std::vector<float> flat(static_cast<size_t>(B) * VN_SIZE);
  for (int i = 0; i < B; ++i)
    std::copy(inputs[i].begin(), inputs[i].end(), flat.begin() + (size_t)i * VN_SIZE);
  std::array<int64_t, 4> shape{B, VN_CH, VN_H, VN_W};
  Ort::Value in = Ort::Value::CreateTensor<float>(
      mem_, flat.data(), flat.size(), shape.data(), shape.size());
  const char* in_names[] = {in_names_[0].c_str()};
  std::vector<const char*> out_names;
  for (auto& n : out_names_) out_names.push_back(n.c_str());
  auto outs = session_.Run(Ort::RunOptions{nullptr}, in_names, &in, 1,
                           out_names.data(), out_names.size());
  std::pair<std::vector<float>, std::vector<float>> res;
  const float* p0 = outs[0].GetTensorData<float>();
  int64_t n0 = outs[0].GetTensorTypeAndShapeInfo().GetElementCount();
  const float* p1 = outs[1].GetTensorData<float>();
  int64_t n1 = outs[1].GetTensorTypeAndShapeInfo().GetElementCount();
  res.first.assign(p0, p0 + n0);
  res.second.assign(p1, p1 + n1);
  return res;
}


std::vector<std::vector<float>> PolicyModel::PredictRootBatch(const std::vector<ValueInput>& inputs) {
  if(inputs.empty()) throw std::invalid_argument("empty root policy batch");
  const int B=int(inputs.size());
  std::vector<float> flat(size_t(B)*VN_SIZE);
  for(int i=0;i<B;++i)std::copy(inputs[i].begin(),inputs[i].end(),flat.begin()+size_t(i)*VN_SIZE);
  std::array<int64_t,4> shape{B,VN_CH,VN_H,VN_W};
  Ort::Value in=Ort::Value::CreateTensor<float>(mem_,flat.data(),flat.size(),shape.data(),shape.size());
  const char* ins[]={in_names_[0].c_str()};
  std::vector<const char*> names;for(auto& n:out_names_)names.push_back(n.c_str());
  auto values=session_.Run(Ort::RunOptions{nullptr},ins,&in,1,names.data(),names.size());
  std::vector<std::vector<float>> result;
  for(auto& v:values){auto n=v.GetTensorTypeAndShapeInfo().GetElementCount();auto p=v.GetTensorData<float>();result.emplace_back(p,p+n);}
  return result;
}

// ---------------- IdModel ----------------
IdModel::IdModel(const std::string& model_path, bool use_cuda)
    : env_(ORT_LOGGING_LEVEL_WARNING, "jieqi_id"),
      session_(nullptr),
      mem_(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)) {
  auto base_options = [&]() {
    Ort::SessionOptions o;
    o.SetIntraOpNumThreads(1);
    o.SetInterOpNumThreads(1);
    o.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    return o;
  };
#if defined(_WIN32)
  std::wstring mp = to_wpath(model_path);
  const wchar_t* cstr = mp.c_str();
  if (use_cuda) {
    Ort::SessionOptions so = base_options();
    bool configured = false;
    HMODULE hcudart = LoadLibraryA("cudart64_12.dll");
    if (hcudart) {
      using Cfn = int (*)(int*);
      auto gc = reinterpret_cast<Cfn>(GetProcAddress(hcudart, "cudaGetDeviceCount"));
      int nd = 0;
      if (gc && gc(&nd) == 0 && nd > 0) {
        OrtStatus* st = append_cuda_legacy(
            (OrtSessionOptions*)so, 0);
        if (st == nullptr)
          configured = true;
        else
          Ort::GetApi().ReleaseStatus(st);
      }
    }
    if (!configured) {
      HMODULE h = GetModuleHandleA("onnxruntime.dll");
      if (!h) h = LoadLibraryA("onnxruntime.dll");
      using DmlFn = OrtStatus* (*)(OrtSessionOptions*, int);
      auto dml = h ? reinterpret_cast<DmlFn>(GetProcAddress(
                         h, "OrtSessionOptionsAppendExecutionProvider_DML"))
                   : nullptr;
      if (dml && dml((OrtSessionOptions*)so, 0) == nullptr) configured = true;
    }
    if (configured) {
      try {
        session_ = Ort::Session(env_, cstr, so);
        cuda_active_ = true;
      } catch (const Ort::Exception& e) {
        fprintf(stderr, "[id] GPU EP failed (%s); fallback CPU\n", e.what());
      }
    }
  }
  if (!cuda_active_) {
    Ort::SessionOptions so = base_options();
    session_ = Ort::Session(env_, cstr, so);
  }
#else
  const char* cstr = model_path.c_str();
  if (use_cuda) {
    try {
      Ort::SessionOptions so = base_options();
      OrtCUDAProviderOptions copts{};
      copts.device_id = 0;
      so.AppendExecutionProvider_CUDA(copts);
      session_ = Ort::Session(env_, cstr, so);
      cuda_active_ = true;
    } catch (const Ort::Exception& e) {
      fprintf(stderr, "[id] CUDA failed (%s); fallback CPU\n", e.what());
    }
  }
  if (!cuda_active_) {
    Ort::SessionOptions so = base_options();
    session_ = Ort::Session(env_, cstr, so);
  }
#endif
  for (size_t i = 0; i < session_.GetInputCount(); ++i) {
    auto n = session_.GetInputNameAllocated(i, alloc_);
    in_names_.emplace_back(n.get());
  }
  for (size_t i = 0; i < session_.GetOutputCount(); ++i) {
    auto n = session_.GetOutputNameAllocated(i, alloc_);
    out_names_.emplace_back(n.get());
    if (std::string(n.get()) == "id_probs") id_out_idx_ = (int)i;
  }
}

std::vector<float> IdModel::InferId(const ValueInput& obs) {
  std::array<int64_t, 4> shape{1, VN_CH, VN_H, VN_W};
  Ort::Value in = Ort::Value::CreateTensor<float>(
      mem_, const_cast<float*>(obs.data()), VN_SIZE, shape.data(), shape.size());
  std::vector<const char*> inames, onames;
  for (auto& s : in_names_) inames.push_back(s.c_str());
  for (auto& s : out_names_) onames.push_back(s.c_str());
  auto outs = session_.Run(Ort::RunOptions{nullptr}, inames.data(), &in, 1,
                           onames.data(), onames.size());
  float* p = outs[id_out_idx_].GetTensorMutableData<float>();
  return std::vector<float>(p, p + PT_COUNT * VN_SQ);  // 7*90 = 630
}

}  // namespace jieqi
