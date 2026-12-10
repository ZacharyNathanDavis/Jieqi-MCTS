// SPDX-License-Identifier: MIT
// Step 11.1：ONNX Runtime C++ 封装，仅在 engine/ 内使用（core/information 不依赖 ONNX）。
// 加载 value_net.onnx，输入 [B,15,10,9] float32，输出 [B] 行棋方视角 V∈[-1,1]。
#pragma once

#include <cstdint>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#include <exception>
#include <functional>
#include <onnxruntime_cxx_api.h>
#include "tensor_builder.h"
#include "network_input_v2.h"
#include "exact_value_cache.h"
#include "exact_joint_cache.h"

namespace jieqi {

class GpuPolicyGather;

class OnnxEvaluator {
 public:
  explicit OnnxEvaluator(const std::string& model_path, int intra_threads = 1,
                         bool use_cuda = true, bool network_v2 = false,
                         int tensorrt_fixed_batch = 0);
  ~OnnxEvaluator();

  bool cuda_active() const { return cuda_active_; }
  bool tensorrt_active() const { return tensorrt_active_; }
  bool asynchronous_transfers() const { return cuda_transfer_ != nullptr; }
  int tensorrt_fixed_batch() const { return tensorrt_fixed_batch_; }
  bool network_v2() const { return network_v2_; }

  struct JointPrediction {
    float value = 0.0f;  // 2*p-1, current observer/side-to-move perspective
    std::vector<float> policy_logits;
    bool compact_geometry = false;
  };

  // Research API for a single idle fixed32 evaluator. Clear between games.
  void configure_joint_cache(size_t capacity, bool partial_rows) {
    if (cross_request_batching_active() || !network_v2_ || tensorrt_fixed_batch_ != 32)
      throw std::invalid_argument("joint cache requires one fixed32 joint evaluator");
    joint_cache_.configure(capacity, partial_rows ? JointCache::Mode::PartialRows : JointCache::Mode::FullCalls);
  }
  void clear_joint_cache() { joint_cache_.clear(); }
  JointCacheStats joint_cache_stats() const { return joint_cache_.stats(); }
  size_t joint_cache_entries() const { return joint_cache_.size(); }

  // Research-only observation of completed, owned joint outputs. Set or clear
  // only while this evaluator is idle. Normal inference leaves this unset.
  using JointBatchObserver = std::function<void(
      const std::vector<NetworkInputV2>&, const std::vector<JointPrediction>&)>;
  void set_joint_batch_observer(JointBatchObserver observer) {
    joint_batch_observer_ = std::move(observer);
  }

  struct CrossRequestBatchStats {
    uint64_t requests = 0;
    uint64_t batches = 0;
    uint64_t rows = 0;
    uint64_t merged_requests = 0;
    int64_t queue_wait_us = 0;
    int64_t service_us = 0;
    uint64_t compact_requests = 0, full_requests = 0;
    uint64_t failed_requests = 0, full_batches = 0;
    uint64_t fragments = 0, split_fragments = 0;
    std::array<uint64_t, 33> rows_by_batch{};
    std::array<uint64_t, 33> requests_by_batch{};
  };

  std::vector<JointPrediction> PredictJointBatch(
      const std::vector<NetworkInputV2>& inputs);
  // Explicit geometry-output API: the ordinary PredictJointBatch keeps its
  // full8100 contract even when the optional GPU gather is enabled.
  std::vector<JointPrediction> PredictJointCompactBatch(
      const std::vector<NetworkInputV2>& inputs);
  bool gpu_policy_gather_active() const {return gpu_policy_gather_ != nullptr;}

  // Experimental shared inference queue for independent search threads.
  // Disabled by default; callers must submit batches no larger than max_rows.
  void enable_cross_request_batching(int max_rows, int max_wait_us);
  bool cross_request_batching_active() const { return cross_request_batching_active_; }
  CrossRequestBatchStats cross_request_batch_stats() const;

  // When enabled, joint batches are padded to stable CUDA-friendly buckets.
  // Extra rows are ignored by the caller; the default remains exact-size.
  void set_joint_batch_buckets(bool enabled, bool include_12 = false) {
    joint_batch_buckets_ = enabled;
    joint_batch_include_12_ = enabled && include_12;
  }

  // Warm exact dynamic batch shapes once so CUDA/cuDNN plan selection is not
  // charged to the first graph-search decision. Search semantics remain exact
  // batch-size; this does not enable padding buckets.
  int64_t warmup_joint_batch_shapes(int max_batch = 32);

  // Reuse one ORT IoBinding and caller-owned CPU output buffers. This is an
  // opt-in path because it changes allocation/copy behavior and must be
  // benchmarked separately from the established Session::Run path.
  void set_io_binding(bool enabled);
  bool io_binding_active() const { return io_binding_enabled_; }

  // 批量推理；输入与训练同分布（0/1 规范化视角张量）。
  std::vector<float> PredictBatch(const std::vector<ValueInput>& inputs);
  // 便捷：原始连续内存（B*VN_SIZE 个 float，NCHW）。
  std::vector<float> PredictRaw(const float* data, int B);

  int64_t last_us() const { return last_us_.load(std::memory_order_relaxed); }
  void set_value_cache(size_t entries) { value_cache_.set_capacity(entries); }
  const ValueCacheStats& cache_stats() const { return value_cache_.stats(); }
  uint64_t network_rows() const { return network_rows_; }
  uint64_t network_calls() const { return network_calls_; }
  struct PipelineStats {
    uint64_t calls = 0, logical_rows = 0, physical_rows = 0;
    int64_t prepare_us = 0, h2d_us = 0, run_us = 0, d2h_us = 0;
    int64_t publish_us = 0, total_us = 0;
    double gpu_h2d_us = 0, gpu_compute_us = 0, gpu_d2h_us = 0;
  };
  PipelineStats pipeline_stats() const {
    std::lock_guard<std::mutex> lock(pipeline_mutex_);
    return pipeline_stats_;
  }
  size_t cache_entries() const { return value_cache_.size(); }


 private:
  Ort::Env env_;
  // Declared before session_: the user stream must outlive every EP/session.
  struct CudaTransfer;
  std::unique_ptr<CudaTransfer> cuda_transfer_;
  Ort::Session session_;
  Ort::MemoryInfo mem_;
  Ort::AllocatorWithDefaultOptions alloc_;
  std::vector<std::string> in_names_;
  std::vector<std::string> out_names_;
  bool cuda_active_ = false;
  bool tensorrt_active_ = false;
  bool network_v2_ = false;
  int tensorrt_fixed_batch_ = 0;
  bool profiling_enabled_ = false;
  bool joint_batch_buckets_ = false;
  bool joint_batch_include_12_ = false;
  bool io_binding_enabled_ = false;
  std::atomic<int64_t> last_us_{0};
  ExactValueCache<ValueInput> value_cache_;
  uint64_t network_rows_ = 0, network_calls_ = 0;
  bool pipeline_profile_ = false;
  mutable std::mutex pipeline_mutex_;
  PipelineStats pipeline_stats_;
  JointBatchObserver joint_batch_observer_;
  using JointCache = ExactJointCache<JointPrediction>;
  JointCache joint_cache_;
  // The graph search normally submits at most 32 leaves. Reserve the largest
  // supported bucket once so steady-state calls do not grow the host scratch.
  std::vector<float> joint_boards_;
  std::vector<float> joint_globals_;
  std::vector<float> joint_value_outputs_;
  std::vector<float> joint_policy_outputs_;
  std::unique_ptr<Ort::IoBinding> joint_io_binding_;
  Ort::Value joint_value_output_{nullptr};
  Ort::Value joint_policy_output_{nullptr};
  // CUDA Graph replay requires stable device inputs and outputs. CPU buffers
  // are staging only; every call copies fresh data outside the captured graph.
  struct TensorRTBuffers;
  std::unique_ptr<TensorRTBuffers> tensorrt_buffers_;
  // Destroy before the device tensors/session; the destructor body first
  // drains any submitted work on the evaluator's stream.
  std::unique_ptr<GpuPolicyGather> gpu_policy_gather_;
  struct JointRequest {
    const std::vector<NetworkInputV2>* inputs = nullptr;
    bool compact_output = false;
    size_t submitted_rows = 0, completed_rows = 0;
    std::vector<JointPrediction> outputs;
    std::mutex mutex;
    std::condition_variable done_cv;
    bool done = false;
    std::exception_ptr error;
    std::chrono::steady_clock::time_point queued_at;
  };
  std::atomic<bool> cross_request_batching_active_{false};
  int cross_request_max_rows_ = 0;
  int cross_request_wait_us_ = 0;
  bool cross_request_split_rows_ = false;
  mutable std::mutex cross_request_mutex_;
  std::condition_variable cross_request_cv_;
  std::deque<std::shared_ptr<JointRequest>> cross_request_queue_;
  std::thread cross_request_thread_;
  bool cross_request_stop_ = false;
  CrossRequestBatchStats cross_request_stats_;
  void serve_cross_requests();
  std::vector<JointPrediction> predict_joint_cached(
      const std::vector<NetworkInputV2>& inputs, bool compact_output);
  std::vector<JointPrediction> predict_joint_request(
      const std::vector<NetworkInputV2>& inputs, bool compact_output);
  std::vector<JointPrediction> predict_joint_batch_direct(
      const std::vector<NetworkInputV2>& inputs, bool compact_output = false);
  std::vector<float> PredictUncached(const std::vector<ValueInput>& inputs);
};

// 身份头模型（v6c.onnx）：单输入 obs，输出 value + id_probs[B,7,10,9]。
// 只在根对公共 obs（B=1）推理一次，供根世界采样做偏置；不参与叶子评估。
class IdModel {
 public:
  IdModel(const std::string& model_path, bool use_cuda = true);

  bool cuda_active() const { return cuda_active_; }

  // 对单个 viewer 视角 obs 推理身份概率，返回 7*10*9（行序 [t][view_row][col]）。
  std::vector<float> InferId(const ValueInput& obs);

 private:
  Ort::Env env_;
  Ort::Session session_;
  Ort::MemoryInfo mem_;
  Ort::AllocatorWithDefaultOptions alloc_;
  std::vector<std::string> in_names_;
  std::vector<std::string> out_names_;
  int id_out_idx_ = 1;
  bool cuda_active_ = false;
};

// 策略头模型（nn/train_policy.py 导出）：输入 [B,15,10,9]，输出两个 [B,90]
// （from_logits / to_logits）。着法打分 = from[f] + to[t]。
// 注意：张量是【行棋方视角】（黑方视角时行序翻转 ✓，见 build_value_input），
// 因此着法的行列索引也要做同样翻转后再查表。
class PolicyModel {
 public:
  PolicyModel(const std::string& model_path, bool use_cuda = true);

  bool cuda_active() const { return cuda_active_; }

  // 返回 pair(from_logits, to_logits)，各 B*90（行主序）
  std::pair<std::vector<float>, std::vector<float>> PredictBatch(
      const std::vector<ValueInput>& inputs);
  std::vector<std::vector<float>> PredictRootBatch(const std::vector<ValueInput>& inputs);

 private:
  Ort::Env env_;
  Ort::Session session_;
  Ort::MemoryInfo mem_;
  Ort::AllocatorWithDefaultOptions alloc_;
  std::vector<std::string> in_names_;
  std::vector<std::string> out_names_;
  bool cuda_active_ = false;
};

}  // namespace jieqi
