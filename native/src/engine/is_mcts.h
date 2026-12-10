// SPDX-License-Identifier: MIT
// IS-MCTS 入口。默认保留历史单树实验实现；cfg.graph_chance=true 时启用
// Graph/Chance 实验实现：信息集节点可共享，动作统计放在父边上，暗子揭示
// 由根信念抽样的自洽世界提供显式 chance 后继。两条路径都从信念采样具体世界
// 产生合法状态，Graph/Chance 路径额外用严格历史重放并遮蔽 CNN 的暗子身份。
#pragma once

#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <vector>
#include "../core/game.h"
#include "../core/movegen.h"
#include "../core/rules.h"
#include "../core/types.h"
#include "belief_mcts.h"
#include "onnx_evaluator.h"

namespace jieqi {

// Optional wall intervals, in nanoseconds to avoid truncating short inner
// operations. Top-level stages and nested descent components are distinct.
struct GraphStageStats {
  bool enabled = false;
  int64_t run = 0, initialize = 0, batches = 0, prepare = 0, descent = 0;
  int64_t network = 0, backup = 0, contracts = 0, results = 0;
  int64_t apply = 0, key = 0, links = 0, queue = 0;
  int64_t construct = 0, destroy = 0;
};

struct GraphTimingStats {
  GraphStageStats stages;
  int64_t replay_us = 0;
  int64_t selection_us = 0;
  int64_t legal_us = 0;
  int64_t info_us = 0;
  int64_t key_us = 0;
  int64_t tensor_us = 0;
  int64_t nn_us = 0;
  uint64_t batches = 0;
  uint64_t simulations = 0;
  uint64_t leaves = 0;
  uint64_t terminal_leaves = 0;
  uint64_t check_extension_nodes = 0;
  uint64_t edge_hits = 0;
  uint64_t edge_creates = 0;
  uint64_t node_hits = 0;
  uint64_t node_creates = 0;
  uint64_t outcome_hits = 0;
  uint64_t outcome_creates = 0;
  uint64_t transposition_links = 0;
  uint64_t transposition_stops = 0;
  uint64_t node_visit_leaves = 0;
  uint64_t transposition_reused_leaves = 0;
  uint64_t recursive_q_calls = 0;
  uint64_t recursive_q_nodes = 0;
  int64_t recursive_q_us = 0;
  uint64_t recursive_q_cache_hits = 0;
  uint64_t recursive_q_invalidated_nodes = 0;
  int64_t recursive_q_invalidation_us = 0;
  uint64_t legal_cache_hits = 0;
  uint64_t legal_cache_misses = 0;
  uint64_t policy_cache_hits = 0;
  uint64_t policy_cache_misses = 0;
  uint64_t information_cache_hits = 0;
  uint64_t information_cache_misses = 0;
  uint64_t leaf_material_hits = 0, leaf_material_misses = 0;
  uint64_t history_prefix_bytes = 0;
  uint64_t policy_logits_live_bytes = 0, policy_logits_peak_bytes = 0;
  uint64_t policy_logits_releases = 0, policy_logits_released_bytes = 0;
  uint64_t legal_policy_capacity_bytes = 0;
  uint64_t root_legal_moves = 0;
  uint64_t nn_requested_rows = 0, nn_unique_rows = 0, nn_duplicate_rows = 0;
  uint64_t nn_same_node_duplicates = 0;
  uint64_t nn_coalesced_rows = 0, immediate_backups = 0;
  int64_t nn_diagnostic_us = 0;
  uint64_t feedback_submissions = 0, feedback_polls = 0, feedback_early = 0;
  int64_t feedback_wait_us = 0;
  uint64_t feedback_peak_pending = 0;
  uint64_t reused_nodes = 0, reused_predictions = 0, reused_root_visits_discarded = 0;
  int64_t reuse_prepare_us = 0;
  double root_prior_entropy = 0.0;
  double root_prior_max = 0.0;
  std::array<uint64_t, 33> nn_batch_calls{};
  std::array<int64_t, 33> nn_batch_us{};
};

class IsMctsSearch {
 public:
  IsMctsSearch(const Rules& rules, OnnxEvaluator& evaluator, MCTSConfig cfg = {});

  Move choose_move(const TrueState& real, Player us, uint64_t decision_key,
                   std::vector<ActionStat>* debug_stats = nullptr);

  void clear_graph_context() { graph_context_.reset(); }
  int64_t last_nn_us() const;
  int last_nn_evals() const;
  const GraphTimingStats& last_graph_timing() const { return graph_timing_; }

 private:
  const Rules& rules_;
  OnnxEvaluator& eval_;
  MCTSConfig cfg_;
  int64_t nn_us_ = 0;
  int nn_evals_ = 0;
  GraphTimingStats graph_timing_;
  std::shared_ptr<void> graph_context_;
};

}  // namespace jieqi
