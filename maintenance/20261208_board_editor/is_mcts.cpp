// SPDX-License-Identifier: MIT
#include "is_mcts.h"
#include "recent_root.h"
#include <cstdio>
#include <filesystem>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <charconv>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <functional>
#include <future>
#include <mutex>
#include <memory_resource>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>
#include "C:/Users/64907/Desktop/新建文件夹 (14)/揭棋_第二组网络与搜索_20261019/maintenance/20261127_feedback_reuse/source/information/belief_state.h"
#include "C:/Users/64907/Desktop/新建文件夹 (14)/揭棋_第二组网络与搜索_20261019/maintenance/20261127_feedback_reuse/source/information/observation.h"
#include "C:/Users/64907/Desktop/新建文件夹 (14)/揭棋_第二组网络与搜索_20261019/maintenance/20261127_feedback_reuse/source/information/sampler.h"
#include "tensor_builder.h"
#include "network_policy_v2.h"
#include "joint_batch_key.h"

namespace jieqi {

namespace {

int move_key(const Move& m) { return m.from.index() * 100 + m.to.index(); }

bool graph_stage_profile() {
  const char* value = std::getenv("JIEQI_GRAPH_STAGE_PROFILE");
  return value && std::string_view(value) == "1";
}

class GraphStageClock {
 public:
  GraphStageClock(bool enabled, int64_t& total) : total_(enabled ? &total : nullptr) {
    if (total_) begin_ = std::chrono::steady_clock::now();
  }
  void stop() {
    if (!total_) return;
    *total_ += std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now()-begin_).count();
    total_ = nullptr;
  }
  ~GraphStageClock() { stop(); }
 private:
  int64_t* total_;
  std::chrono::steady_clock::time_point begin_;
};

// 由采样世界 + 公共历史重放，实例化当前节点具体 TrueState。
TrueState instantiate(const Rules& rules, const InitialWorld& w,
                      const Observation& obs) {
  TrueState st(rules);
  st.init_from_world(w);
  for (const PublicRecord& rec : obs.public_history) {
    Move m(rec.from, rec.to);
    if (!rules.legal(st.board(), m, rec.side))
      throw std::runtime_error("ismcts: replay illegal");
    if (!st.apply_lite(m))
      throw std::runtime_error("ismcts: replay apply failed");
  }
  st.reevaluate_terminal();
  return st;
}

// Build one strictly replayed state for this public history. Other sampled
// worlds can clone it and rebind only hidden identities and private ledgers.
TrueState instantiate_strict(const Rules& rules, const InitialWorld& w,
                             const Observation& obs) {
  TrueState st(rules);
  st.init_from_world(w);
  for (const PublicRecord& rec : obs.public_history) {
    Move m(rec.from, rec.to);
    if (st.side_to_move() != rec.side)
      throw std::runtime_error("graph-chance: replay side mismatch");
    if (!rules.legal(st.board(), m, rec.side))
      throw std::runtime_error("graph-chance: replay illegal");
    if (!st.apply(m, /*evaluate_terminal=*/false))
      throw std::runtime_error("graph-chance: replay apply failed");
    const PublicRecord& got = st.history().back();
    if (got.mover_dark != rec.mover_dark ||
        got.revealed_type != rec.revealed_type ||
        got.cap.occurred != rec.cap.occurred ||
        got.cap.target_dark != rec.cap.target_dark ||
        got.cap.dark_type_public != rec.cap.dark_type_public ||
        got.cap.at != rec.cap.at ||
        got.cap.revealed_type != rec.cap.revealed_type)
      throw std::runtime_error("graph-chance: replay public record mismatch");
  }
  st.reevaluate_terminal();
  return st;
}

class GraphPreparePool {
 public:
  GraphPreparePool() {
    constexpr size_t kThreads = 8;
    workers_.reserve(kThreads);
    for (size_t i = 0; i < kThreads; ++i)
      workers_.emplace_back([this] { worker_loop(); });
  }

  ~GraphPreparePool() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      stopping_ = true;
    }
    work_ready_.notify_all();
    for (std::thread& worker : workers_)
      if (worker.joinable()) worker.join();
  }

  GraphPreparePool(const GraphPreparePool&) = delete;
  GraphPreparePool& operator=(const GraphPreparePool&) = delete;

  template <class Function>
  void run(size_t count, Function&& function) {
    if (count == 0) return;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      task_ = std::forward<Function>(function);
      count_ = count;
      next_.store(0, std::memory_order_relaxed);
      active_ = workers_.size();
      error_ = nullptr;
      ++generation_;
    }
    work_ready_.notify_all();
    std::unique_lock<std::mutex> lock(mutex_);
    work_done_.wait(lock, [this] { return active_ == 0; });
    task_ = {};
    std::exception_ptr error = error_;
    lock.unlock();
    if (error) std::rethrow_exception(error);
  }

 private:
  std::vector<std::thread> workers_;
  std::mutex mutex_;
  std::condition_variable work_ready_;
  std::condition_variable work_done_;
  std::function<void(size_t)> task_;
  std::atomic<size_t> next_{0};
  size_t count_ = 0;
  size_t active_ = 0;
  uint64_t generation_ = 0;
  bool stopping_ = false;
  std::exception_ptr error_;

  void worker_loop() {
    uint64_t seen_generation = 0;
    for (;;) {
      std::function<void(size_t)> task;
      size_t count = 0;
      {
        std::unique_lock<std::mutex> lock(mutex_);
        work_ready_.wait(lock, [this, seen_generation] {
          return stopping_ || generation_ != seen_generation;
        });
        if (stopping_) return;
        seen_generation = generation_;
        task = task_;
        count = count_;
      }

      for (;;) {
        const size_t index = next_.fetch_add(1, std::memory_order_relaxed);
        if (index >= count) break;
        try {
          task(index);
        } catch (...) {
          std::lock_guard<std::mutex> lock(mutex_);
          if (!error_) error_ = std::current_exception();
        }
      }

      {
        std::lock_guard<std::mutex> lock(mutex_);
        if (--active_ == 0) work_done_.notify_one();
      }
    }
  }
};

struct PreparedGraphSample {
  TrueState state;
  int64_t replay_us = 0;
};

enum NodeKind { DECISION, ACTION };

// DECISION：信息集（某行棋方），W 为该节点行棋方视角；children 按 move_key -> ACTION。
// ACTION：某方已走出的动作（W 为行动方视角）；
//   明子动作 children 仅有 key=0（后继 DECISION）；
//   暗子动作（翻开=机会）children 按 key=1+身份 -> 各身份后继 DECISION。
struct Node {
  NodeKind kind;
  Move move;
  bool dark_move = false;
  Node* parent = nullptr;
  std::map<int, std::unique_ptr<Node>> children;
  int N = 0;
  double W = 0.0;
  explicit Node(NodeKind k, const Move& m) : kind(k), move(m) {}
  double Q() const { return N ? W / N : 0.0; }
};

// 终局（移动后局面）对当前行棋方的价值。
float terminal_value(const TrueState& st) {
  GameResult r = st.result();
  if (r == GameResult::DRAW) return 0.0f;
  Player winner = r == GameResult::RED_WIN ? Player::RED : Player::BLACK;
  return winner == st.side_to_move() ? 1.0f : -1.0f;
}

int terminal_outcome_for(Player root_side, GameResult result) {
  if (result == GameResult::DRAW) return 0;
  const Player winner = result == GameResult::RED_WIN ? Player::RED : Player::BLACK;
  return winner == root_side ? 1 : -1;
}

// backprop：DECISION 行棋方翻转（到 parent ACTION）；ACTION 与 parent DECISION 同视角，不翻转。
void backprop(Node* start, float v) {
  double val = v;
  for (Node* cur = start; cur; cur = cur->parent) {
    cur->W += val;
    cur->N += 1;
    if (cur->kind == DECISION)
      val = -val;
  }
}

}  // namespace

class IsMctsImpl {
 public:
  IsMctsImpl(const Rules& rules, OnnxEvaluator& ev, MCTSConfig cfg)
      : rules_(rules), eval_(ev), cfg_(cfg), gen_(rules) {}

  std::vector<ActionStat> run(const TrueState& real, Player us, uint64_t key) {
    Observation obs = build_observation(real, us);
    BeliefState belief = build_belief(rules_, obs);
    ConstrainedSampler sampler(rules_, belief, key);

    root_moves_ = gen_.generate_legal(real.board(), us, &real.rule_context());
    if (root_moves_.empty()) return {};

    root_ = std::make_unique<Node>(DECISION, Move{});

    // 总模拟数对齐 K 树预算：覆盖根动作 + 深搜。
    int root_rounds =
        (static_cast<int>(root_moves_.size()) + cfg_.worlds - 1) / cfg_.worlds;
    int total_sims = (cfg_.sims + root_rounds) * cfg_.worlds;

    for (int si = 0; si < total_sims; ++si) {
      InitialWorld w = sampler.sample(si);
      TrueState st = instantiate(rules_, w, obs);
      Node* node = root_.get();
      Rng rng(splitmix64_const(key ^ 0x9E37u ^ (si * 0x85EBCA77u)));

      while (true) {
        // 性能对齐：belief_mcts 用 lite_rules（nullptr + apply_lite）✓
        // 实测完整规则路径每步 3.3 毫秒 ✗ → 慢 25 倍 ✗（是本次对照不可行的唯一原因 ✓）
        std::vector<Move> legal = gen_.generate_legal(
            st.board(), st.side_to_move(), nullptr);

        if (legal.empty()) {
          backprop(node, -1.0f);  // 无合法着法：当前行棋方负
          break;
        }

        std::vector<Move> unvisited;
        for (const Move& m : legal)
          if (node->children.find(move_key(m)) == node->children.end())
            unvisited.push_back(m);

        if (!unvisited.empty()) {
          // 展开一个新动作：建 ACTION，apply，建后继 DECISION，评估。
          Move m = unvisited[rng.next() % unvisited.size()];
          const Piece* pm = st.board().get(m.from);
          bool mover_dark = pm && !pm->revealed;

          // 防御：apply 可能失败（该世界下非法）✗ —— 失败时局面不变，
          // 下面取 m.to 会拿到 nullptr → 实测访问违例崩溃 ✓
          if (!st.apply_lite(m)) {
            backprop(node, -1.0f);
            break;
          }
          int succ_key;
          int flip_id = 0;
          if (mover_dark) {
            const Piece* q = st.board().get(m.to);
            if (!q) { backprop(node, -1.0f); break; }   // 空指针保护 ✓
            flip_id = static_cast<int>(q->type);
            succ_key = 1 + flip_id;
          } else {
            succ_key = 0;
          }

          auto act = std::make_unique<Node>(ACTION, m);
          act->dark_move = mover_dark;
          act->parent = node;
          Node* actp = act.get();
          node->children[move_key(m)] = std::move(act);

          auto succ = std::make_unique<Node>(DECISION, m);
          succ->parent = actp;
          Node* succp = succ.get();
          actp->children[succ_key] = std::move(succ);

          float v;
          if (st.result() != GameResult::ONGOING)
            v = terminal_value(st);
          else
            v = eval_one(st);
          backprop(succp, v);
          break;
        }

        // 全部动作已在树：PUCT 选 ACTION（ACTION.W 为行动方视角，直接最大化 Q）。
        Node* act = puct_descend(node, legal);
        if (!act) {
          backprop(node, -1.0f);
          break;
        }
        if (!st.apply_lite(act->move)) {
          backprop(node, -1.0f);
          break;
        }

        int succ_key;
        if (act->dark_move) {
          const Piece* q = st.board().get(act->move.to);
          if (!q) { backprop(node, -1.0f); break; }   // 空指针保护 ✓
          succ_key = 1 + static_cast<int>(q->type);
        } else {
          succ_key = 0;
        }

        auto it = act->children.find(succ_key);
        if (it == act->children.end()) {
          // 该 w 身份分支首次出现：建后继 DECISION，评估，结束。
          auto succ = std::make_unique<Node>(DECISION, act->move);
          succ->parent = act;
          Node* succp = succ.get();
          act->children[succ_key] = std::move(succ);

          float v;
          if (st.result() != GameResult::ONGOING)
            v = terminal_value(st);
          else
            v = eval_one(st);
          backprop(succp, v);
          break;
        }

        node = it->second.get();  // 继续沿已评估的后继 DECISION 下降
      }
    }

    // 构造根动作统计：root DECISION 下每个 ACTION 的访问/价值（跨身份天然聚合）。
    std::vector<ActionStat> stats;
    for (const Move& m : root_moves_) {
      auto it = root_->children.find(move_key(m));
      if (it == root_->children.end() || it->second->N == 0) continue;
      double mean = it->second->Q();  // 根行棋方（行动方）视角
      int vis = it->second->N;
      stats.push_back({m, vis, mean, 0.0, mean - cfg_.lambda * 0.0});
    }
    return stats;
  }

  int64_t nn_us() const { return nn_us_; }
  int nn_evals() const { return nn_evals_; }

 private:
  float eval_one(const TrueState& st) {
    ValueInput x = build_value_input(st, st.side_to_move());
    auto t0 = std::chrono::steady_clock::now();
    float v = eval_.PredictRaw(x.data(), 1)[0];
    auto t1 = std::chrono::steady_clock::now();
    nn_us_ +=
        std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count();
    nn_evals_ += 1;
    return v;
  }

  Node* puct_descend(Node* node, const std::vector<Move>& legal) {
    Node* best = nullptr;
    double bestu = -1e30;
    for (const Move& m : legal) {
      auto it = node->children.find(move_key(m));
      if (it == node->children.end()) continue;
      Node* act = it->second.get();
      double u = act->Q() + cfg_.c_puct *
                                std::sqrt(static_cast<double>(node->N)) /
                                (1.0 + act->N);
      if (u > bestu) {
        bestu = u;
        best = act;
      }
    }
    return best;
  }

  const Rules& rules_;
  OnnxEvaluator& eval_;
  MCTSConfig cfg_;
  MoveGenerator gen_;
  std::vector<Move> root_moves_;
  std::unique_ptr<Node> root_;
  int64_t nn_us_ = 0;
  int nn_evals_ = 0;
};

namespace {

struct GraphNode;
using GraphOutcomeKey = std::pair<int, uint64_t>;

GraphOutcomeKey graph_outcome_key(int reveal_key, uint64_t child_info_key) {
  return {reveal_key, child_info_key};
}

struct GraphOutcome {
  int key = 0;
  PieceType mover_type = PieceType::NONE;
  PieceType target_type = PieceType::NONE;
  double probability = 0.0;
  GraphNode* child = nullptr;
  int N = 0;
  double W = 0.0;  // parent-action perspective, for diagnostics
  int virtual_N = 0;
  double virtual_W = 0.0;
  double Q() const { return N ? W / N : 0.0; }
};

struct GraphEdge {
  explicit GraphEdge(std::pmr::memory_resource* resource = std::pmr::get_default_resource())
      : outcomes(resource) {}
  Move move;
  double prior = 0.0;
  int N = 0;
  double W = 0.0;  // parent decision-node perspective
  int virtual_N = 0;
  double virtual_W = 0.0;
  std::pmr::map<GraphOutcomeKey, GraphOutcome> outcomes;
  ObservedTerminalStats sampled_terminals;
  uint64_t opponent_reply_samples = 0;
  std::map<int, OpponentReplyStat> opponent_replies;
  double Q() const { return N ? W / N : 0.0; }
};

void add_observed_terminal(ObservedTerminalStats& stats, int root_outcome,
                           int plies) {
  if (root_outcome > 0) ++stats.wins;
  else if (root_outcome < 0) ++stats.losses;
  else ++stats.draws;
  stats.plies_sum += static_cast<uint64_t>(plies);
  if (stats.min_plies < 0 || plies < stats.min_plies) stats.min_plies = plies;
  stats.max_plies = std::max(stats.max_plies, plies);
}

struct GraphNode {
  explicit GraphNode(std::pmr::memory_resource* resource = std::pmr::get_default_resource())
      : edges(resource) {}
  uint64_t key = 0;
  Player side = Player::RED;
  int N = 0;
  double W = 0.0;  // node side-to-move perspective
  int direct_visits = 0;  // simulations ending here that actually visit the node
  double network_U = 0.0;  // direct NN estimate only, node perspective
  bool has_network_U = false;
  bool has_policy_prediction = false;
  bool retained_prediction = false;
  bool compact_policy = false;
  std::optional<double> terminal_U;  // exact rule result; never a search estimate
  std::vector<float> policy_logits;  // v2 observer network; never sampled identities
  std::unique_ptr<std::array<int16_t,90>> policy_source_offsets;
  std::vector<double> legal_policy;  // cached softmax over this node's legal moves
  bool legal_policy_initialized = false;
  bool policy_edges_initialized = false;
  // std::map preserves these addresses across insertion. Iteration follows
  // legal_moves so the PUCT tie order remains identical to the reference.
  std::vector<GraphEdge*> policy_edges;
  int incoming_edges = 0;
  std::vector<GraphNode*> incoming_parents;
  int virtual_N = 0;
  double virtual_W = 0.0;
  std::pmr::map<int, GraphEdge> edges;
  std::vector<Move> legal_moves;
  bool legal_moves_initialized = false;
  double recursive_q_cache = 0.0;
  bool recursive_q_cache_valid = false;
  uint64_t recursive_q_invalidation_epoch = 0;
  double Q() const { return N ? W / N : 0.0; }
};

struct GraphNodeDelete {
  std::pmr::memory_resource* resource = nullptr;
  void operator()(GraphNode* node) const noexcept {
    if (!node) return;
    if (!resource) { delete node; return; }
    std::destroy_at(node);
    resource->deallocate(node, sizeof(GraphNode), alignof(GraphNode));
  }
};
using GraphNodeOwner = std::unique_ptr<GraphNode, GraphNodeDelete>;

struct GraphPathStep {
  GraphNode* parent = nullptr;
  GraphEdge* edge = nullptr;
  GraphOutcome* outcome = nullptr;
  GraphNode* child = nullptr;
};

struct TypeChoice {
  PieceType type = PieceType::NONE;
  double probability = 1.0;
};

struct GraphOutcomeSpec {
  PieceType mover_type = PieceType::NONE;
  PieceType target_type = PieceType::NONE;
  double probability = 1.0;
  int key = 0;
};

enum class GraphLeafKind { Evaluation, Terminal, Transposition, Fallback };

struct PendingGraphLeaf {
  GraphNode* leaf = nullptr;
  std::vector<GraphPathStep> path;
  ValueInput input{};
  NetworkInputV2 joint_input{};
  float value = 0.0f;
  int rv_slot=-1,rv_pair=-1;
  uint64_t rv_world_hash=0;
  bool needs_eval = false;
  bool retained_evaluation = false;
  GraphLeafKind kind = GraphLeafKind::Evaluation;
  std::optional<int> sampled_terminal_root_outcome;
  int sampled_terminal_plies = 0;
};

int64_t elapsed_us(std::chrono::steady_clock::time_point begin) {
  return std::chrono::duration_cast<std::chrono::microseconds>(
             std::chrono::steady_clock::now() - begin)
      .count();
}

uint64_t fnv1a(const std::string& s) {
  uint64_t h = 1469598103934665603ULL;
  for (unsigned char c : s) {
    h ^= static_cast<uint64_t>(c);
    h *= 1099511628211ULL;
  }
  return h;
}

// Serialize only the immutable root public-history prefix once per search.
// The exact byte stream remains part of the original FNV key on every call.
std::string public_history_text(const std::vector<PublicRecord>& history) {
  std::string text;
  text.reserve(history.size()*48);
  auto number=[&](auto value) {
    char buffer[32];auto result=std::to_chars(buffer,buffer+sizeof(buffer),value);
    if(result.ec!=std::errc())throw std::runtime_error("history integer formatting failed");
    text.append(buffer,result.ptr);
  };
  auto comma=[&](){text.push_back(',');};
  for(const auto& record:history) {
    number(record.ply);comma();number(idx(record.side));comma();
    number(record.from.index());comma();number(record.to.index());comma();
    number(static_cast<int>(record.mover_dark));comma();number(pidx(record.revealed_type));comma();
    text.append(record.uci);comma();number(static_cast<int>(record.cap.occurred));comma();
    number(static_cast<int>(record.cap.target_dark));comma();number(static_cast<int>(record.cap.dark_type_public));comma();
    number(static_cast<int>(record.cap.at.row));comma();number(static_cast<int>(record.cap.at.col));comma();
    number(pidx(record.cap.revealed_type));text.push_back(';');
  }
  return text;
}

uint64_t observation_key_hash(const Observation& o, std::string_view history_prefix={},
                              size_t prefix_records=0) {
  if(prefix_records>o.public_history.size())throw std::runtime_error("graph history prefix exceeds observation");
  uint64_t h = 1469598103934665603ULL;
  auto append_byte = [](uint64_t& hash, unsigned char byte) {
    hash ^= static_cast<uint64_t>(byte);
    hash *= 1099511628211ULL;
  };
  auto append_text = [&h, &append_byte](std::string_view text) {
    for (unsigned char byte : text) append_byte(h, byte);
  };
  auto append_number = [&h, &append_byte](auto value) {
    char buffer[32];
    const auto result = std::to_chars(buffer, buffer + sizeof(buffer), value);
    if (result.ec != std::errc())
      throw std::runtime_error("observation key integer formatting failed");
    for (const char* p = buffer; p != result.ptr; ++p)
      append_byte(h, static_cast<unsigned char>(*p));
  };
  auto comma = [&]() { append_byte(h, ','); };
  auto semicolon = [&]() { append_byte(h, ';'); };

  append_number(idx(o.viewer)); comma();
  append_number(static_cast<int>(o.policy)); comma();
  append_number(o.ply); comma();
  append_number(idx(o.side_to_move)); comma();
  append_number(static_cast<int>(o.result)); comma();
  append_number(o.no_progress); comma();
  append_number(o.public_hash); comma();
  append_number(o.rule_summary.repetition_count); comma();
  append_number(o.rule_summary.check_plies_counted); semicolon();
  for (int k = 0; k < 2; ++k) {
    append_number(o.rule_summary.check_streak[k]); comma();
    append_number(o.rule_summary.check_piece_streak[k]); comma();
    append_number(o.rule_summary.check_distinct_pieces[k]); comma();
    append_number(o.rule_summary.chase_streak[k]); semicolon();
  }
  for (int cell : o.cell) {
    append_number(cell);
    comma();
  }
  semicolon();
  append_number(o.public_history.size()); semicolon();
  append_text(history_prefix);
  for (size_t i=prefix_records;i<o.public_history.size();++i) {
    const auto& record=o.public_history[i];
    append_number(record.ply); comma();
    append_number(idx(record.side)); comma();
    append_number(record.from.index()); comma();
    append_number(record.to.index()); comma();
    append_number(static_cast<int>(record.mover_dark)); comma();
    append_number(pidx(record.revealed_type)); comma();
    append_text(record.uci); comma();
    append_number(static_cast<int>(record.cap.occurred)); comma();
    append_number(static_cast<int>(record.cap.target_dark)); comma();
    append_number(static_cast<int>(record.cap.dark_type_public)); comma();
    append_number(static_cast<int>(record.cap.at.row)); comma();
    append_number(static_cast<int>(record.cap.at.col)); comma();
    append_number(pidx(record.cap.revealed_type)); semicolon();
  }
  append_number(o.my_private_captures.size()); semicolon();
  for (const auto& capture : o.my_private_captures) {
    append_number(capture.ply); comma();
    append_number(capture.start_square.index()); comma();
    append_number(pidx(capture.type)); comma();
    append_number(idx(capture.owner)); semicolon();
  }
  return h;
}

uint64_t belief_key(const BeliefState& b) {
  uint64_t h = 0xB17E1EF00DULL;
  h = hash_combine(h, static_cast<uint64_t>(idx(b.viewer)));
  h = hash_combine(h, static_cast<uint64_t>(static_cast<int>(b.policy)));
  for (int k = 0; k < 2; ++k) {
    for (int t = 0; t < PT_COUNT; ++t)
      h = hash_combine(h, static_cast<uint64_t>(b.residual[k][t] + 1));
    for (const auto& kv : b.pins[k]) {
      h = hash_combine(h, static_cast<uint64_t>(kv.first + 1));
      h = hash_combine(h, static_cast<uint64_t>(pidx(kv.second.type) + 2));
    }
    for (const Position& p : b.unknown[k])
      h = hash_combine(h, static_cast<uint64_t>(p.index() + 1));
  }
  return h;
}

uint64_t graph_info_key(const Observation& obs, const BeliefState& belief) {
  uint64_t h = observation_key_hash(obs);
  return hash_combine(h, belief_key(belief));
}

// These digests only index a cache of the ORIGINAL full graph_info_key. They
// never replace the graph key or its complete history/private-inventory input.
// Explicit fields avoid struct padding and hidden identities in fingerprints.
uint64_t append_public_record_digest(uint64_t h, const PublicRecord& rec) {
  auto add = [&h](auto value) { h = hash_combine(h, static_cast<uint64_t>(value)); };
  add(rec.ply); add(idx(rec.side)); add(rec.from.index()); add(rec.to.index());
  add(rec.mover_dark); add(pidx(rec.revealed_type));
  add(rec.uci.size());
  for (unsigned char ch : rec.uci) add(ch);
  add(rec.cap.occurred); add(rec.cap.target_dark); add(rec.cap.dark_type_public);
  add(rec.cap.at.row); add(rec.cap.at.col); add(pidx(rec.cap.revealed_type));
  return h;
}

uint64_t public_history_digest(const std::vector<PublicRecord>& history) {
  uint64_t h = 0x484953544F525931ULL;
  for (const auto& rec : history) h = append_public_record_digest(h, rec);
  return h;
}

struct ObserverCacheKey {
  uint64_t summary = 0;
  uint64_t public_history = 0;
  uint64_t private_history = 0;
  size_t public_size = 0;
  size_t private_size = 0;
  bool operator==(const ObserverCacheKey&) const = default;
};

struct ObserverCacheKeyHash {
  size_t operator()(const ObserverCacheKey& key) const {
    uint64_t h = hash_combine(key.summary, key.public_history);
    h = hash_combine(h, key.private_history);
    h = hash_combine(h, key.public_size);
    return static_cast<size_t>(hash_combine(h, key.private_size));
  }
};

ObserverCacheKey observer_cache_key(const Observation& summary,
                                    uint64_t history_digest, size_t history_size,
                                    const std::vector<PrivateCapture>& captures) {
  ObserverCacheKey key;
  key.summary = 0x4F42534552564531ULL;
  auto add = [&key](auto value) {
    key.summary = hash_combine(key.summary, static_cast<uint64_t>(value));
  };
  add(idx(summary.viewer)); add(static_cast<int>(summary.policy)); add(summary.ply);
  add(idx(summary.side_to_move)); add(static_cast<int>(summary.result));
  add(summary.no_progress); add(summary.public_hash);
  add(summary.rule_summary.repetition_count); add(summary.rule_summary.check_plies_counted);
  for (int k = 0; k < 2; ++k) {
    add(summary.rule_summary.check_streak[k]);
    add(summary.rule_summary.check_piece_streak[k]);
    add(summary.rule_summary.check_distinct_pieces[k]);
    add(summary.rule_summary.chase_streak[k]);
  }
  for (int code : summary.cell) add(code);
  key.public_history = history_digest;
  key.public_size = history_size;
  key.private_history = 0x5052495641544531ULL;
  for (const auto& capture : captures) {
    key.private_history = hash_combine(key.private_history, capture.ply);
    key.private_history = hash_combine(key.private_history, capture.start_square.index());
    key.private_history = hash_combine(key.private_history, pidx(capture.type));
    key.private_history = hash_combine(key.private_history, idx(capture.owner));
  }
  key.private_size = captures.size();
  return key;
}

int outcome_type_code(PieceType t) {
  return t == PieceType::NONE ? 0 : pidx(t) + 1;
}

int outcome_key(PieceType mover, PieceType target) {
  return outcome_type_code(mover) * 8 + outcome_type_code(target);
}

// This table is immutable and contains only deterministic reveal metadata.
// It is deliberately separate from sampled worlds and graph statistics: using
// it cannot merge hidden assignments or change the chance distribution.
struct ChanceOutcomeMetadata {
  PieceType mover_type = PieceType::NONE;
  PieceType target_type = PieceType::NONE;
  int key = 0;
};

const ChanceOutcomeMetadata& chance_outcome_metadata(PieceType mover,
                                                      PieceType target) {
  static const auto table = [] {
    std::array<std::array<ChanceOutcomeMetadata, 8>, 8> result{};
    for (int mover_code = 0; mover_code < 8; ++mover_code) {
      for (int target_code = 0; target_code < 8; ++target_code) {
        const PieceType mover_type =
            mover_code == 0 ? PieceType::NONE
                            : static_cast<PieceType>(mover_code - 1);
        const PieceType target_type =
            target_code == 0 ? PieceType::NONE
                             : static_cast<PieceType>(target_code - 1);
        result[mover_code][target_code] = {
            mover_type, target_type, mover_code * 8 + target_code};
      }
    }
    return result;
  }();
  return table[outcome_type_code(mover)][outcome_type_code(target)];
}

class GraphChanceImpl {
 public:
  using QMemo = std::pmr::unordered_map<GraphNode*, double>;
  using QStack = std::pmr::unordered_set<GraphNode*>;

  GraphChanceImpl(const Rules& rules, OnnxEvaluator& ev, MCTSConfig cfg)
      : rules_(rules),
        eval_(ev),
        cfg_(cfg),
        gen_(rules),
        capture_target_type_visible_(rules.spec().policy !=
                                     CapturePolicy::HIDDEN_FROM_ALL) {}

  bool can_reuse(const TrueState& real, Player us) const {
    if (!cfg_.graph_reuse_evaluated || reuse_rounds_ >= 4 || nodes_.size() > 32768 ||
        real.ply() <= last_root_ply_ || last_root_ply_ < 0) return false;
    const auto observation=build_observation(real,us);
    const auto belief=build_belief(rules_,observation);
    return nodes_.find(graph_info_key(observation,belief)) != nodes_.end();
  }

  std::vector<ActionStat> run(const TrueState& real, Player us, uint64_t key) {
    timing_ = {};
    rv_start();
    ui_start();
    nn_us_=0;
    nn_evals_=0;
    q_invalidation_roots_.clear();
    q_invalidation_stack_.clear();
    leaf_material_.reset();
    begin_recursive_q_workspace(1);
    timing_.stages.enabled = graph_stage_profile();
    auto& stage = timing_.stages;
    GraphStageClock run_clock(stage.enabled, stage.run);
    GraphStageClock init_clock(stage.enabled, stage.initialize);
    if (!std::isfinite(cfg_.graph_fpu_value) || cfg_.graph_fpu_value < 0.0 ||
        !std::isfinite(cfg_.graph_virtual_loss) || cfg_.graph_virtual_loss < 0.0)
      throw std::invalid_argument("graph FPU/virtual-loss parameters must be finite and nonnegative");
    if (cfg_.graph_reuse_evaluated &&
        (!eval_.network_v2() || cfg_.graph_root_policy_temperature > 0.0))
      throw std::invalid_argument("evaluated graph reuse requires joint evaluator and uniform root/interior policy settings");
    const auto move_started = std::chrono::steady_clock::now();
    const auto deadline = cfg_.movetime_ms > 0
                              ? move_started + std::chrono::milliseconds(cfg_.movetime_ms)
                              : std::chrono::steady_clock::time_point::max();
    if (rules_.native_abj())
      throw std::invalid_argument(
          "graph-chance currently requires the non-ABJ rule profile");

    auto info_begin = std::chrono::steady_clock::now();
    root_obs_ = build_observation(real, us);
    root_belief_ = build_belief(rules_, root_obs_);
    if (cfg_.graph_history_text_cache) root_history_text_ = public_history_text(root_obs_.public_history);
    timing_.history_prefix_bytes = root_history_text_.size();
    const uint64_t root_history_digest = public_history_digest(root_obs_.public_history);
    timing_.info_us += elapsed_us(info_begin);
    ConstrainedSampler sampler(rules_, root_belief_, key);
    auto legal_begin = std::chrono::steady_clock::now();
    root_moves_ = gen_.generate_legal(real.board(), us, &real.rule_context());
    timing_.legal_us += elapsed_us(legal_begin);
    if (root_moves_.empty()) return {};

    auto key_begin = std::chrono::steady_clock::now();
    const uint64_t root_key = graph_info_key(root_obs_, root_belief_);
    timing_.key_us += elapsed_us(key_begin);
    if (cfg_.graph_reuse_evaluated && !nodes_.empty()) {
      const auto begin=std::chrono::steady_clock::now();
      retain_subgraph(root_key);
      timing_.reuse_prepare_us=elapsed_us(begin);
    }
    last_root_ply_=real.ply();
    root_ = get_node(root_key, us);
    root_->legal_moves = root_moves_;
    root_->legal_moves_initialized = true;
    if (eval_.network_v2() && root_->retained_prediction) {
      root_->has_network_U=true;
      root_->has_policy_prediction=true;
      root_->retained_prediction=false;
      ++timing_.reused_predictions;
    } else if (eval_.network_v2()) {
      const auto tensor_begin = std::chrono::steady_clock::now();
      auto input = build_network_input_v2(root_obs_, root_belief_, rules_.spec());
      timing_.tensor_us += elapsed_us(tensor_begin);
      auto nn_begin = std::chrono::steady_clock::now();
      auto predictions = predict_graph_batch({input});
      const int64_t root_nn_us = eval_.cross_request_batching_active()
          ? elapsed_us(nn_begin) : eval_.last_us();
      root_->network_U = predictions[0].value;
      root_->has_network_U = true;
      store_policy(root_, std::move(predictions[0].policy_logits), &input, predictions[0].compact_geometry);
      if (cfg_.graph_eager_policy_cache) initialize_legal_policy(root_);
      nn_us_ += root_nn_us;
      timing_.nn_us += root_nn_us;
      ++timing_.nn_batch_calls[1];
      timing_.nn_batch_us[1] += root_nn_us;
      ++nn_evals_;
      ++timing_.batches;
    }
    const int worlds = std::max(1, cfg_.worlds);
    const int sims = std::max(1, cfg_.sims);
    const int depth_limit = std::max(1, cfg_.graph_depth);
    const int check_extension_limit = std::max(0, cfg_.graph_check_extensions);
    const int depth_cap = depth_limit + check_extension_limit;
    const int total_sims = ui_continuous_ ? 2000000000 : worlds * sims;
    const int batch_rounds = std::max(1, cfg_.batch_rounds);
    const TrueState replay_template =
        instantiate_strict(rules_, sampler.sample(0), root_obs_);
    if (!(build_observation(replay_template, us) == root_obs_))
      throw std::runtime_error(
          "graph-chance: strict replay did not reconstruct root information set");
    GraphPreparePool prepare_pool;
    init_clock.stop();
    struct FeedbackBatch {
      std::vector<PendingGraphLeaf> leaves;
      std::vector<NetworkInputV2> inputs;
      std::vector<size_t> indices;
      std::future<std::pair<std::vector<OnnxEvaluator::JointPrediction>,int64_t>> result;
    };
    std::optional<FeedbackBatch> feedback;
    auto complete_feedback = [&](bool wait) {
      if (!feedback) return;
      ++timing_.feedback_polls;
      if (!wait && feedback->result.wait_for(std::chrono::seconds(0)) != std::future_status::ready)
        return;
      const auto waiting = std::chrono::steady_clock::now();
      auto completed = feedback->result.get();
      timing_.feedback_wait_us += elapsed_us(waiting);
      if (!wait) ++timing_.feedback_early;
      if (completed.first.size() != feedback->inputs.size())
        throw std::runtime_error("feedback output count mismatch");
      for (size_t i=0;i<completed.first.size();++i) {
        auto& prediction=completed.first[i];
        auto& item=feedback->leaves[feedback->indices[i]];
        item.value=prediction.value;
        item.leaf->network_U=prediction.value;
        item.leaf->has_network_U=true;
        store_policy(item.leaf,std::move(prediction.policy_logits),&feedback->inputs[i],prediction.compact_geometry);
      }
      nn_evals_ += static_cast<int>(feedback->inputs.size());
      nn_us_ += completed.second;
      timing_.nn_us += completed.second;
      ++timing_.nn_batch_calls[feedback->inputs.size()];
      timing_.nn_batch_us[feedback->inputs.size()] += completed.second;
      ++timing_.batches;
      for (auto& leaf:feedback->leaves) finish_leaf(leaf);
      timing_.simulations += feedback->leaves.size();
      invalidate_recursive_q(q_invalidation_roots_);
      q_invalidation_roots_.clear();
      feedback.reset();
    };
    if (cfg_.graph_feedback_pipeline &&
        (!eval_.network_v2() || !eval_.cross_request_batching_active() ||
         cfg_.graph_coalesce_evaluations || cfg_.graph_eager_policy_cache))
      throw std::invalid_argument("feedback pipeline needs joint service and default coalescing/eager flags");

    for (int batch_start = 0; batch_start < total_sims;
         batch_start += batch_rounds) {
      if(ui_stop() && timing_.simulations>0)break;
      if(ui_update_due()) {complete_feedback(true);ui_emit();}
      if (timing_.simulations > 0 &&
          std::chrono::steady_clock::now() >= deadline)
        break;
      if(rv_needs_drain(deadline,batch_start,total_sims)) {
        complete_feedback(true);
        rv_boundary(deadline);
      }
      const bool rv_batch=rv_testing_;
      const int rv_batch_issued=rv_verification_.issued;
      GraphStageClock batch_clock(stage.enabled, stage.batches);
      GraphStageClock prepare_clock(stage.enabled, stage.prepare);
      std::vector<PendingGraphLeaf> pending;
      const int batch_end = std::min(total_sims, batch_start + (rv_batch ? std::min(batch_rounds,128-rv_batch_issued) : batch_rounds));
      pending.reserve(static_cast<size_t>(batch_end - batch_start));
      const size_t batch_count = static_cast<size_t>(batch_end - batch_start);
      std::vector<std::optional<PreparedGraphSample>> prepared(batch_count);
      std::unique_ptr<ConstrainedSampler> balanced_batch_sampler;
      if (cfg_.graph_stratified_world_batches) {
        const uint64_t block_key = splitmix64_const(
            key ^ 0x4752415048535452ULL ^
            (static_cast<uint64_t>(batch_start) + 1) *
                0x9E3779B97F4A7C15ULL);
        balanced_batch_sampler = std::make_unique<ConstrainedSampler>(
            rules_, root_belief_, block_key);
      }
      prepare_pool.run(batch_count, [&](size_t offset) {
        if ((timing_.simulations > 0 || offset > 0) &&
            std::chrono::steady_clock::now() >= deadline)
          return;
        const int si = batch_start + static_cast<int>(offset);
        InitialWorld world = rv_batch
            ? sampler.sample(0x5256524f4f540000ULL + uint64_t((rv_batch_issued+offset)/2))
            : balanced_batch_sampler
            ? balanced_batch_sampler->sample_balanced(offset, batch_count)
            : sampler.sample(static_cast<uint64_t>(si));
        auto replay_begin = std::chrono::steady_clock::now();
        TrueState state = replay_template;
        state.recondition_hidden_world(world);
        const int64_t replay_us = elapsed_us(replay_begin);
        prepared[offset].emplace(PreparedGraphSample{
            std::move(state), replay_us});
      });
      for (const auto& sample : prepared)
        if (sample) timing_.replay_us += sample->replay_us;
      prepare_clock.stop();
      GraphStageClock descent_clock(stage.enabled, stage.descent);

      for (size_t offset = 0; offset < batch_count; ++offset) {
        if (cfg_.graph_feedback_pipeline) complete_feedback(false);
        if ((timing_.simulations > 0 || !pending.empty()) &&
            std::chrono::steady_clock::now() >= deadline)
          break;
        if (!prepared[offset]) break;
        if(rv_batch && (rv_verification_.issued>=128 || std::chrono::steady_clock::now()>=rv_deadline_))break;
        rv_slot_=rv_batch ? rv_verification_.issued%2 : -1;
        rv_queue_pair_=rv_batch ? rv_verification_.issued/2 : -1;
        const int si = batch_start + static_cast<int>(offset);
        TrueState state = std::move(prepared[offset]->state);
        uint64_t history_digest = root_history_digest;
        GraphNode* node = root_;
        std::vector<GraphPathStep> path;
        Rng rng(splitmix64_const(key ^ 0x4752415048434841ULL ^
                                 static_cast<uint64_t>(si + 1) *
                                     0x9E3779B97F4A7C15ULL));
        bool queued = false;

        for (int depth = 0; depth < depth_cap; ++depth) {
          if (node->side != state.side_to_move())
            throw std::runtime_error("graph-chance: information-key side mismatch");

          // Selection uses this actor's cached observer policy. Its child key
          // and leaf input build their own observer belief below; chance reads
          // only the coherent world already sampled from the root posterior.

          if (state.result() != GameResult::ONGOING) {
            const int terminal_plies = static_cast<int>(path.size());
            const int root_outcome = terminal_outcome_for(us, state.result());
            queue_leaf(pending, node, std::move(path), terminal_value(state),
                       GraphLeafKind::Terminal, &state, root_outcome, terminal_plies);
            ++timing_.terminal_leaves;
            queued = true;
            break;
          }

          if (depth >= depth_limit) {
            if (!rules_.in_check(state.board(), state.side_to_move())) {
              queue_leaf(pending, node, std::move(path), 0.0f, GraphLeafKind::Evaluation, &state);
              queued = true;
              break;
            }
            ++timing_.check_extension_nodes;
          }

          if (!node->legal_moves_initialized) {
            auto legal_begin2 = std::chrono::steady_clock::now();
            node->legal_moves = gen_.generate_legal(
                state.board(), state.side_to_move(), &state.rule_context());
            timing_.legal_us += elapsed_us(legal_begin2);
            node->legal_moves_initialized = true;
            ++timing_.legal_cache_misses;
          } else {
            ++timing_.legal_cache_hits;
          }
          const std::vector<Move>& legal = node->legal_moves;
          if (legal.empty()) {
            const int root_outcome = state.side_to_move() == us ? -1 : 1;
            const int terminal_plies = static_cast<int>(path.size());
            queue_leaf(pending, node, std::move(path), -1.0f, GraphLeafKind::Terminal, &state,
                       root_outcome, terminal_plies);
            ++timing_.terminal_leaves;
            queued = true;
            break;
          }

          GraphEdge* edge = nullptr;
          bool fresh_action = false;
          std::vector<const Move*> unvisited;
          auto selection_begin = std::chrono::steady_clock::now();
          if (!eval_.network_v2()) {
            for (const Move& m : legal) {
              auto it = node->edges.find(move_key(m));
              if (it == node->edges.end()) {
                unvisited.push_back(&m);
              } else {
                ++timing_.edge_hits;
                if (!edge) edge = &it->second;
              }
            }
          }
          if (eval_.network_v2()) {
            if (!node->has_policy_prediction)
              throw std::runtime_error("graph-chance: selection before policy evaluation");
            initialize_legal_policy(node);
            if (!node->policy_edges_initialized) {
              node->policy_edges.reserve(legal.size());
              for (size_t i = 0; i < legal.size(); ++i) {
                auto inserted = node->edges.try_emplace(move_key(legal[i]), node->edges.get_allocator().resource());
                auto& candidate = inserted.first->second;
                candidate.move = legal[i];
                candidate.prior = node->legal_policy[i];
                if (inserted.second) ++timing_.edge_creates;
                node->policy_edges.push_back(&candidate);
              }
              node->policy_edges_initialized = true;
            }
            edge = puct_descend(*node, legal);
            if(depth==0 && rv_slot_>=0) {
              const size_t action=rv_slot_?rv_pair_->incumbent:rv_pair_->candidate;
              edge=&node->edges.at(move_key(root_moves_.at(action)));
            }
            if (!edge) throw std::runtime_error("graph-chance: missing legal policy edge");
            fresh_action = edge->N + edge->virtual_N == 0;
          } else if (!unvisited.empty()) {
            const Move& m = *unvisited[rng.below(unvisited.size())];
            auto inserted = node->edges.try_emplace(move_key(m), node->edges.get_allocator().resource());
            edge = &inserted.first->second;
            edge->move = m;
            edge->prior = 1.0 / static_cast<double>(legal.size());
            ++timing_.edge_creates;
            fresh_action = true;
          } else {
            edge = puct_descend(*node, legal);
            if (!edge) {
              timing_.selection_us += elapsed_us(selection_begin);
              queue_leaf(pending, node, std::move(path), -1.0f, GraphLeafKind::Fallback, &state);
              queued = true;
              break;
            }
          }
          timing_.selection_us += elapsed_us(selection_begin);

          GraphOutcomeSpec spec = sample_outcome(state, edge->move);
          bool applied;
          {
            GraphStageClock apply_clock(stage.enabled, stage.apply);
            applied = apply_outcome(state, edge->move, spec);
          }
          if (!applied) {
            queue_leaf(pending, node, std::move(path), -1.0f, GraphLeafKind::Fallback, &state);
            queued = true;
            break;
          }
          history_digest = append_public_record_digest(history_digest, state.history().back());
          uint64_t child_key;
          {
            GraphStageClock key_clock(stage.enabled, stage.key);
            child_key = cached_graph_info_key(state, state.side_to_move(), history_digest);
          }
          GraphStageClock link_clock(stage.enabled, stage.links);
          GraphNode* child = get_node(child_key, state.side_to_move());
          // The opponent's private inventory can distinguish child information
          // sets even when this actor sees the same immediate reveal result.
          const GraphOutcomeKey outcome_id =
              graph_outcome_key(spec.key, child_key);
          auto oi = edge->outcomes.find(outcome_id);
          const bool new_link = oi == edge->outcomes.end() || oi->second.child == nullptr;
          const bool fresh_outcome = new_link ||
                                     (cfg_.graph_reuse_evaluated && oi->second.N + oi->second.virtual_N == 0);
          if (oi == edge->outcomes.end()) {
            oi = edge->outcomes.emplace(outcome_id, GraphOutcome{}).first;
            ++timing_.outcome_creates;
          } else {
            ++timing_.outcome_hits;
          }
          GraphOutcome& outcome = oi->second;
          outcome.key = spec.key;
          outcome.mover_type = spec.mover_type;
          outcome.target_type = spec.target_type;
          outcome.probability = spec.probability;
          if (outcome.child && outcome.child != child)
            throw std::runtime_error("graph-chance: outcome child mismatch");
          outcome.child = child;
          if (new_link) {
            ++child->incoming_edges;
            if (child->incoming_edges > 1) ++timing_.transposition_links;
            if (std::find(child->incoming_parents.begin(),
                          child->incoming_parents.end(), node) ==
                child->incoming_parents.end())
              child->incoming_parents.push_back(node);
          }
          path.push_back({node, edge, &outcome, child});
          link_clock.stop();

          const bool check_extension_required =
              check_extension_limit > 0 && depth + 1 >= depth_limit &&
              depth + 1 < depth_cap && state.result() == GameResult::ONGOING &&
              rules_.in_check(state.board(), state.side_to_move());
          const bool transposition_stop =
              state.result() == GameResult::ONGOING &&
              can_catch_up_outcome(*child, outcome, check_extension_required);
          if (state.result() != GameResult::ONGOING || transposition_stop ||
              (eval_.network_v2() && !child->has_policy_prediction) ||
              fresh_action || fresh_outcome || depth + 1 >= depth_cap) {
            float v = 0.0f;
            if (state.result() != GameResult::ONGOING) {
              v = terminal_value(state);
              ++timing_.terminal_leaves;
            } else if (transposition_stop) {
              v = static_cast<float>(cfg_.graph_recursive_q
                                         ? recursive_node_value(child)
                                         : child->Q());
              ++timing_.transposition_stops;
            } else {
              queue_leaf(pending, child, std::move(path), 0.0f, GraphLeafKind::Evaluation, &state);
              queued = true;
              break;
            }
            std::optional<int> sampled_terminal;
            if (state.result() != GameResult::ONGOING)
              sampled_terminal = terminal_outcome_for(us, state.result());
            const int terminal_plies = static_cast<int>(path.size());
            queue_leaf(pending, child, std::move(path), v,
                       transposition_stop ? GraphLeafKind::Transposition : GraphLeafKind::Terminal, &state,
                       sampled_terminal, terminal_plies);
            queued = true;
            break;
          }
          node = child;
        }
        if (!queued) {
          queue_leaf(pending, node, std::move(path), -1.0f, GraphLeafKind::Fallback, &state);
          ++timing_.terminal_leaves;
        }
        if (cfg_.graph_feedback_pipeline)
          timing_.feedback_peak_pending = std::max(timing_.feedback_peak_pending,
              static_cast<uint64_t>(pending.size() + (feedback ? feedback->leaves.size() : 0)));
      }

      descent_clock.stop();
      if (cfg_.graph_feedback_pipeline) {
        complete_feedback(true);
        FeedbackBatch next;
        for(size_t i=0;i<pending.size();++i) {
          if(pending[i].needs_eval) {
            next.indices.push_back(i);
            next.inputs.push_back(pending[i].joint_input);
          }
        }
        if(next.inputs.empty()) {
          for(auto& item:pending)finish_leaf(item);
          timing_.simulations += pending.size();
          invalidate_recursive_q(q_invalidation_roots_);
          q_invalidation_roots_.clear();
        } else {
          next.leaves=std::move(pending);
          auto batch_inputs=next.inputs;
          next.result=std::async(std::launch::async,[this,batch_inputs=std::move(batch_inputs)]() {
            auto start=std::chrono::steady_clock::now();
            auto predictions=predict_graph_batch(batch_inputs);
            return std::make_pair(std::move(predictions),elapsed_us(start));
          });
          ++timing_.feedback_submissions;
          timing_.feedback_peak_pending=std::max(timing_.feedback_peak_pending,
              static_cast<uint64_t>(next.leaves.size()));
          feedback.emplace(std::move(next));
        }
        continue;
      }
      GraphStageClock network_clock(stage.enabled, stage.network);
      std::vector<ValueInput> inputs;
      std::vector<NetworkInputV2> joint_inputs;
      std::vector<size_t> input_indices;
      for (size_t i = 0; i < pending.size(); ++i) {
        if (!pending[i].needs_eval) continue;
        if (eval_.network_v2()) joint_inputs.push_back(pending[i].joint_input);
        else inputs.push_back(pending[i].input);
        input_indices.push_back(i);
      }
      if (!input_indices.empty()) {
        JointBatchGroups groups;
        if ((cfg_.graph_nn_diagnostics || cfg_.graph_coalesce_evaluations) && eval_.network_v2()) {
          const auto diagnostic_begin = std::chrono::steady_clock::now();
          groups = group_joint_inputs(joint_inputs);
          std::unordered_set<GraphNode*> unique_nodes;
          for (size_t i : input_indices) {
            unique_nodes.insert(pending[i].leaf);
          }
          timing_.nn_requested_rows += input_indices.size();
          timing_.nn_unique_rows += groups.unique_indices.size();
          timing_.nn_duplicate_rows += input_indices.size() - groups.unique_indices.size();
          timing_.nn_same_node_duplicates += input_indices.size() - unique_nodes.size();
          timing_.nn_diagnostic_us += elapsed_us(diagnostic_begin);
        }
        auto nn_begin = std::chrono::steady_clock::now();
        std::vector<float> values;
        if (eval_.network_v2()) {
          if (cfg_.graph_coalesce_evaluations) {
            std::vector<NetworkInputV2> unique;
            unique.reserve(groups.unique_indices.size());
            for (size_t i : groups.unique_indices) unique.push_back(joint_inputs[i]);
            auto joint = predict_graph_batch(unique);
            if (joint.size() != unique.size()) throw std::runtime_error("coalesced NN output count mismatch");
            for (size_t i = 0; i < input_indices.size(); ++i) {
              const auto& prediction = joint[groups.owner[i]];
              values.push_back(prediction.value);
              store_policy(pending[input_indices[i]].leaf, prediction.policy_logits, &joint_inputs[i], prediction.compact_geometry);
            }
            timing_.nn_coalesced_rows += joint_inputs.size() - unique.size();
            joint_inputs = std::move(unique);
          } else {
            auto joint = predict_graph_batch(joint_inputs);
            for (size_t i = 0; i < joint.size(); ++i) {
              values.push_back(joint[i].value);
              store_policy(pending[input_indices[i]].leaf, std::move(joint[i].policy_logits), &joint_inputs[i], joint[i].compact_geometry);
            }
          }
        } else values = eval_.PredictBatch(inputs);
        const int64_t evaluator_us = eval_.cross_request_batching_active()
            ? 0 : eval_.last_us();
        const int64_t batch_us = evaluator_us ? evaluator_us
                                              : elapsed_us(nn_begin);
        timing_.nn_us += batch_us;
        const size_t batch_rows = eval_.network_v2()
                                      ? joint_inputs.size()
                                      : inputs.size();
        if (batch_rows < timing_.nn_batch_calls.size()) {
          ++timing_.nn_batch_calls[batch_rows];
          timing_.nn_batch_us[batch_rows] += batch_us;
        }
        nn_us_ += batch_us;
        nn_evals_ += static_cast<int>(batch_rows);
        ++timing_.batches;
        if (values.size() != input_indices.size())
          throw std::runtime_error("graph-chance: value batch size mismatch");
        for (size_t i = 0; i < input_indices.size(); ++i) {
          pending[input_indices[i]].value = values[i];
          GraphNode* leaf = pending[input_indices[i]].leaf;
          leaf->network_U = values[i];
          leaf->has_network_U = true;
        }
        // Complete all assignments first: repeated leaf pointers must retain
        // the last prediction, exactly as the original full-buffer path did.
        if (eval_.network_v2() && cfg_.graph_eager_policy_cache) {
          for (size_t i : input_indices) {
            GraphNode* leaf = pending[i].leaf;
            if (!leaf->legal_policy_initialized) initialize_legal_policy(leaf);
          }
        }
      }
      network_clock.stop();
      GraphStageClock backup_clock(stage.enabled, stage.backup);
      for (auto& leaf : pending) finish_leaf(leaf);
      invalidate_recursive_q(q_invalidation_roots_);
      q_invalidation_roots_.clear();
      timing_.simulations += pending.size();
      backup_clock.stop();
    }

    complete_feedback(true);
    ui_emit(true);
    rv_slot_=rv_queue_pair_=-1;
    rv_finalize();
    {
      GraphStageClock contract_clock(stage.enabled, stage.contracts);
      if (cfg_.graph_contract_checks) validate_graph_contracts();
    }
    GraphStageClock result_clock(stage.enabled, stage.results);
    std::vector<ActionStat> stats;
    QMemo& q_memo = q_memo_;
    QStack& q_stack = q_stack_;
    if (cfg_.graph_recursive_q) {
      begin_recursive_q_workspace(nodes_.size());
      ++timing_.recursive_q_calls;
    }
    auto root_q_begin = std::chrono::steady_clock::now();
    for (const Move& m : root_moves_) {
      auto it = root_->edges.find(move_key(m));
      if (it == root_->edges.end() || it->second.N == 0) continue;
      const GraphEdge& edge = it->second;
      const double mean = cfg_.graph_recursive_q
                              ? recursive_edge_q(edge, root_->side, q_memo,
                                                 q_stack)
                              : edge.Q();
      ActionStat stat{m, edge.N, mean, 0.0, mean};
      stat.sampled_terminals = edge.sampled_terminals;
      stat.opponent_reply_samples = edge.opponent_reply_samples;
      stat.opponent_replies.reserve(edge.opponent_replies.size());
      for (const auto& reply : edge.opponent_replies)
        stat.opponent_replies.push_back(reply.second);
      std::sort(stat.opponent_replies.begin(), stat.opponent_replies.end(),
                [](const OpponentReplyStat& a, const OpponentReplyStat& b) {
                  if (a.samples != b.samples) return a.samples > b.samples;
                  return move_key(a.move) < move_key(b.move);
                });
      stats.push_back(std::move(stat));
    }
    if (cfg_.graph_recursive_q)
      timing_.recursive_q_us += elapsed_us(root_q_begin);
    for (const auto& entry : nodes_)
      timing_.legal_policy_capacity_bytes += entry.second->legal_policy.capacity() * sizeof(double);
    return stats;
  }

  int64_t nn_us() const { return nn_us_; }
  int nn_evals() const { return nn_evals_; }
  const std::optional<Move>& recent_override() const { return rv_override_; }
  const GraphTimingStats& timing() const { return timing_; }

#ifdef JIEQI_GRAPH_UNIT_TESTS
  void run_unit_tests();
#endif

 private:
#include "impl.inc"
#include "analysis_stream.inc"

  void retain_subgraph(uint64_t root_key) {
    auto found=nodes_.find(root_key);
    if(found==nodes_.end())throw std::logic_error("reuse root disappeared");
    std::unordered_set<GraphNode*> keep;
    std::vector<GraphNode*> stack{found->second.get()};
    timing_.reused_root_visits_discarded=found->second->N;
    while(!stack.empty()) {
      GraphNode* node=stack.back();stack.pop_back();
      if(!keep.insert(node).second)continue;
      for(auto& action:node->edges)
        for(auto& branch:action.second.outcomes)
          if(branch.second.child)stack.push_back(branch.second.child);
    }
    for(auto it=nodes_.begin();it!=nodes_.end();) {
      if(!keep.count(it->second.get()))it=nodes_.erase(it);
      else ++it;
    }
    information_cache_.clear();
    for(auto& entry:nodes_) {
      GraphNode& node=*entry.second;
      if(node.virtual_N || node.virtual_W)throw std::logic_error("retained graph has pending work");
      node.retained_prediction=node.has_policy_prediction || node.retained_prediction;
      node.has_network_U=false;
      node.has_policy_prediction=false;
      node.N=node.direct_visits=0;node.W=0;
      node.incoming_edges=0;node.incoming_parents.clear();
      node.recursive_q_cache_valid=false;
      node.recursive_q_invalidation_epoch=0;
      for(auto& action:node.edges) {
        auto& edge=action.second;
        if(edge.virtual_N || edge.virtual_W)throw std::logic_error("retained edge has pending work");
        edge.N=0;edge.W=0;
        edge.sampled_terminals={};edge.opponent_reply_samples=0;edge.opponent_replies.clear();
        for(auto& branch:edge.outcomes) {
          auto& outcome=branch.second;
          if(outcome.virtual_N || outcome.virtual_W)throw std::logic_error("retained outcome has pending work");
          outcome.N=0;outcome.W=0;
        }
      }
      timing_.policy_logits_live_bytes += stored_policy_bytes(node);
    }
    for(auto& entry:nodes_)
      for(auto& action:entry.second->edges)
        for(auto& branch:action.second.outcomes) {
          auto* child=branch.second.child;
          if(!child)continue;
          ++child->incoming_edges;
          if(std::find(child->incoming_parents.begin(),child->incoming_parents.end(),entry.second.get())==child->incoming_parents.end())
            child->incoming_parents.push_back(entry.second.get());
        }
    timing_.policy_logits_peak_bytes=timing_.policy_logits_live_bytes;
    timing_.reused_nodes=nodes_.size();
    ++reuse_rounds_;
  }

  std::vector<OnnxEvaluator::JointPrediction> predict_graph_batch(
      const std::vector<NetworkInputV2>& inputs) {
    return eval_.gpu_policy_gather_active() ? eval_.PredictJointCompactBatch(inputs)
                                          : eval_.PredictJointBatch(inputs);
  }

  static size_t stored_policy_bytes(const GraphNode& node) {
    return node.policy_logits.capacity()*sizeof(float)+
        (node.policy_source_offsets ? sizeof(std::array<int16_t,90>) : 0);
  }

  void store_policy(GraphNode* node, std::vector<float> logits, const NetworkInputV2* input=nullptr,
                    bool compact_input=false) {
    timing_.policy_logits_live_bytes -= stored_policy_bytes(*node);
    node->compact_policy = cfg_.graph_compact_policy || cfg_.graph_observer_policy || compact_input;
    if (cfg_.graph_observer_policy) {
      auto packed=network_v2_pack_observer_policy(logits,input ? input->board.data() : nullptr,compact_input);
      node->policy_logits=std::move(packed.logits);
      node->policy_source_offsets=std::make_unique<std::array<int16_t,90>>(packed.source_offsets);
    } else {
      node->policy_source_offsets.reset();
      node->policy_logits = node->compact_policy && !compact_input ? network_v2_pack_policy(logits) : std::move(logits);
    }
    node->has_policy_prediction = true;
    timing_.policy_logits_live_bytes += stored_policy_bytes(*node);
    timing_.policy_logits_peak_bytes = std::max(timing_.policy_logits_peak_bytes,
                                               timing_.policy_logits_live_bytes);
  }

  void initialize_legal_policy(GraphNode* node) {
    if (node->legal_policy_initialized) {
      ++timing_.policy_cache_hits;
      return;
    }
    if (!node->has_policy_prediction || !node->legal_moves_initialized)
      throw std::runtime_error("graph-chance: policy cache prerequisites missing");
    const double temperature = node == root_ && cfg_.graph_root_policy_temperature > 0.0
        ? cfg_.graph_root_policy_temperature : cfg_.graph_policy_temperature;
    // Eager construction can discover a no-legal-move leaf before the next
    // descent. Preserve its NN value until normal rule handling assigns the
    // terminal value; there is no softmax distribution for an empty action set.
    if (node->legal_moves.empty()) node->legal_policy.clear();
    else node->legal_policy = node->policy_source_offsets
        ? network_v2_observer_legal_policy(node->policy_logits,*node->policy_source_offsets,
            node->legal_moves,node->side,temperature,cfg_.graph_policy_uniform_mix)
        : node->compact_policy
        ? network_v2_compact_legal_policy(node->policy_logits, node->legal_moves,
            node->side, temperature, cfg_.graph_policy_uniform_mix)
        : network_v2_legal_policy(node->policy_logits, node->legal_moves,
            node->side, temperature, cfg_.graph_policy_uniform_mix);
    if (node->legal_policy.size() != node->legal_moves.size())
      throw std::runtime_error("graph-chance: cached policy size mismatch");
    node->legal_policy_initialized = true;
    if (node == root_) {
      timing_.root_legal_moves = node->legal_policy.size();
      timing_.root_prior_entropy = timing_.root_prior_max = 0.0;
      for (double p : node->legal_policy) {
        timing_.root_prior_max = std::max(timing_.root_prior_max, p);
        if (p > 0.0) timing_.root_prior_entropy -= p * std::log(p);
      }
    }
    ++timing_.policy_cache_misses;
    if (cfg_.graph_release_policy_logits || cfg_.graph_eager_policy_cache) {
      const size_t bytes = stored_policy_bytes(*node);
      timing_.policy_logits_live_bytes -= bytes;
      timing_.policy_logits_released_bytes += bytes;
      ++timing_.policy_logits_releases;
      std::vector<float>().swap(node->policy_logits);
      node->policy_source_offsets.reset();
    }
  }

  void finish_leaf(PendingGraphLeaf& leaf) {
    if (leaf.retained_evaluation) {
      // Activate saved NN knowledge only at this run's normal feedback point.
      // Its chance sample and path still receive their own completed visit.
      leaf.leaf->has_network_U=true;
      leaf.leaf->has_policy_prediction=true;
      leaf.leaf->retained_prediction=false;
      ++timing_.reused_predictions;
    }
    if (!leaf.path.empty()) {
      GraphEdge* root_edge = leaf.path.front().edge;
      if (leaf.path.size() >= 2) {
        const Move& reply_move = leaf.path[1].edge->move;
        ++root_edge->opponent_reply_samples;
        auto& reply = root_edge->opponent_replies[move_key(reply_move)];
        reply.move = reply_move;
        ++reply.samples;
        if (leaf.sampled_terminal_root_outcome)
          add_observed_terminal(reply.terminal,
                                *leaf.sampled_terminal_root_outcome,
                                leaf.sampled_terminal_plies);
      }
      if (leaf.sampled_terminal_root_outcome)
        add_observed_terminal(root_edge->sampled_terminals,
                              *leaf.sampled_terminal_root_outcome,
                              leaf.sampled_terminal_plies);
    }
    release_virtual(leaf.leaf, leaf.path);
    const bool count_leaf_visit = leaf.kind != GraphLeafKind::Transposition;
    backup(leaf.leaf, leaf.path, leaf.value, count_leaf_visit);
    rv_finish_verification_leaf(leaf);
    if (count_leaf_visit) ++timing_.node_visit_leaves;
    else ++timing_.transposition_reused_leaves;
    if (cfg_.graph_recursive_q) {
      // A catch-up only changes incoming edge/outcome visits and ancestors.
      // The shared child got no additional search and its Q remains valid.
      GraphNode* changed = count_leaf_visit ? leaf.leaf : leaf.path.back().parent;
      q_invalidation_roots_.push_back(changed);
    }
  }

  void reserve_virtual(GraphNode* leaf,
                       const std::vector<GraphPathStep>& path) {
    if (path.empty()) {
      ++leaf->virtual_N;
      leaf->virtual_W += cfg_.graph_virtual_loss;
      return;
    }
    for (const GraphPathStep& step : path) {
      ++step.parent->virtual_N;
      step.parent->virtual_W += cfg_.graph_virtual_loss;
      ++step.edge->virtual_N;
      step.edge->virtual_W += cfg_.graph_virtual_loss;
      ++step.outcome->virtual_N;
      step.outcome->virtual_W += cfg_.graph_virtual_loss;
      ++step.child->virtual_N;
      step.child->virtual_W += cfg_.graph_virtual_loss;
    }
  }

  void release_virtual(GraphNode* leaf,
                       const std::vector<GraphPathStep>& path) {
    if (path.empty()) {
      --leaf->virtual_N;
      leaf->virtual_W -= cfg_.graph_virtual_loss;
      return;
    }
    for (const GraphPathStep& step : path) {
      --step.parent->virtual_N;
      step.parent->virtual_W -= cfg_.graph_virtual_loss;
      --step.edge->virtual_N;
      step.edge->virtual_W -= cfg_.graph_virtual_loss;
      --step.outcome->virtual_N;
      step.outcome->virtual_W -= cfg_.graph_virtual_loss;
      --step.child->virtual_N;
      step.child->virtual_W -= cfg_.graph_virtual_loss;
    }
  }

  void invalidate_recursive_q(GraphNode* changed) {
    q_invalidation_roots_.clear();
    if (changed) q_invalidation_roots_.push_back(changed);
    invalidate_recursive_q(q_invalidation_roots_);
    q_invalidation_roots_.clear();
  }

  void invalidate_recursive_q(const std::vector<GraphNode*>& changed) {
    if (!cfg_.graph_recursive_q || changed.empty()) return;
    const auto begin = std::chrono::steady_clock::now();
    if (++q_invalidation_epoch_ == 0) {
      q_invalidation_epoch_ = 1;
      for (auto& item : nodes_)
        item.second->recursive_q_invalidation_epoch = 0;
    }
    q_invalidation_stack_.clear();
    q_invalidation_stack_.insert(q_invalidation_stack_.end(),
                                 changed.begin(), changed.end());
    while (!q_invalidation_stack_.empty()) {
      GraphNode* node = q_invalidation_stack_.back();
      q_invalidation_stack_.pop_back();
      if (!node || node->recursive_q_invalidation_epoch ==
                       q_invalidation_epoch_)
        continue;
      node->recursive_q_invalidation_epoch = q_invalidation_epoch_;
      node->recursive_q_cache_valid = false;
      ++timing_.recursive_q_invalidated_nodes;
      q_invalidation_stack_.insert(q_invalidation_stack_.end(),
                                   node->incoming_parents.begin(),
                                   node->incoming_parents.end());
    }
    timing_.recursive_q_invalidation_us += elapsed_us(begin);
  }

  void queue_leaf(std::vector<PendingGraphLeaf>& pending, GraphNode* leaf,
                  std::vector<GraphPathStep>&& path, float value,
                  GraphLeafKind kind, const TrueState* state,
                  std::optional<int> sampled_terminal_root_outcome = std::nullopt,
                  int sampled_terminal_plies = 0) {
    GraphStageClock queue_clock(timing_.stages.enabled, timing_.stages.queue);
    PendingGraphLeaf item;
    item.leaf = leaf;
    item.rv_slot=rv_slot_;item.rv_pair=rv_queue_pair_;
    if(rv_slot_>=0) {
      if(!state)throw std::logic_error("verification missing coherent sampled state");
      item.rv_world_hash=rv_world_hash(state->truth());
      ++rv_verification_.issued;
    }
    item.path = std::move(path);
    item.value = value;
    item.kind = kind;
    bool needs_eval = kind == GraphLeafKind::Evaluation;
    item.needs_eval = needs_eval;
    item.sampled_terminal_root_outcome = sampled_terminal_root_outcome;
    item.sampled_terminal_plies = sampled_terminal_plies;
    if (eval_.network_v2() && needs_eval && leaf->has_policy_prediction) {
      if (!leaf->has_network_U)
        throw std::runtime_error("graph-chance: cached policy without network value");
      item.value = static_cast<float>(leaf->network_U);
      item.needs_eval = needs_eval = false;
      value = item.value;
    }
    if (kind == GraphLeafKind::Terminal) {
      const bool q_changed = !leaf->terminal_U || *leaf->terminal_U != value;
      leaf->terminal_U = value;
      if (q_changed) invalidate_recursive_q(leaf);
    }
    if (needs_eval && leaf->retained_prediction) {
      item.value=static_cast<float>(leaf->network_U);
      item.retained_evaluation=true;
      item.needs_eval=needs_eval=false;
    }
    if (needs_eval) {
      if (!state) throw std::runtime_error("graph-chance: missing leaf state");
      if (eval_.network_v2() && cfg_.graph_eager_policy_cache && !leaf->legal_moves_initialized) {
          auto legal_begin = std::chrono::steady_clock::now();
          leaf->legal_moves = gen_.generate_legal(state->board(), state->side_to_move(),
                                                 &state->rule_context());
          leaf->legal_moves_initialized = true;
          timing_.legal_us += elapsed_us(legal_begin);
          ++timing_.legal_cache_misses;
      }
      auto tensor_begin = std::chrono::steady_clock::now();
      if (eval_.network_v2()) {
        if (cfg_.graph_reuse_leaf_material && leaf_material_ && leaf_material_->key==leaf->key) {
          item.joint_input = build_network_input_v2(leaf_material_->observation,leaf_material_->belief,rules_.spec());
          leaf_material_.reset();
          ++timing_.leaf_material_hits;
        } else {
          auto observation = build_observation(*state, state->side_to_move());
          item.joint_input = build_network_input_v2(
              observation, build_belief(rules_, observation), rules_.spec());
          ++timing_.leaf_material_misses;
        }
      } else {
      item.input = build_value_input(*state, state->side_to_move());
      // The graph stores information-set nodes. Hidden identities in the
      // concrete rollout must not enter the value-network input.
      for (int sq = 0; sq < VN_SQ; ++sq) {
        if (item.input[14 * VN_SQ + sq] == 0.0f) continue;
        for (int ch = 0; ch < 14; ++ch) item.input[ch * VN_SQ + sq] = 0.0f;
      }
      }
      timing_.tensor_us += elapsed_us(tensor_begin);
    }
    ++timing_.leaves;
    reserve_virtual(leaf, item.path);
    if (cfg_.graph_immediate_backup && !item.needs_eval && !item.retained_evaluation) {
      finish_leaf(item);
      invalidate_recursive_q(q_invalidation_roots_);
      q_invalidation_roots_.clear();
      ++timing_.immediate_backups;
      ++timing_.simulations;
    } else pending.push_back(std::move(item));
  }

  GraphNode* get_node(uint64_t key, Player side) {
    auto it = nodes_.find(key);
    if (it != nodes_.end()) {
      if (it->second->side != side)
        throw std::runtime_error("graph-chance: key collision or side mismatch");
      ++timing_.node_hits;
      return it->second.get();
    }
    GraphNodeOwner node;
    if (cfg_.graph_arena) {
      auto* resource = graph_resource();
      void* memory = resource->allocate(sizeof(GraphNode), alignof(GraphNode));
      try { node = GraphNodeOwner(std::construct_at(static_cast<GraphNode*>(memory),resource),
                                  GraphNodeDelete{resource}); }
      catch (...) { resource->deallocate(memory,sizeof(GraphNode),alignof(GraphNode)); throw; }
    } else node = GraphNodeOwner(new GraphNode());
    node->key = key;
    node->side = side;
    GraphNode* out = node.get();
    nodes_.emplace(key, std::move(node));
    ++timing_.node_creates;
    return out;
  }

  uint64_t cached_graph_info_key(const TrueState& state, Player viewer,
                                uint64_t history_digest) {
    auto begin = std::chrono::steady_clock::now();
    const Observation summary = build_observation_summary(state, viewer);
    const ObserverCacheKey lookup = observer_cache_key(
        summary, history_digest, state.history().size(), state.private_captures(viewer));
    timing_.info_us += elapsed_us(begin);
    begin = std::chrono::steady_clock::now();
    const auto found = information_cache_.find(lookup);
    if (found != information_cache_.end()) {
      ++timing_.information_cache_hits;
      timing_.key_us += elapsed_us(begin);
      return found->second;
    }
    timing_.key_us += elapsed_us(begin);
    begin = std::chrono::steady_clock::now();
    Observation observation = build_observation(state, viewer);
    BeliefState belief = build_belief(rules_, observation);
    timing_.info_us += elapsed_us(begin);
    begin = std::chrono::steady_clock::now();
    const uint64_t exact_key = cfg_.graph_history_text_cache
        ? hash_combine(observation_key_hash(observation,root_history_text_,root_obs_.public_history.size()),belief_key(belief))
        : graph_info_key(observation, belief);
    information_cache_.emplace(lookup, exact_key);
    ++timing_.information_cache_misses;
    timing_.key_us += elapsed_us(begin);
    if (cfg_.graph_reuse_leaf_material)
      leaf_material_.emplace(LeafMaterial{exact_key,std::move(observation),std::move(belief)});
    return exact_key;
  }

  double fallback_node_q(const GraphNode& node) const {
    if (node.terminal_U) return *node.terminal_U;
    return node.N ? node.W / node.N : (node.has_network_U ? node.network_U : 0.0);
  }

  void begin_recursive_q_workspace(size_t capacity_hint) {
    q_memo_.clear();
    q_stack_.clear();
    // reserve() with a smaller hint may shrink and reallocate the buckets.
    // Retain high-water capacity; the pool recycles cleared map/set entries.
    if (capacity_hint > q_memo_.bucket_count() * q_memo_.max_load_factor())
      q_memo_.reserve(capacity_hint);
    if (capacity_hint > q_stack_.bucket_count() * q_stack_.max_load_factor())
      q_stack_.reserve(capacity_hint);
  }

  // Lazily refresh a node from its local posterior policy. The denominator is
  // the local edge-visit total, not shared child N: transpositions may make a
  // child much more visited than the edge that reaches it.
  double recursive_node_q(GraphNode* node, QMemo& memo, QStack& stack) {
    if (node->terminal_U) return *node->terminal_U;
    // Between workspace reset and return no search mutation/invalidation
    // occurs. A completed memo entry is the same value as the persistent
    // cache, so a valid off-stack node can bypass the memo hash lookup.
    // On-stack nodes retain the exact original memo/cycle fallback order.
    if (cfg_.graph_fast_q_cache && node->recursive_q_cache_valid &&
        (stack.empty() || stack.find(node) == stack.end())) {
      ++timing_.recursive_q_cache_hits;
      return node->recursive_q_cache;
    }
    auto found = memo.find(node);
    if (found != memo.end()) return found->second;
    // A persistent cache hit needs neither a stack allocation nor a memo
    // allocation. Nodes already on this recursion stack still use the same
    // cycle fallback as before.
    if (node->recursive_q_cache_valid && stack.find(node) == stack.end()) {
      ++timing_.recursive_q_cache_hits;
      return node->recursive_q_cache;
    }
    if (!stack.insert(node).second) return fallback_node_q(*node);
    if (node->recursive_q_cache_valid) {
      const double value = node->recursive_q_cache;
      stack.erase(node);
      memo.emplace(node, value);
      ++timing_.recursive_q_cache_hits;
      return value;
    }
    ++timing_.recursive_q_nodes;
    double weighted = 0.0;
    int local_visits = 0;
    for (const auto& kv : node->edges) {
      const GraphEdge& edge = kv.second;
      if (edge.N <= 0) continue;
      local_visits += edge.N;
      weighted += static_cast<double>(edge.N) *
                  recursive_edge_q(edge, node->side, memo, stack);
    }
    const bool has_u = node->has_network_U;
    const double denom = static_cast<double>(local_visits + (has_u ? 1 : 0));
    const double value = denom > 0.0
                             ? (weighted + (has_u ? node->network_U : 0.0)) / denom
                             : fallback_node_q(*node);
    stack.erase(node);
    node->recursive_q_cache = value;
    node->recursive_q_cache_valid = true;
    memo.emplace(node, value);
    return value;
  }

  double recursive_edge_q(const GraphEdge& edge, Player parent_side,
                          QMemo& memo, QStack& stack) {
    double weighted = 0.0;
    int observed = 0;
    for (const auto& kv : edge.outcomes) {
      const GraphOutcome& outcome = kv.second;
      if (outcome.N <= 0 || !outcome.child) continue;
      double child_q = recursive_node_q(outcome.child, memo, stack);
      if (outcome.child->side != parent_side) child_q = -child_q;
      weighted += static_cast<double>(outcome.N) * child_q;
      observed += outcome.N;
    }
    return observed > 0 ? weighted / observed : edge.Q();
  }

  double recursive_node_value(GraphNode* node) {
    begin_recursive_q_workspace(32);
    ++timing_.recursive_q_calls;
    auto begin = std::chrono::steady_clock::now();
    const double value = recursive_node_q(node, q_memo_, q_stack_);
    timing_.recursive_q_us += elapsed_us(begin);
    return value;
  }

  GraphEdge* puct_descend(GraphNode& node, const std::vector<Move>& legal) {
    GraphEdge* best = nullptr;
    double best_u = -1e30;
    int local_visits = 0;
    for (const auto& kv : node.edges)
      local_visits += kv.second.N + kv.second.virtual_N;
    const double parent_visits =
        std::sqrt(static_cast<double>(local_visits + 1));
    QMemo& q_memo = q_memo_;
    QStack& q_stack = q_stack_;
    if (cfg_.graph_recursive_q) {
      begin_recursive_q_workspace(node.edges.size() * 2 + 1);
      ++timing_.recursive_q_calls;
    }
    auto recursive_begin = std::chrono::steady_clock::now();
    double explored_policy = 0.0;
    if (cfg_.graph_fpu_reduction)
      for (const auto& kv : node.edges)
        if (kv.second.N > 0) explored_policy += kv.second.prior;
    const double fpu = cfg_.graph_fpu_reduction
        ? std::clamp((node.has_network_U ? node.network_U : node.Q()) -
                     cfg_.graph_fpu_value * std::sqrt(std::clamp(explored_policy, 0.0, 1.0)), -1.0, 1.0)
        : 0.0;
    const bool direct_edges = node.policy_edges_initialized;
    for (size_t i = 0; i < legal.size(); ++i) {
      GraphEdge* candidate = nullptr;
      if (direct_edges) {
        candidate = node.policy_edges[i];
      } else {
        auto it = node.edges.find(move_key(legal[i]));
        if (it == node.edges.end()) continue;
        candidate = &it->second;
      }
      GraphEdge& edge = *candidate;
      const int effective_n = edge.N + edge.virtual_N;
      const double actual_q = cfg_.graph_recursive_q
                                  ? recursive_edge_q(edge, node.side, q_memo,
                                                     q_stack)
                                  : edge.Q();
      const double effective_w = cfg_.graph_recursive_q
                                     ? edge.N * actual_q - edge.virtual_W
                                     : edge.W - edge.virtual_W;
      const double q = cfg_.graph_fpu_reduction && edge.N == 0
          ? (fpu - edge.virtual_W) / (1.0 + edge.virtual_N)
          : (effective_n ? effective_w / effective_n : 0.0);
      const double u = q + cfg_.c_puct * edge.prior * parent_visits /
                                   (1.0 + effective_n);
      if (!best || u > best_u) {
        best_u = u;
        best = &edge;
      }
    }
    if (cfg_.graph_recursive_q)
      timing_.recursive_q_us += elapsed_us(recursive_begin);
    return best;
  }

  std::vector<TypeChoice> choices_for(const BeliefState& belief, Player owner,
                                      Position start) const {
    const auto& slots = belief.unknown[idx(owner)];
    if (std::find(slots.begin(), slots.end(), start) == slots.end()) {
      const auto pin = belief.pins[idx(owner)].find(start.index());
      if (pin != belief.pins[idx(owner)].end())
        return {{pin->second.type, 1.0}};
      throw std::runtime_error(
          "graph-chance: hidden piece missing from observer inventory");
    }
    int total = 0;
    for (int t = 0; t < PT_COUNT; ++t) total += belief.residual[idx(owner)][t];
    if (total <= 0)
      throw std::runtime_error("graph-chance: empty hidden inventory");
    std::vector<TypeChoice> out;
    for (int t = 0; t < PT_COUNT; ++t) {
      int count = belief.residual[idx(owner)][t];
      if (count > 0)
        out.push_back({static_cast<PieceType>(t), double(count) / total});
    }
    if (out.empty())
      throw std::runtime_error("graph-chance: no type in hidden inventory");
    return out;
  }

  GraphOutcomeSpec sample_outcome(const TrueState& state,
                                  const Move& move) const {
    // The simulation's complete assignment was already drawn from the root
    // observer posterior and replayed with its private evidence. Use that
    // coherent generative state for chance outcomes. Independently overwriting
    // a piece from the actor's marginal urn breaks the shared finite deck and
    // can contradict the other observer's prior private captures.
    // Only chance sees this sampled assignment; NN inputs and action selection
    // still use the acting observer, and graph/edge statistics remain shared.
    const Piece* mover = state.board().get(move.from);
    const Piece* target = state.board().get(move.to);
    const bool mover_dark = mover && !mover->revealed;
    const bool target_dark = target && !target->revealed;
    // Capture visibility is fixed by the rule profile; the actor is always
    // the current mover, so it needs no additional actor-belief reconstruction.
    const bool target_known = target_dark && capture_target_type_visible_;

    const PieceType mover_type = mover_dark ? mover->type : PieceType::NONE;
    const PieceType target_type = target_known ? target->type : PieceType::NONE;
    const ChanceOutcomeMetadata& metadata =
        chance_outcome_metadata(mover_type, target_type);
    GraphOutcomeSpec out;
    out.mover_type = metadata.mover_type;
    out.target_type = metadata.target_type;
    // Conditional on this complete sampled world the outcome is deterministic.
    // Marginal chance weights come from simulation frequencies, not this field.
    out.probability = 1.0;
    out.key = metadata.key;
    return out;
  }

  bool apply_outcome(TrueState& state, const Move& move,
                     const GraphOutcomeSpec& spec) const {
    const Piece* mover = state.board().get(move.from);
    const Piece* target = state.board().get(move.to);
    if (!mover) return false;
    const bool mover_dark = !mover->revealed;
    const bool target_dark = target && !target->revealed;
    if ((mover_dark && spec.mover_type != mover->type) ||
        (target_dark && spec.target_type != PieceType::NONE && spec.target_type != target->type))
      throw std::runtime_error("graph-chance: outcome contradicts sampled world");
    if (!state.apply(move, /*evaluate_terminal=*/false)) return false;
    state.reevaluate_terminal();
    return true;
  }

  bool can_catch_up_outcome(const GraphNode& child, const GraphOutcome& outcome,
                            bool check_extension_required) const {
    // KataGo's edge is deterministic. Here its analogue is one outcome -> child
    // link, not the action edge aggregating several random reveal results.
    // Pending outcome reservations consume completed child support already;
    // pending child searches never count as completed supporting visits.
    return cfg_.graph_transposition_stop && !check_extension_required &&
           child.N > 0 && (child.has_network_U || child.terminal_U.has_value()) &&
           child.N > outcome.N + outcome.virtual_N;
  }

  void validate_graph_contracts() const {
    int root_visits = 0;
    for (const auto& entry : nodes_) {
      const GraphNode& node = *entry.second;
      if (!node.policy_source_offsets && !node.policy_logits.empty() &&
          node.policy_logits.size() != (node.compact_policy ? 2550 : 8100))
        throw std::runtime_error("graph contract: stored policy layout mismatch");
      if (node.legal_policy_initialized && ((!node.retained_prediction &&
          (!node.has_policy_prediction || !node.has_network_U)) || !node.legal_moves_initialized ||
          node.legal_policy.size() != node.legal_moves.size()))
        throw std::runtime_error("graph contract: cached policy state mismatch");
      int outgoing_visits = 0;
      if (node.virtual_N != 0 || node.virtual_W != 0.0)
        throw std::runtime_error("graph contract: leaked node reservation");
      for (const auto& item : node.edges) {
        const GraphEdge& edge = item.second;
        int outcome_visits = 0;
        if (edge.virtual_N != 0 || edge.virtual_W != 0.0)
          throw std::runtime_error("graph contract: leaked action reservation");
        for (const auto& branch : edge.outcomes) {
          const GraphOutcome& outcome = branch.second;
          outcome_visits += outcome.N;
          if (outcome.virtual_N != 0 || outcome.virtual_W != 0.0)
            throw std::runtime_error("graph contract: leaked outcome reservation");
          if (!outcome.child || outcome.child->N < outcome.N)
            throw std::runtime_error("graph contract: outcome visits exceed real child support");
          if (std::find(outcome.child->incoming_parents.begin(),
                        outcome.child->incoming_parents.end(), &node) ==
              outcome.child->incoming_parents.end())
            throw std::runtime_error("graph contract: missing reverse parent link");
        }
        if (edge.N != outcome_visits)
          throw std::runtime_error("graph contract: action/outcome visits mismatch");
        outgoing_visits += edge.N;
      }
      if (node.N != outgoing_visits + node.direct_visits)
        throw std::runtime_error("graph contract: node visits include unsupported catch-ups");
      if (&node == root_) root_visits = node.N;
    }
    if (root_visits != timing_.simulations ||
        timing_.node_visit_leaves + timing_.transposition_reused_leaves != timing_.simulations ||
        timing_.transposition_reused_leaves != timing_.transposition_stops)
      throw std::runtime_error("graph contract: simulation/visit accounting mismatch");
  }

  static void backup(GraphNode* leaf, const std::vector<GraphPathStep>& path,
                     float leaf_value, bool count_leaf_visit = true) {
    if (count_leaf_visit) {
      leaf->N += 1;
      leaf->direct_visits += 1;
      leaf->W += leaf_value;
    }
    double value = leaf_value;  // current node's side-to-move perspective
    for (auto it = path.rbegin(); it != path.rend(); ++it) {
      value = -value;  // decision edge changes the player perspective
      it->edge->N += 1;
      it->edge->W += value;
      it->outcome->N += 1;
      it->outcome->W += value;
      it->parent->N += 1;
      it->parent->W += value;
    }
  }

  const Rules& rules_;
  OnnxEvaluator& eval_;
  MCTSConfig cfg_;
  MoveGenerator gen_;
  const bool capture_target_type_visible_;
  Observation root_obs_;
  std::string root_history_text_;
  struct LeafMaterial { uint64_t key; Observation observation; BeliefState belief; };
  std::optional<LeafMaterial> leaf_material_;
  BeliefState root_belief_;
  std::vector<Move> root_moves_;
  // Must outlive all node/edge/outcome maps. Destruct their values normally
  // (vectors still own/finalize their storage), then release arena pages once.
  std::pmr::monotonic_buffer_resource graph_arena_;
  std::pmr::memory_resource* graph_resource() {
    return cfg_.graph_arena ? static_cast<std::pmr::memory_resource*>(&graph_arena_)
                            : std::pmr::get_default_resource();
  }
  std::pmr::unordered_map<uint64_t, GraphNodeOwner> nodes_{graph_resource()};
  std::pmr::unordered_map<ObserverCacheKey, uint64_t, ObserverCacheKeyHash> information_cache_{graph_resource()};
  // Destruction order matters: containers must release pool allocations
  // before their memory resource is destroyed. Only the search thread uses it.
  std::pmr::unsynchronized_pool_resource q_pool_;
  QMemo q_memo_{&q_pool_};
  QStack q_stack_{&q_pool_};
  std::vector<GraphNode*> q_invalidation_roots_;
  std::vector<GraphNode*> q_invalidation_stack_;
  uint64_t q_invalidation_epoch_ = 0;
  GraphNode* root_ = nullptr;
  int reuse_rounds_=0,last_root_ply_=-1;
  int64_t nn_us_ = 0;
  int nn_evals_ = 0;
  GraphTimingStats timing_;
};

#ifdef JIEQI_GRAPH_UNIT_TESTS
void GraphChanceImpl::run_unit_tests() {
  auto require = [](bool ok, const char* message) {
    if (!ok) throw std::runtime_error(std::string("graph unit test: ") + message);
  };

  GraphNode opponent;
  opponent.side = Player::BLACK;
  opponent.N = 500;
  opponent.W = 100.0;
  GraphNode same_side;
  same_side.side = Player::RED;
  same_side.N = 700;
  same_side.W = 350.0;

  GraphEdge chance_edge;
  chance_edge.N = 4;
  GraphOutcome out_a;
  out_a.N = 2;
  out_a.child = &opponent;
  GraphOutcome out_b;
  out_b.N = 2;
  out_b.child = &same_side;
  chance_edge.outcomes.emplace(graph_outcome_key(1, opponent.key), out_a);
  chance_edge.outcomes.emplace(graph_outcome_key(2, same_side.key), out_b);

  QMemo memo;
  QStack stack;
  const double edge_q = recursive_edge_q(chance_edge, Player::RED, memo, stack);
  require(std::abs(edge_q - 0.15) < 1e-12,
          "chance outcomes must be visit-weighted and perspective-correct");
  {
    GraphEdge unequal = chance_edge;
    unequal.outcomes.at(graph_outcome_key(1, opponent.key)).N = 1;
    unequal.outcomes.at(graph_outcome_key(2, same_side.key)).N = 3;
    QMemo local_memo;
    QStack local_stack;
    require(std::abs(recursive_edge_q(unequal, Player::RED, local_memo, local_stack) - 0.325) < 1e-12,
            "unequal chance weights must use local outcome visits, never shared child visit counts");
  }

  GraphNode opponent_private_alt;
  opponent_private_alt.key = 2;
  opponent_private_alt.side = Player::BLACK;
  GraphEdge split_transition;
  GraphOutcome private_a;
  private_a.child = &opponent;
  GraphOutcome private_b;
  private_b.child = &opponent_private_alt;
  split_transition.outcomes.emplace(graph_outcome_key(7, 1), private_a);
  split_transition.outcomes.emplace(graph_outcome_key(7, 2), private_b);
  require(split_transition.outcomes.size() == 2 &&
              split_transition.outcomes.at(graph_outcome_key(7, 1)).child !=
                  split_transition.outcomes.at(graph_outcome_key(7, 2)).child,
          "same reveal may lead to distinct opponent information sets");

  GraphNode parent;
  parent.side = Player::RED;
  parent.N = 999;
  parent.W = -999.0;
  parent.network_U = 0.6;
  parent.has_network_U = true;
  parent.edges.emplace(1, chance_edge);
  memo.clear();
  stack.clear();
  const double parent_q = recursive_node_q(&parent, memo, stack);
  require(std::abs(parent_q - 0.24) < 1e-12,
          "network U must contribute one regularizing visit with local edge visits");

  GraphNode q_leaf;
  q_leaf.side = Player::BLACK;
  q_leaf.network_U = 0.4;
  q_leaf.has_network_U = true;
  GraphNode q_child;
  q_child.side = Player::RED;
  q_child.network_U = 0.1;
  q_child.has_network_U = true;
  GraphNode q_parent;
  q_parent.side = Player::BLACK;
  q_parent.network_U = 0.3;
  q_parent.has_network_U = true;
  GraphNode q_other_parent;
  q_other_parent.side = Player::RED;
  q_other_parent.network_U = -0.2;
  q_other_parent.has_network_U = true;

  GraphEdge q_child_edge;
  q_child_edge.N = 2;
  GraphOutcome q_child_outcome;
  q_child_outcome.N = 2;
  q_child_outcome.child = &q_leaf;
  q_child_edge.outcomes.emplace(graph_outcome_key(1, 11), q_child_outcome);
  q_child.edges.emplace(3, std::move(q_child_edge));

  GraphEdge q_parent_edge;
  q_parent_edge.N = 3;
  GraphOutcome q_parent_outcome;
  q_parent_outcome.N = 3;
  q_parent_outcome.child = &q_child;
  q_parent_edge.outcomes.emplace(graph_outcome_key(2, 12), q_parent_outcome);
  q_parent.edges.emplace(4, std::move(q_parent_edge));

  GraphEdge q_other_edge;
  q_other_edge.N = 1;
  GraphOutcome q_other_outcome;
  q_other_outcome.N = 1;
  q_other_outcome.child = &q_leaf;
  q_other_edge.outcomes.emplace(graph_outcome_key(3, 13), q_other_outcome);
  q_other_parent.edges.emplace(5, std::move(q_other_edge));
  q_leaf.incoming_parents = {&q_child, &q_other_parent};
  q_child.incoming_parents = {&q_parent};

  QMemo q_cache_memo;
  QStack q_cache_stack;
  require(std::abs(recursive_node_q(&q_parent, q_cache_memo, q_cache_stack) -
                   0.25) < 1e-12,
          "cached recursive Q must match the exact DAG value");
  require(std::abs(recursive_node_q(&q_other_parent, q_cache_memo, q_cache_stack) +
                   0.3) < 1e-12,
          "shared child values must support multiple incoming parents");
  const uint64_t computed_before_cache_hit = timing_.recursive_q_nodes;
  const uint64_t cache_hits_before = timing_.recursive_q_cache_hits;
  QMemo repeated_memo;
  QStack repeated_stack;
  require(std::abs(recursive_node_q(&q_parent, repeated_memo, repeated_stack) -
                   0.25) < 1e-12 &&
              timing_.recursive_q_nodes == computed_before_cache_hit &&
              timing_.recursive_q_cache_hits > cache_hits_before,
          "unchanged recursive Q must be served from the persistent cache");

  q_leaf.network_U = 0.8;
  invalidate_recursive_q(&q_leaf);
  require(!q_leaf.recursive_q_cache_valid &&
              !q_child.recursive_q_cache_valid &&
              !q_parent.recursive_q_cache_valid &&
              !q_other_parent.recursive_q_cache_valid,
          "a shared descendant change must invalidate every ancestor");
  QMemo refreshed_memo;
  QStack refreshed_stack;
  require(std::abs(recursive_node_q(&q_parent, refreshed_memo, refreshed_stack) -
                   0.45) < 1e-12 &&
              std::abs(recursive_node_q(&q_other_parent, refreshed_memo,
                                        refreshed_stack) + 0.5) < 1e-12,
          "invalidated recursive Q must refresh all shared-parent values");

  GraphEdge no_outcomes;
  no_outcomes.N = 2;
  no_outcomes.W = -1.0;
  require(std::abs(recursive_edge_q(no_outcomes, Player::RED, memo, stack) +
                   0.5) < 1e-12,
          "unexpanded edge must retain its empirical Q");

  // Refreshing Q alone is idempotent: no change to U, N, or empirical sums.
  const int visits_before_refresh = q_parent.N;
  const double sum_before_refresh = q_parent.W;
  for (int refresh = 0; refresh < 8; ++refresh) {
    invalidate_recursive_q(&q_leaf);
    begin_recursive_q_workspace(16);
    require(std::abs(recursive_node_q(&q_parent, q_memo_, q_stack_) - 0.45) < 1e-12 &&
                q_parent.N == visits_before_refresh && q_parent.W == sum_before_refresh &&
                q_parent.network_U == 0.3 && q_leaf.network_U == 0.8,
            "repeated Q refresh must neither drift values nor add visits");
  }

  GraphNode reused;
  reused.side = Player::BLACK;
  reused.N = 5;
  reused.W = -2.0;
  reused.network_U = 0.2;
  reused.has_network_U = true;
  GraphNode reuse_parent;
  reuse_parent.side = Player::RED;
  reuse_parent.N = 4;
  reuse_parent.W = 1.0;
  GraphEdge& reuse_edge = reuse_parent.edges[1];
  // A frequent OTHER outcome must not prevent reusing this rare outcome.
  reuse_edge.N = 104;
  auto& reuse_outcome = reuse_edge.outcomes[graph_outcome_key(1, 1)];
  reuse_outcome.N = 4;
  reuse_outcome.child = &reused;
  reused.incoming_parents = {&reuse_parent};
  require(can_catch_up_outcome(reused, reuse_outcome, false),
          "chance catch-up must compare outcome visits, not all action visits");
  require(!can_catch_up_outcome(reused, reuse_outcome, true),
          "required check extensions must bypass catch-up");
  const std::vector<GraphPathStep> reuse_path = {
      {&reuse_parent, &reuse_edge, &reuse_outcome, &reused}};
  std::vector<PendingGraphLeaf> reuse_pending;
  queue_leaf(reuse_pending, &reused, std::vector<GraphPathStep>(reuse_path),
             0.75f, GraphLeafKind::Transposition, nullptr);
  require(reused.network_U == 0.2 && !reused.terminal_U && reused.N == 5 &&
              reuse_outcome.virtual_N == 1 &&
              !can_catch_up_outcome(reused, reuse_outcome, false),
          "queued catch-up must preserve base U and reserve the last child support");
  release_virtual(&reused, reuse_pending.front().path);
  backup(&reused, reuse_pending.front().path, reuse_pending.front().value, false);
  require(reused.N == 5 && reused.W == -2.0 && reused.network_U == 0.2 &&
              reuse_parent.N == 5 && reuse_edge.N == 105 && reuse_outcome.N == 5 &&
              !can_catch_up_outcome(reused, reuse_outcome, false) &&
              reuse_outcome.virtual_N == 0,
          "catch-up must add exactly one local link visit without visiting the shared child");
  reused.virtual_N = 100;
  require(!can_catch_up_outcome(reused, reuse_outcome, false),
          "pending child searches must not count as completed support");
  reused.virtual_N = 0;

  // A genuine simulation into the child adds a visit; it then supports exactly
  // one new catch-up through this incoming link, without changing NN U.
  backup(&reused, {}, -0.5f);
  require(reused.N == 6 && can_catch_up_outcome(reused, reuse_outcome, false),
          "new child search must provide new incoming-edge catch-up capacity");
  reused.policy_logits = {1.0f};
  std::vector<PendingGraphLeaf> terminal_pending;
  queue_leaf(terminal_pending, &reused, {}, -1.0f, GraphLeafKind::Terminal, nullptr);
  begin_recursive_q_workspace(8);
  require(reused.terminal_U == -1.0 && reused.network_U == 0.2 &&
              recursive_node_q(&reused, q_memo_, q_stack_) == -1.0,
          "terminal value must be exact and separate from the network estimate");
  release_virtual(&reused, terminal_pending.front().path);

  GraphNode multi_parent_leaf;
  multi_parent_leaf.side = Player::BLACK;
  multi_parent_leaf.network_U = -0.4;
  multi_parent_leaf.has_network_U = true;
  multi_parent_leaf.N = 20;
  GraphNode multi_a;
  GraphNode multi_b;
  multi_a.side = multi_b.side = Player::RED;
  multi_a.network_U = multi_b.network_U = 0.0;
  multi_a.has_network_U = multi_b.has_network_U = true;
  for (auto* incoming : {&multi_a, &multi_b}) {
    auto& e = incoming->edges[1];
    e.N = 2;
    auto& o = e.outcomes[graph_outcome_key(1, 99)];
    o.N = 2;
    o.child = &multi_parent_leaf;
  }
  multi_parent_leaf.incoming_parents = {&multi_a, &multi_b};
  begin_recursive_q_workspace(8);
  const double other_parent_q = recursive_node_q(&multi_b, q_memo_, q_stack_);
  auto& local_e = multi_a.edges.at(1);
  auto& local_o = local_e.outcomes.begin()->second;
  backup(&multi_parent_leaf, {{&multi_a, &local_e, &local_o, &multi_parent_leaf}},
         -0.4f, false);
  invalidate_recursive_q(&multi_a);
  require(multi_parent_leaf.N == 20 && local_o.N == 3 &&
              multi_b.edges.at(1).N == 2 && multi_b.recursive_q_cache_valid &&
              other_parent_q == multi_b.recursive_q_cache,
          "one incoming link catch-up must not invent visits or invalidate unchanged other parents");

  std::puts("PASS idempotent Q, separate NN/terminal/search values and chance-link catch-up contracts");

  BeliefState inventory;
  inventory.viewer = Player::RED;
  inventory.policy = CapturePolicy::CAPTURER_ONLY;
  const Position unknown(4, 4);
  inventory.unknown[idx(Player::RED)].push_back(unknown);
  inventory.residual[idx(Player::RED)][pidx(PieceType::R)] = 1;
  inventory.residual[idx(Player::RED)][pidx(PieceType::N)] = 2;
  inventory.residual[idx(Player::RED)][pidx(PieceType::P)] = 3;
  const auto choices = choices_for(inventory, Player::RED, unknown);
  double probability_sum = 0.0;
  for (const TypeChoice& choice : choices) probability_sum += choice.probability;
  require(choices.size() == 3 && std::abs(probability_sum - 1.0) < 1e-12,
          "chance probabilities must normalize over residual inventory only");
  require(std::abs(choices[0].probability - 1.0 / 6.0) < 1e-12 &&
              std::abs(choices[1].probability - 2.0 / 6.0) < 1e-12 &&
              std::abs(choices[2].probability - 3.0 / 6.0) < 1e-12,
          "residual multiplicities must determine chance probabilities");

  const Position pinned(4, 5);
  Pin pin;
  pin.owner = Player::RED;
  pin.start = pinned;
  pin.type = PieceType::B;
  inventory.pins[idx(Player::RED)].emplace(pinned.index(), pin);
  const auto pinned_choice = choices_for(inventory, Player::RED, pinned);
  require(pinned_choice.size() == 1 &&
              pinned_choice.front().type == PieceType::B &&
              pinned_choice.front().probability == 1.0,
          "known hidden identity must use its observer pin");

  bool missing_inventory_rejected = false;
  try {
    choices_for(inventory, Player::RED, Position(4, 6));
  } catch (const std::runtime_error&) {
    missing_inventory_rejected = true;
  }
  require(missing_inventory_rejected,
          "inventory mismatch must fail instead of reading sampled truth");

  std::vector<float> policy_logits(8100, -10.0f);
  const std::vector<Move> policy_moves = {
      Move(Position(0, 0), Position(1, 0)),
      Move(Position(0, 1), Position(1, 1))};
  policy_logits[network_v2_action(policy_moves[0], Player::RED)] = 2.0f;
  policy_logits[network_v2_action(policy_moves[1], Player::RED)] = 0.0f;
  const auto exact_policy = network_v2_legal_policy(
      policy_logits, policy_moves, Player::RED);
  const auto uniform_policy = network_v2_legal_policy(
      policy_logits, policy_moves, Player::RED, 100.0, 1.0);
  require(exact_policy[0] > exact_policy[1] &&
              std::abs(uniform_policy[0] - 0.5) < 1e-12 &&
              std::abs(uniform_policy[1] - 0.5) < 1e-12,
          "policy temperature and uniform mixing must preserve normalized legal priors");

  {
    std::vector<float> all_logits(8100);
    for (size_t i=0;i<all_logits.size();++i)
      all_logits[i] = static_cast<float>(static_cast<int>((i*7919)%1009)-504)/7.0f;
    all_logits[0] = 1e20f; // Impossible self-action must never affect normalization.
    const auto packed = network_v2_pack_policy(all_logits);
    require(packed.size()==2550,"compact policy length");
    std::vector<Move> all_geometry;
    for (size_t i=0;i<kPolicyGeometryToFull.size();++i) {
      const int action=kPolicyGeometryToFull[i],s=action/90,t=action%90;
      require(kPolicyFullToGeometry[action]==static_cast<int>(i) &&
                  packed[i]==all_logits[action],"compact action mapping/value identity");
      all_geometry.emplace_back(Position(s/9,s%9),Position(t/9,t%9));
    }
    for (Player side : {Player::RED,Player::BLACK})
      for (double temperature : {.5,1.,2.})
        for (double mix : {0.,.1,1.})
          require(network_v2_legal_policy(all_logits,all_geometry,side,temperature,mix)==
                  network_v2_compact_legal_policy(packed,all_geometry,side,temperature,mix),
                  "compact softmax must preserve all geometry slots, sides and calibration exactly");
    bool rejected=false;
    try { network_v2_compact_legal_policy(packed,{Move(Position(0,0),Position(0,0))},Player::RED); }
    catch(const std::runtime_error&) { rejected=true; }
    require(rejected,"compact lookup must reject unsupported legal geometry");
    NetworkInputV2 own_input;
    own_input.board.fill(0.0f);
    own_input.board[14*90+2]=1.0f;  // Own hidden: no true identity is needed.
    own_input.board[0*90+55]=1.0f;  // Own revealed.
    own_input.board[7*90+4]=1.0f;   // Opponent revealed must not count as own.
    auto own=network_v2_pack_observer_policy(all_logits,own_input.board.data());
    auto from_compact=network_v2_pack_observer_policy(packed,own_input.board.data(),true);
    require(own.logits==from_compact.logits && own.source_offsets==from_compact.source_offsets,
            "GPU geometry input must preserve observer compression exactly");
    require(own.source_offsets[2]>=0 && own.source_offsets[55]>=0 &&
                own.source_offsets[4]<0 && own.logits.size()<100,
            "observer compression must use only own binary occupancy");
    for (Player side : {Player::RED,Player::BLACK}) {
      std::vector<Move> own_moves;
      for (uint16_t action : kPolicyGeometryToFull) {
        const int source=action/90,target=action%90;
        if (source!=2 && source!=55) continue;
        const int sr=side==Player::RED?source/9:9-source/9;
        const int tr=side==Player::RED?target/9:9-target/9;
        own_moves.emplace_back(Position(sr,source%9),Position(tr,target%9));
      }
      for (double temperature : {.5,1.,2.}) for (double mix : {0.,.1,1.})
        require(network_v2_legal_policy(all_logits,own_moves,side,temperature,mix)==
                    network_v2_observer_legal_policy(own.logits,own.source_offsets,own_moves,side,temperature,mix),
                "observer source compression must preserve exact calibrated priors for both orientations");
    }
    rejected=false;
    try { network_v2_observer_legal_policy(own.logits,own.source_offsets,
            {Move(Position(0,4),Position(1,4))},Player::RED); }
    catch(const std::runtime_error&) { rejected=true; }
    require(rejected,"observer policy must reject an action from an opponent source");
    auto saved_cfg=cfg_;auto saved_timing=timing_;
    cfg_.graph_compact_policy=true;
    cfg_.graph_release_policy_logits=false;cfg_.graph_eager_policy_cache=false;
    cfg_.graph_policy_temperature=1.;cfg_.graph_policy_uniform_mix=0.;
    GraphNode node;
    node.has_network_U=true;node.side=Player::RED;
    node.legal_moves=policy_moves;node.legal_moves_initialized=true;
    store_policy(&node,policy_logits);
    require(node.compact_policy && node.policy_logits.capacity()==2550,
            "node policy allocation must physically shrink to2550");
    initialize_legal_policy(&node);
    require(node.legal_policy==exact_policy && node.has_policy_prediction,
            "compressed node must retain exact evaluated identity and priors");
    cfg_.graph_observer_policy=true;
    NetworkInputV2 node_input;
    node_input.board.fill(0.0f);
    node_input.board[14*90+0]=1.f;node_input.board[0*90+1]=1.f;
    GraphNode active;
    active.has_network_U=true;active.legal_moves_initialized=true;active.legal_moves=policy_moves;
    active.side=Player::RED;
    store_policy(&active,policy_logits,&node_input);
    initialize_legal_policy(&active);
    require(active.has_policy_prediction && active.legal_policy==exact_policy &&
                active.policy_source_offsets && active.policy_logits.size()<100,
            "observer policy node must store exact source offsets and retain NN identity");
    const size_t active_bytes=stored_policy_bytes(active);
    cfg_.graph_release_policy_logits=true;
    active.legal_policy_initialized=false;
    initialize_legal_policy(&active);
    require(active.policy_logits.capacity()==0 && !active.policy_source_offsets &&
                active.legal_policy==exact_policy && active_bytes>0,
            "release must discard both observer offsets and logits after caching priors");
    cfg_=saved_cfg;timing_=saved_timing;
  }

  {
    std::pmr::monotonic_buffer_resource test_arena;
    GraphNode allocated(&test_arena);
    auto edge=allocated.edges.try_emplace(7,&test_arena).first;
    GraphEdge* held=&edge->second;
    auto outcome=held->outcomes.emplace(graph_outcome_key(1,1),GraphOutcome{}).first;
    GraphOutcome* held_outcome=&outcome->second;
    for (int i=8;i<2048;++i) {
      allocated.edges.try_emplace(i,&test_arena);
      held->outcomes.emplace(graph_outcome_key(i,i),GraphOutcome{});
    }
    require(held==&allocated.edges.at(7) &&
                held_outcome==&held->outcomes.at(graph_outcome_key(1,1)) &&
                held->outcomes.get_allocator().resource()==&test_arena,
            "arena maps must retain path addresses and propagate their resource");
  }

  {
    const auto saved_cfg = cfg_;
    const auto saved_timing = timing_;
    cfg_.graph_release_policy_logits = true;
    cfg_.graph_eager_policy_cache = false;
    cfg_.graph_policy_temperature = 1.0;
    cfg_.graph_policy_uniform_mix = 0.0;
    GraphNode compact;
    compact.side = Player::RED;
    compact.network_U = .125;
    compact.has_network_U = true;
    compact.legal_moves = policy_moves;
    compact.legal_moves_initialized = true;
    const auto live_before = timing_.policy_logits_live_bytes;
    store_policy(&compact, policy_logits);
    require(compact.has_policy_prediction &&
                timing_.policy_logits_live_bytes == live_before + 8100*sizeof(float),
            "policy storage must account for the complete buffer");
    initialize_legal_policy(&compact);
    require(compact.has_policy_prediction && compact.has_network_U &&
                compact.policy_logits.empty() && compact.policy_logits.capacity() == 0 &&
                compact.legal_policy == exact_policy &&
                timing_.policy_logits_live_bytes == live_before,
            "releasing full logits must preserve evaluated identity and exact legal priors");
    initialize_legal_policy(&compact);
    require(compact.legal_policy == exact_policy,
            "repeat policy access must use the cache after full logits are freed");
    cfg_.graph_eager_policy_cache = true;
    GraphNode repeated;
    repeated.side = Player::RED;
    repeated.network_U = .25;
    repeated.has_network_U = true;
    repeated.legal_moves = policy_moves;
    repeated.legal_moves_initialized = true;
    store_policy(&repeated, std::vector<float>(8100,0.0f));
    store_policy(&repeated, policy_logits);
    initialize_legal_policy(&repeated);
    require(repeated.legal_policy == exact_policy && repeated.policy_logits.capacity() == 0,
            "repeated pending leaf assignment must retain the last prediction before compaction");
    GraphNode no_actions;
    no_actions.side = Player::RED;
    no_actions.network_U = .1;
    no_actions.has_network_U = true;
    no_actions.legal_moves_initialized = true;
    store_policy(&no_actions, policy_logits);
    initialize_legal_policy(&no_actions);
    require(no_actions.has_policy_prediction && no_actions.legal_policy_initialized &&
                no_actions.legal_policy.empty() && no_actions.policy_logits.capacity() == 0 &&
                !no_actions.terminal_U && no_actions.network_U == .1,
            "empty eager policy must not invent a rule-terminal value");
    cfg_ = saved_cfg;
    timing_ = saved_timing;
  }

  TrueState balanced_state(rules_);
  balanced_state.init_random(0xBADA55ULL);
  const Observation balanced_obs =
      build_observation(balanced_state, balanced_state.side_to_move());
  const BeliefState balanced_belief = build_belief(rules_, balanced_obs);
  ConstrainedSampler balanced_sampler(rules_, balanced_belief, 0xC001D00DULL);
  for (uint64_t block = 0; block < 3; ++block) {
    const uint64_t block_key = splitmix64_const(
        balanced_sampler.key() ^ (block + 1) * 0x9E3779B97F4A7C15ULL);
    ConstrainedSampler block_sampler(rules_, balanced_belief, block_key);
    for (uint64_t sample = 0; sample < 32; ++sample) {
      const InitialWorld world = block_sampler.sample_balanced(sample, 32);
      for (int owner = 0; owner < 2; ++owner) {
        std::array<int, PT_COUNT> counts{};
        for (Position start : balanced_belief.unknown[owner])
          ++counts[pidx(world.at(static_cast<Player>(owner), start))];
        require(counts == balanced_belief.residual[owner],
                "balanced worlds must preserve each complete residual inventory");
      }
    }
  }

  auto same_capture = [](const PrivateCapture& a, const PrivateCapture& b) {
    return a.ply == b.ply && a.start_square == b.start_square &&
           a.type == b.type && a.owner == b.owner;
  };
  auto require_same_state = [&](const TrueState& a, const TrueState& b) {
    require(a.side_to_move() == b.side_to_move() && a.ply() == b.ply() &&
                a.result() == b.result() && a.no_progress() == b.no_progress() &&
                a.check_plies_counted() == b.check_plies_counted() &&
                a.public_hash() == b.public_hash() &&
                a.truth().t == b.truth().t &&
                a.captured_revealed() == b.captured_revealed(),
            "snapshot reconditioning must preserve scalar true state");
    for (int sq = 0; sq < N_SQ; ++sq) {
      const Piece* x = a.board().get(pos_from_index(sq));
      const Piece* y = b.board().get(pos_from_index(sq));
      require((x == nullptr) == (y == nullptr),
              "snapshot reconditioning changed board occupancy");
      if (x)
        require(x->owner == y->owner && x->type == y->type &&
                    x->revealed == y->revealed && x->pos == y->pos &&
                    x->id == y->id,
                "snapshot reconditioning changed a piece identity");
    }
    const RuleContext& x = a.rule_context();
    const RuleContext& y = b.rule_context();
    require(x.check_streak == y.check_streak &&
                x.check_moves == y.check_moves &&
                x.chase_streak == y.chase_streak &&
                x.chase_active == y.chase_active,
            "snapshot reconditioning changed perpetual rule history");
    for (int k = 0; k < 2; ++k)
      require(x.chase_chaser[k] == y.chase_chaser[k] &&
                  x.chase_target[k] == y.chase_target[k],
              "snapshot reconditioning changed chase identities");
    for (Player viewer : {Player::RED, Player::BLACK})
      require(build_observation(a, viewer) == build_observation(b, viewer),
              "snapshot reconditioning changed an observer information set");
    for (Player viewer : {Player::RED, Player::BLACK}) {
      const auto& ca = a.private_captures(viewer);
      const auto& cb = b.private_captures(viewer);
      require(ca.size() == cb.size(),
              "snapshot reconditioning changed private capture count");
      for (size_t i = 0; i < ca.size(); ++i)
        require(same_capture(ca[i], cb[i]),
                "snapshot reconditioning changed private capture ledger");
    }
    const auto& ta = a.truth_dark_captures();
    const auto& tb = b.truth_dark_captures();
    require(ta.size() == tb.size(),
            "snapshot reconditioning changed truth capture count");
    for (size_t i = 0; i < ta.size(); ++i)
      require(same_capture(ta[i], tb[i]),
              "snapshot reconditioning changed truth capture ledger");
  };

  bool exercised_hidden_capture = false;
  bool exercised_perpetual_context = false;
  for (uint64_t seed : {0x5151ULL, 0x7171ULL}) {
    TrueState trajectory(rules_);
    trajectory.init_random(seed);
    Rng trajectory_rng(seed ^ 0xA55AULL);
    for (int ply = 0; ply < 96 &&
                        trajectory.result() == GameResult::ONGOING;
         ++ply) {
      const auto moves = gen_.generate_legal(
          trajectory.board(), trajectory.side_to_move(),
          &trajectory.rule_context());
      if (moves.empty()) break;
      const Move move = moves[trajectory_rng.below(moves.size())];
      const Piece* target = trajectory.board().get(move.to);
      exercised_hidden_capture |= target && !target->revealed;
      require(trajectory.apply(move, /*evaluate_terminal=*/false),
              "snapshot test trajectory apply failed");
      const RuleContext& context = trajectory.rule_context();
      for (int k = 0; k < 2; ++k)
        exercised_perpetual_context |= !context.check_moves[k].empty() ||
                                       context.chase_active[k];
    }
    trajectory.reevaluate_terminal();
    const Player viewer = trajectory.side_to_move();
    const Observation obs = build_observation(trajectory, viewer);
    const BeliefState posterior = build_belief(rules_, obs);
    ConstrainedSampler worlds(rules_, posterior, seed ^ 0x11223344ULL);
    const TrueState snapshot = instantiate_strict(rules_, worlds.sample(0), obs);
    auto sorted_move_keys = [&](const TrueState& state) {
      std::vector<int> keys;
      for (const Move& move : gen_.generate_legal(
               state.board(), state.side_to_move(), &state.rule_context()))
        keys.push_back(move_key(move));
      std::sort(keys.begin(), keys.end());
      return keys;
    };
    const std::vector<int> real_legal_keys = sorted_move_keys(trajectory);
    for (uint64_t wi = 0; wi < 8; ++wi) {
      const InitialWorld world = worlds.sample(wi);
      TrueState expected = instantiate_strict(rules_, world, obs);
      require(build_observation(expected, viewer) == obs,
              "sampled world changed the actor information set");
      const std::vector<int> legal_keys = sorted_move_keys(expected);
      require(legal_keys == real_legal_keys,
              "sampled world changed legal actions for one information set");
      TrueState actual = snapshot;
      actual.recondition_hidden_world(world);
      require_same_state(expected, actual);
      const uint64_t history_hash = public_history_digest(actual.history());
      for (Player actor : {Player::RED, Player::BLACK}) {
        const auto actor_obs = build_observation(actual, actor);
        const auto actor_belief = build_belief(rules_, actor_obs);
        const auto exact = graph_info_key(actor_obs, actor_belief);
        require(cached_graph_info_key(actual, actor, history_hash) == exact &&
                    cached_graph_info_key(actual, actor, history_hash) == exact,
                "observer cache changed an exact key after hidden-world reconditioning");
      }
    }
  }
  require(exercised_hidden_capture,
          "snapshot test trajectories must exercise hidden capture ledgers");
  require(exercised_perpetual_context,
          "snapshot test trajectories must exercise perpetual rule identities");

  TrueState state(rules_);
  state.init_random(0xA11CEULL);
  const Player actor = state.side_to_move();
  const auto legal = gen_.generate_legal(state.board(), actor,
                                         &state.rule_context());
  const Move* dark_quiet_move = nullptr;
  for (const Move& move : legal) {
    const Piece* mover = state.board().get(move.from);
    if (mover && !mover->revealed && !state.board().get(move.to)) {
      dark_quiet_move = &move;
      break;
    }
  }
  require(dark_quiet_move != nullptr,
          "test deal must provide a legal quiet move by a hidden piece");
  const PieceType truth = state.board().get(dark_quiet_move->from)->type;
  for (int i = 0; i < 128; ++i) {
    const GraphOutcomeSpec sampled =
        sample_outcome(state, *dark_quiet_move);
    require(sampled.mover_type == truth && sampled.target_type == PieceType::NONE &&
                sampled.probability == 1.0,
            "chance must preserve the coherent root-posterior assignment");
  }

  // Exercise repeated reveals and hidden captures, then rebuild BOTH private
  // inventories. An independent per-piece urn overwrite fails this invariant.
  for (uint64_t seed : {101, 202, 219290000, 219297919}) {
    TrueState rollout(rules_);
    rollout.init_random(seed);
    uint64_t rollout_digest = public_history_digest(rollout.history());
    Rng random(seed);
    for (int ply = 0; ply < 160 && rollout.result() == GameResult::ONGOING; ++ply) {
      for (Player viewer : {Player::RED, Player::BLACK}) {
        const auto obs = build_observation(rollout, viewer);
        const auto b = build_belief(rules_, obs);
        const auto exact_key = graph_info_key(obs, b);
        for (size_t cut : {size_t(0),obs.public_history.size()/2,obs.public_history.size()}) {
          std::vector<PublicRecord> prefix(obs.public_history.begin(),obs.public_history.begin()+cut);
          require(observation_key_hash(obs,public_history_text(prefix),cut)==observation_key_hash(obs),
                  "cached history text must preserve every original hash byte for both viewers");
        }
        require(cached_graph_info_key(rollout, viewer, rollout_digest) == exact_key &&
                    cached_graph_info_key(rollout, viewer, rollout_digest) == exact_key,
                "observer cache must return the reference full-history key for both viewers");
        Observation summary = build_observation_summary(rollout, viewer);
        summary.public_history = obs.public_history;
        summary.my_private_captures = obs.my_private_captures;
        require(summary == obs, "summary must preserve every board and rule observation field");
        for (int owner = 0; owner < 2; ++owner) {
          int remaining = 0;
          for (int t = 0; t < PT_COUNT; ++t) {
            require(b.residual[owner][t] >= 0 && b.residual[owner][t] <= rules_.spec().dark_pool[t],
                    "chance violated a private residual inventory");
            remaining += b.residual[owner][t];
          }
          require(remaining == static_cast<int>(b.unknown[owner].size()),
                  "chance changed the finite inventory size");
        }
        if (viewer == rollout.side_to_move())
          build_network_input_v2(obs, b, rules_.spec());
      }
      auto moves = gen_.generate_legal(rollout.board(), rollout.side_to_move(), &rollout.rule_context());
      if (moves.empty()) break;
      std::vector<Move> captures;
      for (const auto& move : moves) if (rollout.board().get(move.to)) captures.push_back(move);
      const auto& options = !captures.empty() && random.below(4) ? captures : moves;
      auto move = options[random.below(options.size())];
      const auto outcome = sample_outcome(rollout, move);
      require(apply_outcome(rollout, move, outcome), "chance rollout apply failed");
      rollout_digest = append_public_record_digest(rollout_digest, rollout.history().back());
      require(rollout_digest == public_history_digest(rollout.history()),
              "incremental public history digest must match a full replay");
    }
  }

  Observation first;
  first.viewer = Player::RED;
  first.public_hash = 7;
  first.no_progress = 17;
  first.cell[12] = 3;
  first.rule_summary.repetition_count = 2;
  first.rule_summary.check_plies_counted = 4;
  first.rule_summary.check_streak = {1, 2};
  first.rule_summary.check_piece_streak = {3, 4};
  first.rule_summary.check_distinct_pieces = {5, 6};
  first.rule_summary.chase_streak = {7, 8};
  PublicRecord left;
  left.ply = 1;
  left.side = Player::RED;
  left.from = Position(0, 0);
  left.to = Position(1, 0);
  left.uci = "a0a1";
  left.cap.occurred = true;
  left.cap.target_dark = true;
  left.cap.dark_type_public = false;
  left.cap.at = Position(4, 4);
  left.cap.revealed_type = PieceType::R;
  PublicRecord right;
  right.ply = 2;
  right.side = Player::BLACK;
  right.from = Position(9, 8);
  right.to = Position(8, 8);
  right.uci = "h9h8";
  first.public_history = {left, right};
  PrivateCapture private_capture;
  private_capture.ply = 1;
  private_capture.start_square = Position(4, 4);
  private_capture.type = PieceType::R;
  private_capture.owner = Player::BLACK;
  first.my_private_captures.push_back(private_capture);
  require(observation_key_hash(first) == fnv1a(observation_key(first)),
          "streamed observation hash must match the exact serialized key");
  Observation reordered = first;
  reordered.public_history = {right, left};
  BeliefState key_belief;
  key_belief.viewer = Player::RED;
  require(graph_info_key(first, key_belief) !=
              graph_info_key(reordered, key_belief),
          "different public rule histories must not share a graph node");
  BeliefState different_inventory = key_belief;
  different_inventory.residual[idx(Player::RED)][pidx(PieceType::R)] = 1;
  require(graph_info_key(first, key_belief) !=
              graph_info_key(first, different_inventory),
          "different private inventories must not share a graph node");

  const auto lookup_a = observer_cache_key(
      first, public_history_digest(first.public_history), first.public_history.size(),
      first.my_private_captures);
  const auto lookup_reordered = observer_cache_key(
      first, public_history_digest(reordered.public_history), reordered.public_history.size(),
      first.my_private_captures);
  require(!(lookup_a == lookup_reordered),
          "observer lookup must distinguish reordered public histories");
  auto alternate_private = first.my_private_captures;
  alternate_private.front().type = PieceType::N;
  require(!(lookup_a == observer_cache_key(first, lookup_a.public_history,
              first.public_history.size(), alternate_private)),
          "observer lookup must distinguish private capture identities");

  GraphNode selection;
  selection.side = Player::RED;
  const std::vector<Move> tie_order = {
      Move(Position(7, 7), Position(7, 4)), Move(Position(7, 1), Position(7, 4))};
  for (const auto& move : tie_order) {
    auto& edge = selection.edges[move_key(move)];
    edge.move = move;
    edge.prior = 0.5;
  }
  GraphEdge* reference_choice = puct_descend(selection, tie_order);
  {
    const MCTSConfig saved = cfg_;
    cfg_.graph_fpu_reduction = true;
    cfg_.graph_fpu_value = 0.2;
    cfg_.graph_recursive_q = false;
    selection.has_network_U = true;
    selection.network_U = -0.8;
    auto& known = selection.edges.at(move_key(tie_order[0]));
    known.N = 1;
    known.W = -0.4;
    require(puct_descend(selection, tie_order) == &known,
            "FPU uses same-player observer U; losing parent must not value unknown at zero");
    selection.network_U = 0.8;
    require(puct_descend(selection, tie_order)->move == tie_order[1],
            "FPU perspective must remain correct when parent advantage changes");
    known.N = 0; known.W = 0;
    selection.has_network_U = false;
    cfg_ = saved;
  }
  for (const auto& move : tie_order)
    selection.policy_edges.push_back(&selection.edges.at(move_key(move)));
  selection.policy_edges_initialized = true;
  require(reference_choice == puct_descend(selection, tie_order) &&
              reference_choice->move == tie_order.front(),
          "direct edge pointers must preserve legal-move tie order");
  {
    struct CollidingHash { size_t operator()(const NetworkInputV2&) const { return 0; } };
    std::vector<NetworkInputV2> inputs(4);
    inputs[1].global[0] = 1.0f;
    inputs[2] = inputs[0];
    inputs[3].board[0] = -0.0f;
    auto groups = group_joint_inputs(inputs, CollidingHash{});
    require(groups.unique_indices == std::vector<size_t>({0,1,3}) &&
                groups.owner == std::vector<size_t>({0,1,0,2}),
            "batch grouping must compare full input bytes despite hash collisions and signed zero");
    GraphNode a, b, shared;
    a.side = b.side = Player::RED;
    shared.side = Player::BLACK;
    std::vector<PendingGraphLeaf> duplicates;
    for (GraphNode* parent : {&a, &b}) {
      auto& edge = parent->edges[1];
      auto& outcome = edge.outcomes[graph_outcome_key(1,1)];
      outcome.child = &shared;
      std::vector<GraphPathStep> path{{parent, &edge, &outcome, &shared}};
      queue_leaf(duplicates, &shared, std::move(path), 0.4f, GraphLeafKind::Fallback, nullptr);
    }
    for (auto& leaf : duplicates) finish_leaf(leaf);
    require(a.N == 1 && b.N == 1 && shared.N == 2 &&
                a.edges.at(1).N == 1 && b.edges.at(1).N == 1 && shared.virtual_N == 0,
            "one neural result serving multiple paths must keep every path/world backup and clear reservations");
    q_invalidation_roots_.clear();
    // A cached/terminal immediate completion does not leave a pending job.
    const MCTSConfig saved = cfg_;
    cfg_.graph_immediate_backup = true;
    GraphNode terminal;
    terminal.side = Player::RED;
    const uint64_t old_sims = timing_.simulations;
    std::vector<PendingGraphLeaf> empty;
    queue_leaf(empty, &terminal, {}, 1.0f, GraphLeafKind::Terminal, nullptr);
    require(empty.empty() && terminal.N == 1 && terminal.virtual_N == 0 &&
                terminal.terminal_U == 1.0 && timing_.simulations == old_sims + 1,
            "immediate terminal backup must finish exactly once without pending or leaked reservations");
    cfg_ = saved;
  }
  {
    GraphNode a, b;
    a.side = Player::RED; b.side = Player::BLACK;
    a.network_U = 0.25; b.network_U = -0.5;
    a.has_network_U = b.has_network_U = true;
    for (auto [parent, child] : {std::pair{&a,&b}, std::pair{&b,&a}}) {
      auto& e = parent->edges[1]; e.N = 1;
      auto& o = e.outcomes[graph_outcome_key(1,1)]; o.N = 1; o.child = child;
      child->incoming_parents.push_back(parent);
    }
    begin_recursive_q_workspace(8);
    const double finite_cycle = recursive_node_q(&a,q_memo_,q_stack_);
    invalidate_recursive_q(&a);
    begin_recursive_q_workspace(8);
    require(std::isfinite(finite_cycle) && !a.terminal_U && !b.terminal_U &&
                recursive_node_q(&a,q_memo_,q_stack_) == finite_cycle && a.N == 0 && b.N == 0,
            "recursive cycle fallback must terminate without manufacturing terminal flags or visits");
  }
  begin_recursive_q_workspace(64);
  q_memo_.emplace(&selection, 0.125);
  q_stack_.insert(&selection);
  const auto memo_capacity = q_memo_.bucket_count();
  const auto stack_capacity = q_stack_.bucket_count();
  begin_recursive_q_workspace(1);
  require(q_memo_.empty() && q_stack_.empty() &&
              q_memo_.bucket_count() == memo_capacity &&
              q_stack_.bucket_count() == stack_capacity,
          "reused Q workspace must clear old entries while retaining bucket capacity");
  require(timing_.information_cache_hits > 0 && timing_.information_cache_misses > 0,
          "observer cache regression must exercise both cache hits and misses");
  {
    MCTSConfig config;
    config.graph_reuse_evaluated = true;
    GraphChanceImpl retained(rules_, eval_, config);
    GraphNode* old = retained.get_node(90001, Player::BLACK);
    GraphNode* promoted = retained.get_node(90002, Player::RED);
    GraphNode* child = retained.get_node(90003, Player::BLACK);
    auto link = [](GraphNode* parent, GraphNode* target) {
      auto& edge = parent->edges[1];
      edge.N = 7; edge.W = 3.5;
      auto& outcome = edge.outcomes[graph_outcome_key(1,target->key)];
      outcome.child = target; outcome.N = 7; outcome.W = 3.5;
      target->incoming_parents.push_back(parent); ++target->incoming_edges;
    };
    link(old,promoted); link(promoted,child);
    promoted->N = 9; promoted->direct_visits = 2; promoted->W = 4.5;
    child->N = 7; child->direct_visits = 7; child->W = -3.5;
    child->terminal_U = -1.0;
    promoted->has_network_U = promoted->has_policy_prediction = true;
    promoted->network_U = .25;
    promoted->recursive_q_cache_valid = true;
    retained.root_ = promoted;
    retained.retain_subgraph(promoted->key);
    require(retained.nodes_.size()==2 && !retained.nodes_.count(90001) &&
                retained.timing_.reused_root_visits_discarded==9 &&
                promoted->N==0 && promoted->W==0 && promoted->direct_visits==0 &&
                promoted->edges.at(1).N==0 && promoted->edges.at(1).W==0 &&
                promoted->edges.at(1).outcomes.begin()->second.N==0 &&
                promoted->edges.at(1).outcomes.begin()->second.W==0 &&
                child->N==0 && child->terminal_U==-1.0 &&
                promoted->incoming_parents.empty() && promoted->incoming_edges==0 &&
                child->incoming_parents==std::vector<GraphNode*>{promoted} && child->incoming_edges==1 &&
                promoted->retained_prediction && !promoted->has_network_U &&
                !promoted->has_policy_prediction && !promoted->recursive_q_cache_valid,
            "root promotion must prune stale parents, preserve exact terminal/NN material and erase every posterior statistic");
    retained.validate_graph_contracts();
    retained.cfg_.graph_immediate_backup = true;
    std::vector<PendingGraphLeaf> saved_prediction;
    retained.queue_leaf(saved_prediction,promoted,{},0.0f,GraphLeafKind::Evaluation,nullptr);
    require(saved_prediction.size()==1 && saved_prediction.front().retained_evaluation &&
                !saved_prediction.front().needs_eval && promoted->N==0 && promoted->virtual_N==1 &&
                !promoted->has_network_U,
            "retained prediction must reserve a new visit and wait for normal feedback");
    retained.finish_leaf(saved_prediction.front());
    retained.timing_.simulations=1;
    require(promoted->N==1 && promoted->virtual_N==0 && promoted->has_network_U &&
                promoted->has_policy_prediction && !promoted->retained_prediction &&
                promoted->W==.25 && retained.timing_.reused_predictions==1,
            "retained prediction must activate once and back up only the new visit");
    retained.validate_graph_contracts();
    promoted->virtual_N=1;
    bool rejected=false;
    try {retained.retain_subgraph(promoted->key);} catch(const std::logic_error&) {rejected=true;}
    require(rejected,"root promotion must reject outstanding virtual work");
  }
}
#endif

}  // namespace

#ifdef JIEQI_GRAPH_UNIT_TESTS
bool graph_chance_core_tests(const Rules& rules, OnnxEvaluator& evaluator,
                             std::string* error) {
  try {
    GraphChanceImpl impl(rules, evaluator, MCTSConfig{});
    impl.run_unit_tests();
    MCTSConfig fast;
    fast.graph_fast_q_cache = true;
    GraphChanceImpl fast_impl(rules, evaluator, fast);
    fast_impl.run_unit_tests();
    return true;
  } catch (const std::exception& ex) {
    if (error) *error = ex.what();
    return false;
  }
}
#endif

IsMctsSearch::IsMctsSearch(const Rules& rules, OnnxEvaluator& evaluator,
                           MCTSConfig cfg)
    : rules_(rules), eval_(evaluator), cfg_(cfg) {}

Move IsMctsSearch::choose_move(const TrueState& real, Player us,
                               uint64_t decision_key,
                               std::vector<ActionStat>* dbg) {
  std::vector<ActionStat> stats;
  std::optional<Move> recent_override;
  if (cfg_.graph_chance) {
    const bool profile = graph_stage_profile();
    int64_t construct_ns = 0, destroy_ns = 0;
    std::chrono::steady_clock::time_point destroy_begin;
    {
      GraphStageClock construct_clock(profile, construct_ns);
      if(cfg_.graph_reuse_evaluated) {
        auto existing=std::static_pointer_cast<GraphChanceImpl>(graph_context_);
        if(!existing || !existing->can_reuse(real,us))
          graph_context_=std::make_shared<GraphChanceImpl>(rules_,eval_,cfg_);
        auto retained=std::static_pointer_cast<GraphChanceImpl>(graph_context_);
        construct_clock.stop();
        try { stats=retained->run(real,us,decision_key); }
        catch(...) { graph_context_.reset();throw; }
        nn_us_=retained->nn_us();nn_evals_=retained->nn_evals();graph_timing_=retained->timing();
      } else {
        GraphChanceImpl impl(rules_, eval_, cfg_);
        construct_clock.stop();
        stats = impl.run(real, us, decision_key);
        recent_override=impl.recent_override();
        nn_us_ = impl.nn_us();
        nn_evals_ = impl.nn_evals();
        graph_timing_ = impl.timing();
      }
      if (profile) destroy_begin = std::chrono::steady_clock::now();
    }
    if (profile) destroy_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now()-destroy_begin).count();
    graph_timing_.stages.construct = construct_ns;
    graph_timing_.stages.destroy = destroy_ns;
  } else {
    IsMctsImpl impl(rules_, eval_, cfg_);
    stats = impl.run(real, us, decision_key);
    nn_us_ = impl.nn_us();
    nn_evals_ = impl.nn_evals();
    graph_timing_ = {};
  }
  if (dbg) *dbg = stats;
  if (stats.empty()) return Move{};
  if(recent_override && cfg_.temperature<=0.0)return *recent_override;
  if (cfg_.temperature <= 0.0) {
    const ActionStat* best = &stats[0];
    for (const auto& s : stats) {
      if (cfg_.graph_chance) {
        if (s.visits > best->visits ||
            (s.visits == best->visits && s.score > best->score))
          best = &s;
      } else if (s.score > best->score) {
        best = &s;
      }
    }
    return best->move;
  }
  double mx = -1e30;
  for (const auto& s : stats)
    mx = std::max(mx, cfg_.graph_chance ? static_cast<double>(s.visits)
                                        : s.score);
  std::vector<double> w(stats.size());
  double sum = 0;
  for (size_t i = 0; i < stats.size(); ++i) {
    const double value = cfg_.graph_chance ? static_cast<double>(stats[i].visits)
                                           : stats[i].score;
    w[i] = std::exp((value - mx) / cfg_.temperature);
    sum += w[i];
  }
  Rng rng(splitmix64_const(decision_key ^ 0x5151u ^ real.ply()));
  double r = rng.next() / static_cast<double>(~0ULL) * sum, acc = 0;
  for (size_t i = 0; i < stats.size(); ++i) {
    acc += w[i];
    if (r <= acc) return stats[i].move;
  }
  return stats.back().move;
}

int64_t IsMctsSearch::last_nn_us() const { return nn_us_; }
int IsMctsSearch::last_nn_evals() const { return nn_evals_; }

}  // namespace jieqi
