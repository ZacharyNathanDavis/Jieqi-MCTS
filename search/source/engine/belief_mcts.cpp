// SPDX-License-Identifier: MIT
#include "belief_mcts.h"
#include "internal_widening.h"
#include "adaptive_internal.h"
#include "proven_results.h"
#include "scoped_search_value.h"
#include "rule_bounds.h"
#include "root_global_schedule.h"
#include "actor_observation_policy_v2.h"
#include "root_policy_prior.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <unordered_map>
#include <vector>
#include "../information/belief_state.h"
#include "../information/observation.h"
#include "../information/sampler.h"
#include "../information/consistency.h"
#include "fen_util.h"
#include "heuristic_prior.h"
#include "tensor_builder.h"

namespace jieqi {

namespace {

int move_key(const Move& m) { return m.from.index() * 100 + m.to.index(); }

ValueInput build_search_value_input(const TrueState& st, Player viewer,
                                    bool mask_true) {
  ValueInput x = build_value_input(st, viewer);
  if (mask_true) {
    for (int sq = 0; sq < VN_SQ; ++sq) {
      if (x[14 * VN_SQ + sq] == 0.0f) continue;
      for (int ch = 0; ch < 14; ++ch) x[ch * VN_SQ + sq] = 0.0f;
    }
  }
  return x;
}

// 由采样的具体世界 + 公共历史重放，实例化当前节点的具体 TrueState（合规通道）。
TrueState instantiate(const Rules& rules, const InitialWorld& w,
                      const Observation& obs) {
  TrueState st(rules);
  st.init_from_world(w);
  for (const PublicRecord& rec : obs.public_history) {
    Move m(rec.from, rec.to);
    if (!rules.legal(st.board(), m, rec.side))
      throw std::runtime_error("mcts: sampled world replay illegal move");
    if (!st.apply(m, /*evaluate_terminal=*/false))
      throw std::runtime_error("mcts: sampled world replay apply failed");
  }
  st.reevaluate_terminal();
  return st;
}

struct Node {
  TrueState st;
  Move move;
  Node* parent = nullptr;
  // Node state is immutable after creation; std::map elements stay stable.
  // Pointer is search-local and is never copied into another search.
  ActorSharedPolicy* observer_policy = nullptr;
  std::vector<std::unique_ptr<Node>> children;
  std::vector<Move> untried;
  // 与 untried 逐项对齐的先验分（策略网或启发式）——expand 取用，避免重复推理
  std::vector<float> untried_prior;
  Proof proof = Proof::Unknown;
  ScopedSearchValue search_value;
  bool search_exhausted=false;
  uint64_t search_scope=0;
  bool closed()const{return terminal || solved(proof) || search_value.active() || search_exhausted;}
  bool bound_enabled=false;
  float raw_cnn_value=0;
  RuleBound bound,leaf_bound;
  float diagnostic_initial_value = 0;
  bool neural_ready = false;
  int adaptive_dark = 0, adaptive_depth = 0;
  int adaptive_descents = 0;
  bool adaptive_checked = false, adaptive_capture = false;
  int N = 0;
  // 从根到本节点的着法序列指纹（用于跨世界匹配"同一着法"）
  uint64_t path_hash = 0;
  double W = 0.0;  // 从本节点行棋方视角累计价值
  double root_policy_p = 0.0;
  double hp = 0.0;  // 公开启发式先验原始分（父着法）
  double sample_weight = 1.0;  // action-specific STATIC integration only
  bool terminal = false;
  // ★ untried 惰性生成标志：区分"还没生成"与"生成过但为空"✗✓
  // （原来只看 untried.empty() ✗，无法区分这两种情况 ✓）
  bool untried_ready = false;
  Node(TrueState s, const Move& m) : st(std::move(s)), move(m) {}
  double Q() const { if(search_value.active())return search_value.value(search_scope);double q=solved(proof)?double(int(proof)):(N?W/N:0.);
    return bound_enabled?std::clamp(q,double(bound.lower),double(bound.upper)):q; }
};

// 终局节点对“当前行棋方”的精确价值。

// ---- 叶节点静态搜索（quiescence v1）----
// 返回"从 s 的行棋方视角"、相对 s 的净子力收益（以兵为单位）。
// stand-pat = 0：宁可不动手，所以只取正的收益；对方同样如此（极小极大交替）。
static const int QS_VAL[7] = {900, 400, 450, 200, 100, 100, 0};  // R N C B A P K
static const int QS_PIDX[7] = {0, 1, 2, 3, 4, 5, 6};

double qsearch_gain(const Rules& r, TrueState s, int depth) {
  if (depth <= 0) return 0.0;
  GameResult res = s.result();
  if (res != GameResult::ONGOING) {
    if (res == GameResult::DRAW) return 0.0;
    Player winner = res == GameResult::RED_WIN ? Player::RED : Player::BLACK;
    return winner == s.side_to_move() ? 1e6 : -1e6;
  }
  MoveGenerator gen(r);
  std::vector<Move> moves =
      gen.generate_legal(s.board(), s.side_to_move(), &s.rule_context());
  // 只保留吃子，并记下被吃子的价值（单位与 spec().value 一致，兵约等于 1）
  std::vector<std::pair<Move, double>> caps;
  caps.reserve(moves.size());
  for (const Move& m : moves) {
    const Piece* tgt = s.board().get(m.to);
    if (tgt && tgt->present)
      caps.emplace_back(m, r.spec().value[static_cast<int>(tgt->type)]);
  }
  if (caps.empty()) return 0.0;  // 安静局面
  double best = 0.0;             // stand-pat：不动手收益为 0
  for (const auto& cm : caps) {
    TrueState c = s;
    if (!c.apply_lite(cm.first)) continue;
    double v = cm.second - qsearch_gain(r, c, depth - 1);
    if (v > best) best = v;
  }
  return best;
}

float terminal_value(const Node& n) {
  GameResult r = n.st.result();
  if (r == GameResult::DRAW) return 0.0f;
  Player winner = r == GameResult::RED_WIN ? Player::RED : Player::BLACK;
  return winner == n.st.side_to_move() ? 1.0f : -1.0f;
}


void refresh_proof(Node* node) {
  if(node->search_value.active()){
    if(node->terminal || node->st.result()!=GameResult::ONGOING || solved(node->proof))
      throw std::runtime_error("scoped cycle utility was promoted to terminal proof");
    node->bound=RuleBound{};return;
  }
  if(node->terminal){
    if(node->st.result()==GameResult::ONGOING)
      throw std::runtime_error("terminal without rule result");
    node->proof=static_cast<Proof>(int(terminal_value(*node)));
  }else update_proof(node);
  if(node->bound_enabled){
    if(node->terminal)node->bound=terminal_bound(node->st);
    else {
      std::vector<RuleBound> children;for(const auto& c:node->children)children.push_back(c->bound);
      auto b=combine_bounds(children,node->untried_ready && node->untried.empty() && !children.empty());
      b.lower=std::max(b.lower,node->leaf_bound.lower);b.upper=std::min(b.upper,node->leaf_bound.upper);
      if(b.lower>b.upper)throw std::runtime_error("contradictory rule certificate");
      if(b.lower==b.upper && node->leaf_bound.lower==b.lower && node->leaf_bound.upper==b.upper &&
         node->leaf_bound.distance>=0 && (b.distance<0 ||
         (b.lower==-1 ? node->leaf_bound.distance>b.distance : node->leaf_bound.distance<b.distance)))
        {b.distance=node->leaf_bound.distance;b.witness=-2;}
      node->bound=b;
    }
  }
}

void backprop(Node* leaf, float v) {
  double val = v;
  for (Node* cur = leaf; cur; cur = cur->parent) {
    cur->W += val;
    cur->N += 1;
    val = -val;
  }
}

struct Tree {
  std::unique_ptr<Node> root;
  std::map<int, Node*> child_by_key;
  Rng rng;
  double weight = 1.0;
  Tree(std::unique_ptr<Node> r, uint64_t seed)
      : root(std::move(r)), rng(seed) {}
};

}  // namespace

class BeliefSearchImpl {
#ifdef JIEQI_ABJ_RULE_TEST
  friend struct AbjSearchStateTestAccess;
#endif
 public:
  BeliefSearchImpl(const Rules& rules, OnnxEvaluator& ev, MCTSConfig cfg)
      : rules_(rules), eval_(ev), cfg_(cfg), gen_(rules) {
    if (!std::isfinite(cfg_.internal_widen) || cfg_.internal_widen < 0)
      throw std::invalid_argument("invalid internal widening coefficient");
    if(cfg_.abj_search_rules!=rules_.native_abj())throw std::invalid_argument("ABJ search/core profile mismatch");
    if(cfg_.abj_search_rules && (cfg_.lite_rules || !cfg_.proven_results || cfg_.actor_plies || cfg_.leaf_rule_plies ||
       cfg_.adaptive_internal || cfg_.forest_root || cfg_.search_mode || cfg_.root_policy_mode || cfg_.prior_mode ||
       cfg_.order_net_top || cfg_.qsearch || cfg_.lazy_root || cfg_.opp_avg || cfg_.minimax_backup ||
       cfg_.gumbel_root || cfg_.stratify_each_root || cfg_.stratify_reveal || cfg_.adaptive_reveal_pilot ||
       cfg_.truth_mode || cfg_.balanced_worlds || cfg_.open_pawn || cfg_.agg_tau>0 || cfg_.internal_widen>0))
      throw std::invalid_argument("ABJ search profile requires plain strict proof search; observer and leaf adapters excluded");
    if(cfg_.actor_plies<0 || cfg_.actor_plies>2 || cfg_.actor_worlds<1 || cfg_.actor_worlds>12 ||
       cfg_.actor_nn_limit<0 || cfg_.leaf_rule_total_nodes<1 || cfg_.leaf_rule_plies<0 || cfg_.leaf_rule_plies>2 || cfg_.leaf_rule_nodes<1)
      throw std::invalid_argument("architecture contract bounds");
    if((cfg_.rule_bounds || cfg_.global_root || cfg_.actor_plies || cfg_.leaf_rule_plies) &&
       (cfg_.lite_rules || !cfg_.proven_results || cfg_.forest_root || cfg_.search_mode ||
        cfg_.root_policy_mode || cfg_.prior_mode || cfg_.order_net_top || cfg_.qsearch ||
        cfg_.lazy_root || cfg_.opp_avg || cfg_.minimax_backup || cfg_.gumbel_root || cfg_.stratify_each_root))
      throw std::invalid_argument("architecture contracts require strict proof legacy search");
    if(cfg_.leaf_rule_plies && !cfg_.rule_bounds)throw std::invalid_argument("leaf rule verifier requires rule bounds");
    if(cfg_.adaptive_internal<0 || cfg_.adaptive_internal>2)
      throw std::invalid_argument("adaptive internal mode must be 0, 1 or 2");
    if(cfg_.adaptive_internal && (cfg_.internal_widen>0 || cfg_.lite_rules ||
       !cfg_.proven_results || cfg_.forest_root || cfg_.search_mode || cfg_.root_policy_mode ||
       cfg_.prior_mode || cfg_.order_net_top || cfg_.qsearch || cfg_.lazy_root ||
       cfg_.opp_avg || cfg_.minimax_backup || cfg_.gumbel_root))
      throw std::invalid_argument("adaptive internal requires strict proof legacy search without other experimental selectors");
    if (!cfg_.policy_model_path.empty())
      policy_.reset(new PolicyModel(cfg_.policy_model_path, true));
    if(cfg_.root_policy_mode<0||cfg_.root_policy_mode>3||cfg_.root_policy_mix<0||cfg_.root_policy_mix>1)
      throw std::invalid_argument("invalid root policy mode/mix");
    if(cfg_.root_policy_mode && (cfg_.prior_mode||cfg_.prior_beta||cfg_.forest_root||cfg_.gumbel_root||cfg_.stratify_each_root))
      throw std::invalid_argument("root policy experiment requires plain legacy PIMC without other priors");
    if(cfg_.root_policy_mode==1||cfg_.root_policy_mode==2){
      if(cfg_.root_policy_path.empty())throw std::invalid_argument("root policy path required");
      static thread_local std::shared_ptr<PolicyModel> cached_root_policy;
      static thread_local std::string cached_root_path;
      if(!cached_root_policy || cached_root_path!=cfg_.root_policy_path){
        cached_root_policy=std::make_shared<PolicyModel>(cfg_.root_policy_path,true);
        cached_root_path=cfg_.root_policy_path;
      }
      root_policy_=cached_root_policy;
      if(!root_policy_->cuda_active())throw std::runtime_error("root policy CUDA required");
    }
  }


  // ================= 论文式 rollout 搜索（无树） =================
  // 对每个根候选着法：在 S 个采样世界各做一条 rollout（贪心选着，P1 用启发式先验），
  // 沿途用价值网评估，取【视角归一后】的平均值作为该着法的价值。
  // 效率要点：逐层推进时把所有 rollout 的当前局面凑成一个 batch 一次推理。
  std::vector<ActionStat> run_rollout(const TrueState& real, Player us,
                                      ConstrainedSampler& sampler,
                                      const std::vector<Move>& root_moves) {
    const int S = std::max(1, cfg_.rollouts);
    const int L = std::max(1, cfg_.rollout_depth);
    // 预采样 S 个世界：所有候选着法共用同一批世界 → 公平比较 ✓
    std::vector<TrueState> worlds;
    worlds.reserve(S);
    for (int i = 0; i < S; ++i) {
      InitialWorld w = sampler.sample(i);
      TrueState c(rules_);
      c.init_from_world(w);
      worlds.push_back(std::move(c));
    }

    // 先按启发式先验排序，只保留前 K 个候选（否则每层批次数 = 候选数，代价过高）
    std::vector<Move> cands = root_moves;
    if (cfg_.rollout_topk > 0 &&
        static_cast<int>(cands.size()) > cfg_.rollout_topk) {
      double mat0 = visible_material_sum(rules_, real.board(), us, 3.2);
      std::vector<std::pair<double, Move>> scored;
      scored.reserve(cands.size());
      for (const Move& m : cands)
        scored.emplace_back(heuristic_prior(rules_, real, m, 3.2, mat0), m);
      std::sort(scored.begin(), scored.end(),
                [](const std::pair<double, Move>& a,
                   const std::pair<double, Move>& b) { return a.first > b.first; });
      cands.clear();
      for (int i = 0; i < cfg_.rollout_topk; ++i) cands.push_back(scored[i].second);
    }

    std::vector<ActionStat> stats;
    stats.reserve(cands.size());
    std::vector<ValueInput> xs;
    for (const Move& m : cands) {
      std::vector<TrueState> cur;      // 各 rollout 当前局面
      std::vector<double> acc;         // 价值累加（我方视角）
      std::vector<int> cnt;
      cur.reserve(S); acc.reserve(S); cnt.reserve(S);
      for (int i = 0; i < S; ++i) {
        TrueState c = worlds[i];
        if (!c.apply_lite(m)) continue;      // 该世界下非法 → 跳过
        cur.push_back(std::move(c));
        acc.push_back(0.0);
        cnt.push_back(0);
      }
      if (cur.empty()) { stats.push_back(ActionStat{m, 0, 0.0, 0.0, 0.0}); continue; }

      for (int ply = 0; ply < L; ++ply) {
        // (a) 收集非终局局面的张量，一次批量推理
        xs.clear();
        std::vector<int> idx;
        for (size_t i = 0; i < cur.size(); ++i) {
          if (cur[i].result() != GameResult::ONGOING) continue;
          xs.push_back(build_search_value_input(cur[i], cur[i].side_to_move(), cfg_.mask_true));
          idx.push_back(static_cast<int>(i));
        }
        if (!xs.empty()) {
          auto t0 = std::chrono::steady_clock::now();
          std::vector<float> v = eval_.PredictBatch(xs);
          auto t1 = std::chrono::steady_clock::now();
          nn_us_ += std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count();
          nn_evals_ += static_cast<int>(v.size());
          for (size_t k = 0; k < idx.size(); ++k) {
            int i = idx[k];
            double val = v[k];
            if (cur[i].side_to_move() != us) val = -val;   // 归一到"我方视角"
            acc[i] += val;
            cnt[i] += 1;
          }
        }
        // (b) 推进一层：贪心选着（P1 用启发式先验；后续可换策略网）
        for (size_t i = 0; i < cur.size(); ++i) {
          if (cur[i].result() != GameResult::ONGOING) continue;
          std::vector<Move> ms =
              gen_.generate_legal(cur[i].board(), cur[i].side_to_move(), nullptr);
          if (ms.empty()) continue;
          Move best = ms[0];
          double bestp = -1e30;
          double mat = visible_material_sum(rules_, cur[i].board(),
                                            cur[i].side_to_move(), 3.2);
          for (const Move& cand : ms) {
            double p = heuristic_prior(rules_, cur[i], cand, 3.2, mat);
            if (p > bestp) { bestp = p; best = cand; }
          }
          TrueState c = cur[i];
          if (!c.apply_lite(best)) continue;
          cur[i] = std::move(c);
        }
        // (c) 终局者：把精确结果计入后不再推进
        bool all_done = true;
        for (size_t i = 0; i < cur.size(); ++i) {
          if (cur[i].result() == GameResult::ONGOING) { all_done = false; continue; }
          if (cnt[i] >= 0 && cnt[i] < 1000000) {   // 只记一次
            double tv = 0.0;
            GameResult r = cur[i].result();
            if (r == GameResult::RED_WIN) tv = (us == Player::RED) ? 1.0 : -1.0;
            else if (r == GameResult::BLACK_WIN) tv = (us == Player::BLACK) ? 1.0 : -1.0;
            acc[i] += tv;
            cnt[i] += 1;
            cnt[i] += 1000000;                     // 标记已记过
          }
        }
        if (all_done) break;
      }

      double sum = 0.0;
      int n = 0;
      for (size_t i = 0; i < acc.size(); ++i) {
        int c = cnt[i] % 1000000;
        if (c <= 0) continue;
        sum += acc[i] / c;
        ++n;
      }
      double mean = n ? sum / n : 0.0;
      ActionStat st;
      st.move = m;
      st.visits = n;
      st.mean = mean;
      st.stddev = 0.0;
      st.score = mean;
      stats.push_back(st);
    }
    return stats;
  }

  // Each tree starts AFTER a fixed root action. There is no fictitious common
  // concrete root connecting states with different conditional identities.
  std::vector<ActionStat> run_forest(const TrueState& real, Player us,
      const Observation& obs, ConstrainedSampler& sampler,
      const std::vector<Move>& moves, uint64_t key) {
    struct Particle {
      std::unique_ptr<Tree> tree;
      double weight = 0.0;
      int jobs = 0;
      bool active = true;
    };
    struct ActionForest {
      Move move;
      std::vector<Particle> particles;
      int jobs = 0;
    };
    const int K = cfg_.worlds;
    std::vector<ActionForest> forests;
    for (const Move& m : moves) forests.push_back({m, {}, 0});
    std::map<int, RevealBatch> strata;
    if (cfg_.forest_root == 2) {
      for (const Move& m : moves) {
        const Piece* pc = real.board().get(m.from);
        if (!pc || pc->revealed || pc->owner != us) continue;
        if (!strata.count(m.from.index()))
          strata.emplace(m.from.index(), sampler.sample_reveal_coupled(us, m.from, K));
        if (strata.at(m.from.index()).stratified) {
          ++sampling_.stratified_root_actions;
          sampling_.stratified = true;
        }
      }
    }
    sampling_.forest_actions = int(moves.size());
    sampling_.forest_particles = int(moves.size()) * K;
    std::vector<Node*> initial;
    const auto init_start = std::chrono::steady_clock::now();
    for (int wi = 0; wi < K; ++wi) {
      InitialWorld base = sampler.sample(wi);
      TrueState state = instantiate(rules_, base, obs);
      std::map<int, std::unique_ptr<TrueState>> conditional;
      for (int ai = 0; ai < int(moves.size()); ++ai) {
        const Move& m = moves[ai];
        TrueState next = state;
        double weight = 1.0 / K;
        auto batch = strata.find(m.from.index());
        const InitialWorld* world = &base;
        if (batch != strata.end()) {
          const auto& sample = batch->second.samples[wi];
          world = &sample.world;
          auto& cached = conditional[m.from.index()];
          if (!cached) cached = std::make_unique<TrueState>(instantiate(rules_, *world, obs));
          next = *cached;
          weight = sample.weight;
        }
        if (cfg_.forest_verify && !is_consistent(rules_, *world, obs,
            ConsistencyLevel::FULL_REPLAY).ok)
          throw std::runtime_error("forest: conditional world violates observations");
        bool ok = cfg_.lite_rules ? next.apply_lite(m) : next.apply(m, false);
        // A legal observer state must include public terminal status. Lazy
        // untried generation otherwise leaves a mate/stalemate marked ongoing.
        if ((cfg_.observation_reply || cfg_.forest_terminal_check) && ok) {
          const auto t = std::chrono::steady_clock::now();
          next.reevaluate_terminal();
          sampling_.forest_terminal_us += std::chrono::duration_cast<std::chrono::microseconds>(
              std::chrono::steady_clock::now() - t).count();
        }
        if (!ok || next.side_to_move() != other(us) || next.ply() != real.ply() + 1)
          throw std::runtime_error("forest: invalid action successor");
        auto root = std::make_unique<Node>(std::move(next), m);
        root->path_hash = uint64_t(uint32_t(move_key(m)));
        auto tree = std::make_unique<Tree>(std::move(root), splitmix64_const(
            key ^ 0x464F52455354ULL ^ uint64_t(wi + 1) * 0x85EBCA77ULL ^
            uint64_t(move_key(m) + 1) * 0x9E3779B97F4A7C15ULL));
        Node* n = tree->root.get();
        n->terminal = n->st.result() != GameResult::ONGOING;
        finish_node(n, tree->rng);
        if (n->terminal) backprop_opp(n, terminal_value(*n));
        else initial.push_back(n);
        forests[ai].particles.push_back({std::move(tree), weight, 0, !n->terminal});
      }
    }
    sampling_.forest_init_us = std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now() - init_start).count();
    auto flush = [&](std::vector<Node*>& nodes) {
      if (nodes.empty()) return;
      if (cfg_.nn_budget > 0 && nn_evals_ + int(nodes.size()) > cfg_.nn_budget)
        throw std::runtime_error("forest: budget cannot cover root evaluation/pending batch");
      std::vector<ValueInput> inputs;
      for (Node* n : nodes)
        inputs.push_back(build_search_value_input(n->st, n->st.side_to_move(), cfg_.mask_true));
      dump_leaves(nodes, inputs);
      const auto start = std::chrono::steady_clock::now();
      int limit = cfg_.eval_batch_limit > 0 ? cfg_.eval_batch_limit : int(inputs.size());
      std::vector<float> values;
      for (int begin = 0; begin < int(inputs.size()); begin += limit) {
        int end = std::min(int(inputs.size()), begin + limit);
        auto part = eval_.PredictBatch(std::vector<ValueInput>(inputs.begin() + begin, inputs.begin() + end));
        values.insert(values.end(), part.begin(), part.end());
      }
      nn_us_ += std::chrono::duration_cast<std::chrono::microseconds>(
          std::chrono::steady_clock::now() - start).count();
      nn_evals_ += int(nodes.size());
      if (values.size() != nodes.size()) throw std::runtime_error("forest: missing neural outputs");
      for (int i = 0; i < int(nodes.size()); ++i) backprop_opp(nodes[i], values[i]);
      nodes.clear();
    };
    flush(initial);
    if (cfg_.observation_reply) {
      const auto group_start = std::chrono::steady_clock::now();
      auto micros_since = [](const auto& start) {
        return std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now() - start).count();
      };
      // Both arms compute exactly the same observer-local policy. Only mode 2
      // uses it to restrict the first opponent reply. Later decisions remain
      // ordinary concrete-world MCTS; this is NOT a full information-set solver.
      std::vector<int> ranked;
      for (int ai = 0; ai < int(forests.size()); ++ai) ranked.push_back(ai);
      auto initial_mean = [&](int ai) {
        double v = 0;
        for (const auto& p : forests[ai].particles) v -= p.weight * p.tree->root->Q();
        return v;
      };
      std::stable_sort(ranked.begin(), ranked.end(), [&](int a, int b) {
        return initial_mean(a) > initial_mean(b);
      });
      if (ranked.size() > 2) ranked.resize(2);
      struct PolicyGroup {
        Observation obs;
        uint64_t actor_key = 0;
        std::vector<Move> legal;
        std::vector<Node*> members;
        std::vector<Move> candidates;
        std::vector<double> values;
        Move legacy;
        bool has_legacy = false;
      };
      std::map<std::string, PolicyGroup> groups;
      for (int ai : ranked) for (auto& p : forests[ai].particles) {
        Node* n = p.tree->root.get();
        if (n->terminal) continue;
        Observation actor_obs = build_observation(n->st, other(us));
        if (!assert_no_information_leak(actor_obs).empty())
          throw std::runtime_error("observation reply: structural information leak");
        std::string k = observation_key(actor_obs);
        auto inserted = groups.emplace(k, PolicyGroup{});
        auto& group = inserted.first->second;
        if (inserted.second) group.obs = actor_obs;
        else if (group.obs != actor_obs) throw std::runtime_error("observation key collision");
        group.members.push_back(n);
      }
      sampling_.observation_groups = int(groups.size());
      sampling_.observation_group_us = micros_since(group_start);
      int audited_groups = 0;
      int reserve = std::min(192, std::max(0, cfg_.nn_budget - nn_evals_ - cfg_.worlds));
      std::vector<ValueInput> policy_inputs;
      std::vector<std::pair<PolicyGroup*, int>> policy_destinations;
      auto policy_flush = [&]() {
        if (policy_inputs.empty()) return;
        const auto start = std::chrono::steady_clock::now();
        auto values = eval_.PredictBatch(policy_inputs);
        const auto elapsed = micros_since(start);
        sampling_.observation_nn_us += elapsed; nn_us_ += elapsed;
        if (values.size() != policy_inputs.size())
          throw std::runtime_error("observation reply: missing output");
        for (int i = 0; i < int(values.size()); ++i) {
          if (!std::isfinite(values[i])) throw std::runtime_error("observation reply: nonfinite output");
          policy_destinations[i].first->values[policy_destinations[i].second] -= values[i] / 2;
        }
        policy_inputs.clear(); policy_destinations.clear();
      };
      for (auto& entry : groups) {
        const auto prepare_start = std::chrono::steady_clock::now();
        auto& group = entry.second;
        if (cfg_.observation_multiple_only && group.members.size() < 2) {
          ++sampling_.observation_singleton_skipped;
          continue;
        }
        // Seed is a function of legal actor information ONLY. In particular,
        // the root search seed and root private captures do not enter it.
        uint64_t actor_key = 0x4F42534552564552ULL;
        for (unsigned char c : entry.first) actor_key = hash_combine(actor_key, c);
        group.actor_key = actor_key;
        ConstrainedSampler actor_sampler(rules_, build_belief(rules_, group.obs), actor_key);
        TrueState reference = instantiate(rules_, actor_sampler.sample(0), group.obs);
        if (build_observation(reference, group.obs.viewer) != group.obs)
          throw std::runtime_error("observation reply: actor replay mismatch");
        auto legal = gen_.generate_legal(reference.board(), group.obs.viewer, &reference.rule_context());
        group.legal = legal;
        if (legal.empty()) continue;
        // Candidate proposal uses only public geometry/material, not a sampled
        // identity-dependent neural ranking. Two plausible replies bound cost.
        std::vector<std::pair<double, Move>> proposals;
        for (const auto& m : legal) {
          const Piece* target = reference.board().get(m.to);
          const Piece* mover = reference.board().get(m.from);
          double score = target ? (target->revealed ?
              (target->type == PieceType::K ? 1000.0 : rules_.spec().value[pidx(target->type)]) : 3.2) : 0;
          if (!mover->revealed) score += 0.25 * rules_.spec().value[pidx(rules_.fake_type(mover->owner, m.from))];
          proposals.emplace_back(score, m);
        }
        std::stable_sort(proposals.begin(), proposals.end(), [](const auto& a, const auto& b) {
          if (a.first != b.first) return a.first > b.first;
          return move_key(a.second) < move_key(b.second);
        });
        if (cfg_.observation_wide) {
          const int A = int(legal.size()), Cwide = std::min(4, A);
          const int cost = 2 * A + 4 * Cwide;
          if (reserve < cost) {
            sampling_.observation_fallback_particles += int(group.members.size());
            sampling_.observation_prepare_us += micros_since(prepare_start);
            continue;
          }
          // Two independent stages; scan(0,1) preserves legacy comparison.
          auto evaluate = [&](const std::vector<Move>& actions, uint64_t seed, int W) {
            const auto prep = std::chrono::steady_clock::now();
            ConstrainedSampler local(rules_, build_belief(rules_, group.obs), seed);
            std::vector<std::vector<double>> q(W, std::vector<double>(actions.size(), 0));
            std::vector<ValueInput> xs; std::vector<std::pair<int,int>> dest;
            for (int wi = 0; wi < W; ++wi) {
              auto state = instantiate(rules_, local.sample(wi), group.obs);
              if (build_observation(state, group.obs.viewer) != group.obs ||
                  gen_.generate_legal(state.board(), group.obs.viewer, &state.rule_context()) != legal)
                throw std::runtime_error("observation wide: observation/legal mismatch");
              for (int ai = 0; ai < int(actions.size()); ++ai) {
                auto leaf = state;
                if (!leaf.apply(actions[ai])) throw std::runtime_error("observation wide: illegal reply");
                if (leaf.result() == GameResult::ONGOING) {
                  xs.push_back(build_search_value_input(leaf, leaf.side_to_move(), cfg_.mask_true));
                  dest.emplace_back(wi, ai);
                } else if (leaf.result() != GameResult::DRAW) {
                  Player winner = leaf.result() == GameResult::RED_WIN ? Player::RED : Player::BLACK;
                  q[wi][ai] = winner == group.obs.viewer ? 1 : -1;
                }
              }
            }
            sampling_.observation_prepare_us += micros_since(prep);
            if (!xs.empty()) {
              const auto t = std::chrono::steady_clock::now();
              auto vals = eval_.PredictBatch(xs);
              const auto elapsed = micros_since(t);
              sampling_.observation_nn_us += elapsed; nn_us_ += elapsed;
              if (vals.size() != xs.size()) throw std::runtime_error("observation wide: missing output");
              for (int i = 0; i < int(vals.size()); ++i) {
                if (!std::isfinite(vals[i])) throw std::runtime_error("observation wide: nonfinite value");
                q[dest[i].first][dest[i].second] = -vals[i];
              }
              nn_evals_ += int(xs.size()); reserve -= int(xs.size());
              sampling_.observation_policy_evals += int(xs.size());
            }
            return q;
          };
          sampling_.observation_prepare_us += micros_since(prepare_start);
          auto scan = evaluate(legal, actor_key, 2);
          std::vector<double> scan_mean(A); std::vector<int> ids;
          for (int ai = 0; ai < A; ++ai) { scan_mean[ai] = (scan[0][ai] + scan[1][ai]) / 2; ids.push_back(ai); }
          int old_best = int(std::find(legal.begin(), legal.end(), proposals[0].second) - legal.begin());
          for (int ci = 1; ci < std::min(2, A); ++ci) {
            int ai = int(std::find(legal.begin(), legal.end(), proposals[ci].second) - legal.begin());
            if (scan_mean[ai] > scan_mean[old_best]) old_best = ai;
          }
          group.legacy = legal[old_best]; group.has_legacy = true;
          std::stable_sort(ids.begin(), ids.end(), [&](int a, int b) { return scan_mean[a] > scan_mean[b]; });
          for (int i = 0; i < Cwide; ++i) group.candidates.push_back(legal[ids[i]]);
          auto check = evaluate(group.candidates, splitmix64_const(actor_key ^ 0x5749444543484bULL), 4);
          std::vector<double> halves[2] = {std::vector<double>(Cwide,0),std::vector<double>(Cwide,0)};
          group.values.assign(Cwide, 0);
          for (int wi = 0; wi < 4; ++wi) for (int ai = 0; ai < Cwide; ++ai) {
            group.values[ai] += check[wi][ai] / 4; halves[wi/2][ai] += check[wi][ai] / 2;
          }
          int first = int(std::max_element(halves[0].begin(), halves[0].end()) - halves[0].begin());
          int second = int(std::max_element(halves[1].begin(), halves[1].end()) - halves[1].begin());
          ++sampling_.observation_wide_groups;
          if (first != second) {
            sampling_.observation_unstable_particles += int(group.members.size());
            group.candidates.clear(); group.values.clear();
          }
          continue;
        }
        int C = std::min(2, int(proposals.size()));
        // Do not partially estimate a group or insert a zero-value fake prior.
        if (reserve < 2 * C) {
          sampling_.observation_fallback_particles += int(group.members.size());
          sampling_.observation_prepare_us += micros_since(prepare_start);
          continue;
        }
        for (int ci = 0; ci < C; ++ci) group.candidates.push_back(proposals[ci].second);
        group.values.assign(C, 0.0);
        std::vector<ValueInput> inputs;
        std::vector<int> output_action;
        for (int wi = 0; wi < 2; ++wi) {
          TrueState state = instantiate(rules_, actor_sampler.sample(wi), group.obs);
          if (build_observation(state, group.obs.viewer) != group.obs)
            throw std::runtime_error("observation reply: actor observation changed");
          auto available = gen_.generate_legal(state.board(), group.obs.viewer, &state.rule_context());
          if (available != legal) throw std::runtime_error("observation reply: inconsistent legal moves");
          for (int ci = 0; ci < C; ++ci) {
            TrueState leaf = state;
            if (!leaf.apply(group.candidates[ci])) throw std::runtime_error("observation reply: illegal candidate");
            if (leaf.result() != GameResult::ONGOING) {
              double v = 0;
              if (leaf.result() != GameResult::DRAW) {
                Player winner = leaf.result() == GameResult::RED_WIN ? Player::RED : Player::BLACK;
                v = winner == group.obs.viewer ? 1 : -1;
              }
              group.values[ci] += v / 2;
            } else {
              inputs.push_back(build_search_value_input(leaf, leaf.side_to_move(), cfg_.mask_true));
              output_action.push_back(ci);
            }
          }
        }
        sampling_.observation_prepare_us += micros_since(prepare_start);
        if (!inputs.empty()) {
          nn_evals_ += int(inputs.size());
          sampling_.observation_policy_evals += int(inputs.size());
          reserve -= int(inputs.size());
          for (int i = 0; i < int(inputs.size()); ++i) {
            policy_inputs.push_back(inputs[i]);
            policy_destinations.emplace_back(&group, output_action[i]);
          }
          if (!cfg_.observation_batch) policy_flush();
        }
      }
      policy_flush();
      for (auto& entry : groups) {
        auto& group = entry.second;
        if (group.candidates.empty()) continue;
        const auto actor_key = group.actor_key;
        const auto& legal = group.legal;
        int best = int(std::max_element(group.values.begin(), group.values.end()) - group.values.begin());
        const Move chosen = group.candidates[best];
        const auto apply_start = std::chrono::steady_clock::now();
        if (cfg_.world_stats) {
          std::string uci = chosen.uci();
          uci[1] = char('0' + 9 - chosen.from.row);
          uci[3] = char('0' + 9 - chosen.to.row);
          std::printf("observationpolicy key=%llu viewer=%d move=%s value=%.9f members=%d\n",
              (unsigned long long)actor_key, idx(group.obs.viewer), uci.c_str(),
              group.values[best], int(group.members.size()));
        }
        for (Node* node : group.members) {
          auto available = gen_.generate_legal(node->st.board(), group.obs.viewer, &node->st.rule_context());
          if (std::find(available.begin(), available.end(), chosen) == available.end())
            throw std::runtime_error("observation reply: selected policy illegal in root particle");
          if (cfg_.observation_reply == 2) {
            node->untried = {chosen}; node->untried_prior.clear();
            node->untried_ready = true;
            ++sampling_.observation_restricted_particles;
          }
        }
        sampling_.observation_apply_us += micros_since(apply_start);
        // Bounded OFFLINE audit. All calls have separate counters and cannot
        // alter policies, search allocation, RNG, or the 2048 playing budget.
        if (cfg_.observation_audit && audited_groups++ < 4) {
          const auto audit_start = std::chrono::steady_clock::now();
          const int A = int(legal.size()), W = 8;
          std::vector<std::vector<double>> means(3, std::vector<double>(A, 0.0));
          int terminal_count = 0, audit_evals = 0;
          std::vector<ValueInput> audit_inputs;
          std::vector<std::pair<int,int>> destinations;
          auto audit_flush = [&]() {
            if (audit_inputs.empty()) return;
            auto vals = eval_.PredictBatch(audit_inputs);
            if (vals.size() != audit_inputs.size()) throw std::runtime_error(
                "observation audit: missing prediction");
            for (int j = 0; j < int(vals.size()); ++j) {
              if (!std::isfinite(vals[j])) throw std::runtime_error(
                  "observation audit: nonfinite prediction");
              means[destinations[j].first][destinations[j].second] -= vals[j] / W;
            }
            audit_evals += int(vals.size());
            audit_inputs.clear(); destinations.clear();
          };
          for (int fold = 0; fold < 3; ++fold) {
            ConstrainedSampler independent(rules_, build_belief(rules_, group.obs),
                splitmix64_const(actor_key ^ 0x415544495400ULL ^ uint64_t(fold + 1)));
            for (int wi = 0; wi < W; ++wi) {
              auto state = instantiate(rules_, independent.sample(wi), group.obs);
              if (build_observation(state, group.obs.viewer) != group.obs ||
                  gen_.generate_legal(state.board(), group.obs.viewer, &state.rule_context()) != legal)
                throw std::runtime_error("observation audit: observer/legal mismatch");
              for (int ai = 0; ai < A; ++ai) {
                auto leaf = state;
                if (!leaf.apply(legal[ai])) throw std::runtime_error("observation audit: illegal reply");
                if (leaf.result() == GameResult::ONGOING) {
                  audit_inputs.push_back(build_search_value_input(leaf, leaf.side_to_move(), cfg_.mask_true));
                  destinations.emplace_back(fold, ai);
                  if (audit_inputs.size() == 256) audit_flush();
                } else {
                  double v = 0;
                  if (leaf.result() != GameResult::DRAW) {
                    Player winner = leaf.result() == GameResult::RED_WIN ? Player::RED : Player::BLACK;
                    v = winner == group.obs.viewer ? 1 : -1;
                  }
                  means[fold][ai] += v / W; ++terminal_count;
                }
              }
            }
          }
          audit_flush();
          int selected = int(std::find(legal.begin(), legal.end(), chosen) - legal.begin());
          int wide = int(std::max_element(means[0].begin(), means[0].end()) - means[0].begin());
          std::vector<int> narrow_ids;
          for (const auto& m : group.candidates)
            narrow_ids.push_back(int(std::find(legal.begin(), legal.end(), m) - legal.begin()));
          int narrow = *std::max_element(narrow_ids.begin(), narrow_ids.end(), [&](int a, int b) {
            return means[0][a] < means[0][b];
          });
          std::vector<double> pooled(A, 0);
          for (int ai = 0; ai < A; ++ai) pooled[ai] = (means[1][ai] + means[2][ai]) / 2;
          auto uci = [](const Move& m) {
            std::string s = m.uci(); s[1] = char('0' + 9 - m.from.row);
            s[3] = char('0' + 9 - m.to.row); return s;
          };
          if (group.has_legacy) {
            int old = int(std::find(legal.begin(), legal.end(), group.legacy) - legal.begin());
            std::printf("observationlegacy key=%llu old=%s selected=%s delta1=%.9f delta2=%.9f old_test=%.9f selected_test=%.9f\n",
                (unsigned long long)actor_key, uci(group.legacy).c_str(), uci(chosen).c_str(),
                means[1][selected] - means[1][old], means[2][selected] - means[2][old], pooled[old], pooled[selected]);
          }
          std::printf("observationaudit key=%llu viewer=%d members=%d actions=%d worlds=%d selected=%s wide=%s narrow=%s omitted=%d delta1=%.9f delta2=%.9f coverage_delta=%.9f estimation_delta=%.9f selected_test=%.9f wide_test=%.9f evals=%d terminal=%d\n",
              (unsigned long long)actor_key, idx(group.obs.viewer), int(group.members.size()), A, W,
              uci(chosen).c_str(), uci(legal[wide]).c_str(), uci(legal[narrow]).c_str(),
              std::find(narrow_ids.begin(), narrow_ids.end(), wide) == narrow_ids.end() ? 1 : 0,
              means[1][wide] - means[1][selected], means[2][wide] - means[2][selected],
              pooled[wide] - pooled[narrow], pooled[narrow] - pooled[selected],
              pooled[selected], pooled[wide], audit_evals, terminal_count);
          sampling_.observation_audit_evals += audit_evals;
          sampling_.observation_audit_us += micros_since(audit_start);
        }
      }
    }
    auto mean = [](const ActionForest& f) {
      double sum = 0.0;
      for (const auto& p : f.particles) sum -= p.weight * p.tree->root->Q();
      return sum;
    };
    const int batch_size = cfg_.batch_rounds * K;
    while (cfg_.nn_budget > 0 && nn_evals_ < cfg_.nn_budget) {
      std::vector<Node*> leaves;
      // Global action values are frozen within a batch. Only allocation
      // counts change; internal virtual visits are undone before inference.
      std::vector<double> means;
      for (const auto& f : forests) means.push_back(mean(f));
      bool any_active = true;
      for (int job = 0; job < batch_size && nn_evals_ + int(leaves.size()) < cfg_.nn_budget; ++job) {
        int best_action = -1;
        double best_u = -1e30;
        for (int ai = 0; ai < int(forests.size()); ++ai) {
          const auto& f = forests[ai];
          bool active = false;
          for (const auto& p : f.particles) active |= p.active;
          if (!active) continue;
          // A computational allocation heuristic, not a statistical CI on
          // nonstationary MCTS values or the real probability of winning.
          double u = means[ai] + cfg_.c_puct * std::sqrt(
              std::log(2.0 + sampling_.forest_jobs) / (1.0 + f.jobs));
          if (u > best_u) { best_u = u; best_action = ai; }
        }
        if (best_action < 0) { any_active = false; break; }
        auto& f = forests[best_action];
        double mass = 0.0; int active_jobs = 0;
        for (const auto& p : f.particles) if (p.active) { mass += p.weight; active_jobs += p.jobs; }
        int best_world = -1; double deficit = -1e30;
        for (int wi = 0; wi < K; ++wi) {
          const auto& p = f.particles[wi]; if (!p.active) continue;
          double d = p.weight / mass * (active_jobs + 1.0) - p.jobs;
          if (d > deficit) { deficit = d; best_world = wi; }
        }
        auto& p = f.particles[best_world];
        ++p.jobs; ++f.jobs; ++sampling_.forest_jobs;
        Node* node = select(p.tree.get());
        if (!node) { p.active = false; continue; }
        Node* leaf = expand(p.tree.get(), node);
        if (!leaf) {
          if (!node->terminal) throw std::runtime_error("forest: expansion failed on a live legal node");
          backprop_opp(node, terminal_value(*node));
          if (node == p.tree->root.get()) p.active = false;
          continue;
        }
        if (leaf->terminal) backprop_opp(leaf, terminal_value(*leaf));
        else {
          for (Node* n = leaf; n; n = n->parent) ++n->N;
          leaf->W -= 1.0;
          leaves.push_back(leaf);
        }
      }
      for (Node* leaf : leaves) {
        leaf->W += 1.0;
        for (Node* n = leaf; n; n = n->parent) --n->N;
      }
      flush(leaves);
      if (!any_active) { sampling_.forest_exhausted = true; break; }
    }
    std::vector<ActionStat> result;
    for (const auto& f : forests) {
      if (cfg_.observation_conflict_trace) {
        auto uci = [](const Move& m) {
          std::string s = m.uci(); s[1] = char('0' + 9 - m.from.row);
          s[3] = char('0' + 9 - m.to.row); return s;
        };
        for (int wi = 0; wi < K; ++wi) {
          const auto& p = f.particles[wi];
          std::vector<std::pair<Node*, std::string>> nodes;
          nodes.emplace_back(p.tree->root.get(), "none");
          for (const auto& c : p.tree->root->children) nodes.emplace_back(c.get(), uci(c->move));
          for (const auto& item : nodes) {
            const Node* n = item.first;
            if (n->terminal) continue;
            auto obs = build_observation(n->st, n->st.side_to_move());
            const auto key_text = observation_key(obs);
            uint64_t k = 0x4F42534552564552ULL;
            for (unsigned char b : key_text) k = hash_combine(k, b);
            const auto legal = gen_.generate_legal(n->st.board(), n->st.side_to_move(), &n->st.rule_context());
            const Node* selected = nullptr;
            for (const auto& c : n->children)
              if (!selected || c->N > selected->N || (c->N == selected->N && move_key(c->move) < move_key(selected->move))) selected = c.get();
            std::printf("conflictnode root=%s world=%d depth=%d reply=%s actor=%d key=%llu weight=%.12f visits=%d legal=%d explored=%d chosen=%s actor_q=%.9f\n",
                uci(f.move).c_str(), wi, item.second == "none" ? 1 : 2, item.second.c_str(), idx(n->st.side_to_move()),
                (unsigned long long)k, p.weight, n->N, int(legal.size()), int(n->children.size()),
                selected ? uci(selected->move).c_str() : "none", n->Q());
            for (const auto& c : n->children)
              std::printf("conflictchild root=%s world=%d depth=%d reply=%s move=%s visits=%d actor_q=%.9f\n",
                  uci(f.move).c_str(), wi, item.second == "none" ? 1 : 2, item.second.c_str(),
                  uci(c->move).c_str(), c->N, -c->Q());
          }
        }
      }
      double avg = mean(f), sq = 0.0, mass = 0.0; int visits = 0;
      for (int wi = 0; wi < K; ++wi) {
        const auto& p = f.particles[wi]; double q = -p.tree->root->Q();
        mass += p.weight; sq += p.weight * q * q; visits += p.tree->root->N;
        if (cfg_.world_stats) {
          std::string uci = f.move.uci();
          uci[1] = char('0' + 9 - int(f.move.from.row));
          uci[3] = char('0' + 9 - int(f.move.to.row));
          std::printf("rootworld move=%s world=%d q=%.9f weight=%.9f\n", uci.c_str(), wi, q, p.weight);
        }
      }
      if (std::abs(mass - 1.0) > 1e-10) throw std::runtime_error("forest: action probability mass is not one");
      double sd = std::sqrt(std::max(0.0, sq - avg * avg));
      result.push_back({f.move, visits, avg, sd, avg - cfg_.lambda * sd});
    }
    std::fflush(stdout);
    return result;
  }

  std::vector<ActionStat> run(const TrueState& real, Player us,
                              uint64_t key, const IdBias* bias) {
    const auto move_started = std::chrono::steady_clock::now();
    const auto deadline = move_started + std::chrono::milliseconds(cfg_.movetime_ms);
    deadline_=deadline;
    if (cfg_.worlds <= 0 || cfg_.batch_rounds <= 0 || cfg_.nn_budget < 0 || cfg_.eval_batch_limit < 0)
      throw std::invalid_argument("mcts: invalid worlds/batch/budget");
    if (cfg_.observation_reply < 0 || cfg_.observation_reply > 2 ||
        (cfg_.observation_reply && (!cfg_.forest_root || cfg_.nn_budget <= 0 ||
         cfg_.lite_rules || !cfg_.lazy_untried || cfg_.prior_beta != 0)))
      throw std::invalid_argument("observation reply requires strict rules, action forest, hard budget, lazy untried and zero prior beta");
    if (cfg_.adaptive_reveal_pilot < 0 ||
        (cfg_.adaptive_reveal_pilot && (cfg_.adaptive_reveal_pilot >= cfg_.worlds ||
         cfg_.stratify_reveal || cfg_.stratify_slot >= 0 || cfg_.gumbel_root || cfg_.open_pawn)))
      throw std::invalid_argument("adaptive reveal: require 0 < pilot < K, full root, no fixed focal");
    if (cfg_.stratify_each_root && (cfg_.sims != 0 || cfg_.nn_budget != 0 ||
        cfg_.stratify_reveal || cfg_.adaptive_reveal_pilot || cfg_.stratify_slot >= 0 ||
        cfg_.gumbel_root || cfg_.open_pawn))
      throw std::invalid_argument("coupled per-action strata is STATIC ONLY: sims=0, no other root modes");
    if (cfg_.forest_root && (cfg_.stratify_reveal || cfg_.stratify_each_root ||
        cfg_.adaptive_reveal_pilot || cfg_.stratify_slot >= 0 || cfg_.gumbel_root ||
        cfg_.open_pawn || cfg_.truth_mode || cfg_.balanced_worlds || cfg_.minimax_backup ||
        cfg_.agg_tau > 0 || cfg_.qsearch || cfg_.reveal.any() ||
        (cfg_.nn_budget == 0 && cfg_.sims != 0)))
      throw std::invalid_argument("action forest requires plain roots and a hard nn budget (or sims=0 static check)");
    if ((cfg_.stratify_reveal || cfg_.stratify_each_root || cfg_.forest_root || cfg_.adaptive_reveal_pilot || cfg_.nn_budget > 0) &&
        (cfg_.search_mode != 0 || cfg_.prior_mode != 0 ||
         !cfg_.policy_model_path.empty() || cfg_.order_net_top != 0 ||
         cfg_.lazy_root || cfg_.opp_avg || (bias && bias->on)))
      throw std::invalid_argument("reveal/budget experiment requires plain PIMC, full root evaluation, no identity/policy/extra evals");
    if ((cfg_.stratify_reveal || cfg_.stratify_each_root || cfg_.adaptive_reveal_pilot) && (cfg_.truth_mode || cfg_.balanced_worlds))
      throw std::invalid_argument("reveal strata cannot be mixed with truth/balanced sampling");
    if(cfg_.proven_results && (cfg_.lite_rules || cfg_.forest_root || cfg_.search_mode ||
       cfg_.opp_avg || cfg_.minimax_backup || cfg_.stratify_each_root || cfg_.lazy_root ||
       cfg_.gumbel_root || cfg_.open_pawn || cfg_.adaptive_reveal_pilot || cfg_.stratify_reveal ||
       cfg_.stratify_slot>=0 || cfg_.agg_tau>0))
      throw std::invalid_argument("proven results requires legacy PIMC, strict rules, full roots, ordinary backup");
    root_us_ = us;
    root_ply_ = real.ply();
    search_scope_=cfg_.abj_search_rules?fresh_search_scope():0;
    Observation obs = build_observation(real, us);
    BeliefState belief = build_belief(rules_, obs);
    ConstrainedSampler sampler(rules_, belief, key);

    std::vector<Move> root_moves =
        gen_.generate_legal(real.board(), us, &real.rule_context());
    if (root_moves.empty()) return {};
    if (cfg_.forest_root) {
      try { return run_forest(real, us, obs, sampler, root_moves, key); }
      catch (const std::exception& e) {
        std::fprintf(stderr, "forest search error: %s\n", e.what());
        std::fflush(stderr);
        throw;
      }
    }
    // Select the focal SLOT using observable geometry only. This is a sampling
    // scheduler, not a move bonus or a claim about optimal opening play.
    Position focal;
    if (cfg_.stratify_reveal || cfg_.adaptive_reveal_pilot || cfg_.nn_budget > 0 || cfg_.world_stats) {
      double best = -1e30;
      for (const Move& m : root_moves) {
        const Piece* pc = real.board().get(m.from);
        if (!pc || pc->revealed || pc->owner != us) continue;
        if (cfg_.stratify_slot >= 0 && m.from.index() != cfg_.stratify_slot) continue;
        const Piece* target = real.board().get(m.to);
        double gain = target ? (target->revealed
            ? rules_.spec().value[pidx(target->type)] : 3.2) : 0.0;
        double score = gain + 0.25 * rules_.spec().value[pidx(rules_.fake_type(us, m.from))]
            - 0.02 * std::abs(int(m.to.col) - 4);
        if (rules_.attacked_by_revealed(real.board(), other(us), m.to)) score -= 1.92;
        if (score > best || (score == best && m.from.index() < focal.index())) {
          best = score; focal = m.from;
        }
      }
      if (cfg_.stratify_slot >= 0 && !focal.valid())
        throw std::invalid_argument("reveal focal slot is not a legal dark mover");
      sampling_.slot = focal.valid() ? focal.index() : -1;
    }
    // 揭棋棋理：开局只走暗兵（人类经验 ✓ 见 docs《揭棋心得》）
    if (cfg_.open_pawn && real.ply() < cfg_.open_pawn_plies) {
      std::vector<Move> only;
      const int pawn_row = (us == Player::RED) ? 6 : 3;   // 内部框：红兵 row6 / 黑卒 row3
      for (const Move& m : root_moves)
        if (m.from.row == pawn_row) only.push_back(m);
      if (!only.empty()) root_moves = only;
    }

    // ---- Gumbel-Top-k 根候选筛选（ICLR 2022）----
    // 均匀先验下 s(a) = g(a)，即"无放回采样 m 个动作"，
    // 从而把 K x sims 的预算集中到 m 个候选上（每候选访问数放大 44/m 倍）。
    std::map<int, double> gumbel_g;   // move_key -> s(a)
    if (cfg_.gumbel_root && root_moves.size() > 2) {
      Rng grng(splitmix64_const(key ^ 0x9E3779B97F4A7C15ULL));
      std::vector<std::pair<double, Move>> scored;
      scored.reserve(root_moves.size());
      for (const Move& m : root_moves) {
        // Gumbel(0,1) = -log(-log(U))
        double u = (double)(grng.next() >> 11) * (1.0 / 9007199254740992.0);
        if (u <= 1e-12) u = 1e-12;
        if (u >= 1.0) u = 1.0 - 1e-12;
        double g = -std::log(-std::log(u));
        scored.push_back({g, m});
      }
      std::sort(scored.begin(), scored.end(),
                [](const std::pair<double, Move>& a,
                   const std::pair<double, Move>& b) { return a.first > b.first; });
      const int keep = std::min<int>(cfg_.gumbel_m, (int)scored.size());
      root_moves.clear();
      for (int i = 0; i < keep; ++i) {
        root_moves.push_back(scored[i].second);
        gumbel_g[move_key(scored[i].second)] = scored[i].first;
      }
    }
    if (cfg_.search_mode == 1)
      return run_rollout(real, us, sampler, root_moves);
    auto t_world_start = std::chrono::steady_clock::now();

    // ---- 决定 K 个根世界 ----
    std::vector<InitialWorld> chosen;
    chosen.reserve(cfg_.worlds);
    std::vector<double> weights(cfg_.worlds, 1.0);
    if (cfg_.truth_mode) {
      for (int wi = 0; wi < cfg_.worlds; ++wi) chosen.push_back(real.truth());
    } else if (bias && bias->on) {
      Player viewer = belief.viewer;
      int opp_k = idx(other(viewer));
      std::array<std::vector<SlotProbs>, 2> P;
      for (int k = 0; k < 2; ++k) {
        P[k].resize(belief.unknown[k].size());
        for (size_t i = 0; i < belief.unknown[k].size(); ++i) {
          Position q = belief.unknown[k][i];
          P[k][i].fill(0.0f);
          bool use_net = (k == opp_k);
          if (use_net) {
            bool at_start = false;
            for (const Position& s : belief.start_squares[k])
              if (s == q) { at_start = true; break; }
            if (at_start) {
              int irow = viewer == Player::RED
                             ? q.row
                             : (VN_H - 1 - q.row);
              int vi = irow * VN_W + q.col;
              float tot = 0.0f;
              for (int t = 0; t < PT_COUNT; ++t) tot += bias->grid[vi][t];
              if (tot > 0.0f) {
                for (int t = 0; t < PT_COUNT; ++t) P[k][i][t] = bias->grid[vi][t];
              } else {
                use_net = false;
              }
            } else {
              use_net = false;
            }
          }
          if (!use_net)
            for (int t = 0; t < PT_COUNT; ++t)
              if (belief.residual[k][t] > 0) P[k][i][t] = 1.0f;  // 回退均匀
        }
      }
      if (cfg_.proposal_worlds > 0) {
        int M = cfg_.proposal_worlds;
        std::vector<WeightedWorld> props;
        props.reserve(M);
        for (int m = 0; m < M; ++m) {
          Rng pr(splitmix64_const((uint64_t)key ^ 0x70u ^
                                  (uint64_t)m * 0x9E3779B97F4A7C15ULL));
          props.push_back(sample_weighted_is(belief, P, pr));
        }
        double mx = -1e30;
        for (const auto& pw : props) mx = std::max(mx, pw.log_is);
        std::vector<double> w(M);
        double sum = 0.0;
        for (int m = 0; m < M; ++m) {
          w[m] = std::exp(props[m].log_is - mx);
          sum += w[m];
        }
        double essinv = 0.0;
        for (int m = 0; m < M; ++m) {
          double p = w[m] / sum;
          essinv += p * p;
        }
        double ess = 1.0 / essinv;
        int K = cfg_.worlds;
        double st = sum / K;
        double off = (double)(splitmix64_const((uint64_t)key ^ 0x55u) % 1000)
                       / 1000.0 * st;
        std::vector<int> picks(K);
        double acc = 0.0;
        int cm = 0;
        for (int kk = 0; kk < K; ++kk) {
          double target = off + kk * st;
          while (cm < M - 1 && acc + w[cm] < target) {
            acc += w[cm];
            cm++;
          }
          picks[kk] = cm;
        }
        std::fprintf(stderr, "[is] M=%d ESS=%.1f K=%d\n", M, ess, K);
        for (int kk = 0; kk < K; ++kk) chosen.push_back(props[picks[kk]].world);
      } else {
        for (int wi = 0; wi < cfg_.worlds; ++wi) {
          Rng pr(splitmix64_const((uint64_t)key ^ 0x70u ^
                                  (uint64_t)wi * 0x9E3779B97F4A7C15ULL));
          double dummy;
          chosen.push_back(sample_world_weighted_is(belief, P, pr, dummy));
        }
      }
    } else if (cfg_.stratify_reveal && focal.valid()) {
      RevealBatch batch = sampler.sample_reveal(us, focal, cfg_.worlds);
      sampling_.stratified = batch.stratified;
      for (int wi = 0; wi < cfg_.worlds; ++wi) {
        weights[wi] = batch.samples[wi].weight;
        chosen.push_back(std::move(batch.samples[wi].world));
      }
    } else {
      for (int wi = 0; wi < cfg_.worlds; ++wi) {
        if (cfg_.balanced_worlds)
          chosen.push_back(sampler.sample_balanced(wi, cfg_.worlds));
        else
          chosen.push_back(sampler.sample(wi));
      }
    }
    std::vector<std::unique_ptr<Tree>> trees;
    std::vector<Node*> root_eval;

    std::map<int, RevealBatch> coupled_batches;
    if (cfg_.stratify_each_root) {
      focal = Position{};
      sampling_.slot = -1;
      for (const Move& m : root_moves) {
        const Piece* pc = real.board().get(m.from);
        if (!pc || pc->revealed || pc->owner != us) continue;
        if (!coupled_batches.count(m.from.index()))
          coupled_batches.emplace(m.from.index(), sampler.sample_reveal_coupled(us, m.from, cfg_.worlds));
        if (coupled_batches.at(m.from.index()).stratified) {
          ++sampling_.stratified_root_actions;
          sampling_.stratified = true;
        }
      }
    }



    for(size_t wi=0;wi<chosen.size();++wi){
      uint64_t h=1469598103934665603ULL;
      for(int side=0;side<2;++side)for(int sq=0;sq<N_SQ;++sq){
        h^=uint64_t(int(chosen[wi].t[side][sq])+2);h*=1099511628211ULL;
      }
      std::printf("diagparticle world=%d fingerprint=%llu weight=%.17g\n",int(wi),(unsigned long long)h,weights[wi]);
    }
    std::vector<double> shared_policy(root_moves.size(),1.0/root_moves.size());
    if(root_policy_) {
      auto t0=std::chrono::steady_clock::now();
      std::vector<ValueInput> inputs;std::vector<int> actions;std::vector<bool> dark;
      for(const auto& w:chosen){auto s=instantiate(rules_,w,obs);inputs.push_back(build_search_value_input(s,us,cfg_.mask_true));}
      for(const auto& m:root_moves){
        int f=(us==Player::RED?m.from.row:9-m.from.row)*9+m.from.col;
        int t=(us==Player::RED?m.to.row:9-m.to.row)*9+m.to.col;
        actions.push_back(f*90+t);dark.push_back(!real.board().get(m.from)->revealed);
      }
      shared_policy=root_policy_probabilities(root_policy_->PredictRootBatch(inputs),actions,dark,int(inputs.size()),cfg_.root_policy_mode==2,cfg_.root_policy_mix);
      auto us_elapsed=std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now()-t0).count();
      double entropy=0;for(double p:shared_policy)if(p>0)entropy-=p*std::log(p);
      std::fflush(stdout);
      std::fprintf(stderr,"[rootpolicy] mode=%d worlds=%d us=%lld mix=%.3f entropy=%.6f\n",cfg_.root_policy_mode,int(inputs.size()),(long long)us_elapsed,cfg_.root_policy_mix,entropy);
    }
    // ---- 构建 K 个采样世界 + 根后继（一次性大批量预评估）----
    auto t_root_start = std::chrono::steady_clock::now();
    auto build_trees = [&](int begin, int end) {
    for (int wi = begin; wi < end; ++wi) {
      InitialWorld w = chosen[wi];
      TrueState concrete = instantiate(rules_, w, obs);
      auto root = std::make_unique<Node>(std::move(concrete), Move{});
      root->bound_enabled=cfg_.rule_bounds;root->search_scope=search_scope_;
      Tree* tree =
          new Tree(std::move(root),
                   splitmix64_const(key ^ 0x9E37u ^ (wi * 0x85EBCA77u)));
      std::unique_ptr<Tree> th(tree);
      th->weight = weights[wi];
      // 根的初始子节点先验：启用策略网时用策略分（每个世界一次推理 ✓）
      std::vector<float> root_prior;
      if (cfg_.prior_mode >= 1 && (cfg_.prior_depth < 0 || cfg_.prior_depth >= 0))
        root_prior = policy_scores(tree->root->st, root_moves);
      size_t root_i = 0;
      std::map<int, std::unique_ptr<TrueState>> coupled_states;
      for (const Move& m : root_moves) {
        const size_t cur_i = root_i++;
        TrueState cs = tree->root->st;
        double action_weight = 1.0 / cfg_.worlds;
        if (cfg_.stratify_each_root) {
          auto batch = coupled_batches.find(m.from.index());
          if (batch != coupled_batches.end()) {
            auto& cached = coupled_states[m.from.index()];
            if (!cached) cached = std::make_unique<TrueState>(
                instantiate(rules_, batch->second.samples[wi].world, obs));
            cs = *cached;
            action_weight = batch->second.samples[wi].weight;
          }
        }
        // evaluate_terminal=false：终局改由 finish_node() 唯一一次生成的结果推导
        const bool ok = cfg_.lite_rules ? cs.apply_lite(m)
                                        : cs.apply(m, /*evaluate_terminal=*/false);
        if (!ok) continue;
        auto ch = std::make_unique<Node>(std::move(cs), m);
        ch->sample_weight = action_weight;
        ch->root_policy_p = shared_policy[cur_i];
        ch->parent = tree->root.get();
        ch->path_hash = tree->root->path_hash * 1000003ULL ^
                        (uint64_t)(uint32_t)move_key(m);
        // 只要启用了策略先验就记录 hp（beta 在 PUCT 里使用）；
        // 旧代码要求 prior_beta>0 才赋值，而 prior_beta 默认 0 且没有开关，
        // 导致策略先验从未生效（实测访问分布始终完全均匀，归一化熵 0.999）。
        if (cfg_.prior_mode >= 1 || cfg_.prior_beta > 0.0)
          ch->hp = (cur_i < root_prior.size())
                       ? root_prior[cur_i]
                       : heuristic_prior(rules_, tree->root->st, m);
        ch->terminal = ch->st.result() != GameResult::ONGOING;
        finish_node(ch.get(), tree->rng);
        Node* cp = ch.get();
        tree->child_by_key[move_key(m)] = cp;
        tree->root->children.push_back(std::move(ch));
        if (cp->terminal)
          backprop_opp(cp, terminal_value(*cp));  // 终局精确价值，只记一次
        else if(cp->search_value.active()){
          cp->neural_ready=true;cp->diagnostic_initial_value=cp->search_value.value(search_scope_);
          ++abj_cutoffs_;backprop_opp(cp,cp->diagnostic_initial_value);
        }
        else if (!cfg_.lazy_root)
          root_eval.push_back(cp);   // ★ lazy_root 时不预评估：留给 PUCT 首访时批量评估 ✓
      }
      if(cfg_.proven_results && tree->root->children.size()!=root_moves.size())
        throw std::runtime_error("incomplete proof root legal set");
      tree->root->untried_ready = true; // all root legal moves now attached
      if(cfg_.proven_results)refresh_proof(tree->root.get());
      trees.push_back(std::move(th));
    }
    };

    // [evaluations, depth sum, maximum depth, terminal expansions]
    std::map<int,std::array<long long,4>> diag_counts;
    auto diag_record=[&](Node* n,bool terminal){
      int depth=0;Node* edge=n;
      for(Node* p=n;p->parent;p=p->parent){++depth;edge=p;}
      auto& d=diag_counts[move_key(edge->move)];
      if(terminal)++d[3];else{++d[0];d[1]+=depth;d[2]=std::max(d[2],(long long)depth);}
    };
    auto flush = [&](std::vector<Node*>& nodes) {
      if (nodes.empty()) return;
      if (cfg_.nn_budget > 0 && nn_evals_+actor_evals_ + int(nodes.size()) > cfg_.nn_budget)
        throw std::runtime_error("nn budget smaller than full root evaluation or pending batch");
      std::vector<ValueInput> x;
      x.reserve(nodes.size());
      for (Node* n : nodes){
        diag_record(n,false);
        x.push_back(build_search_value_input(n->st, n->st.side_to_move(), cfg_.mask_true));
      }
      dump_leaves(nodes, x);
      auto t0 = std::chrono::steady_clock::now();
      std::vector<float> v;
      if (cfg_.eval_batch_limit > 0 && int(x.size()) > cfg_.eval_batch_limit) {
        v.reserve(x.size());
        for (size_t start = 0; start < x.size(); start += cfg_.eval_batch_limit) {
          size_t end = std::min(x.size(), start + size_t(cfg_.eval_batch_limit));
          std::vector<ValueInput> part(x.begin() + start, x.begin() + end);
          auto values = eval_.PredictBatch(part);
          v.insert(v.end(), values.begin(), values.end());
        }
      } else {
        v = eval_.PredictBatch(x);
      }
      auto t1 = std::chrono::steady_clock::now();
      nn_us_ += std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0)
                    .count();
      nn_evals_ += static_cast<int>(nodes.size());
      for (size_t i = 0; i < nodes.size(); ++i) {
        float vv = v[i];
        // 揭棋软性偏置：按公开信息给评估加一个位置相关的偏置
        if (cfg_.reveal.any()) {
          const RevealFeatures rf = make_reveal_features(
              nodes[i]->st, nodes[i]->st.side_to_move(), int(vv * 800.0f));
          vv += float(reveal_bonus(cfg_.reveal, rf) / cfg_.reveal_scale);
        }
        if (cfg_.qsearch) {
          double g = qsearch_gain(rules_, nodes[i]->st, cfg_.qsearch_depth);
          // 折算：clamp 到 [-1,1] 避免子力爆炸项压过网络
          double dv = g * cfg_.qsearch_scale;
          if (dv > 1.0) dv = 1.0;
          if (dv < -1.0) dv = -1.0;
          vv = static_cast<float>(vv + dv);
          if (vv > 1.0f) vv = 1.0f;
          if (vv < -1.0f) vv = -1.0f;
        }
        nodes[i]->raw_cnn_value = vv;
        if(cfg_.leaf_rule_plies && leaf_rule_nodes_<cfg_.leaf_rule_total_nodes &&
           (cfg_.movetime_ms<=0 || std::chrono::steady_clock::now()<deadline)){
          int remaining=int(std::min((long long)cfg_.leaf_rule_nodes,cfg_.leaf_rule_total_nodes-leaf_rule_nodes_)),used=0;
          auto b=verify_rule_horizon(rules_,nodes[i]->st,cfg_.leaf_rule_plies,remaining,used);
          leaf_rule_nodes_+=used;++leaf_rule_calls_;
          nodes[i]->leaf_bound=b;
          float adjusted=std::clamp(vv,float(b.lower),float(b.upper));
          if(adjusted!=vv)++leaf_rule_clips_;
          vv=adjusted;
        }else if(cfg_.leaf_rule_plies)++leaf_rule_skips_;
        nodes[i]->diagnostic_initial_value = vv;
        nodes[i]->neural_ready = true;
        backprop_opp(nodes[i], vv);
      }
      nodes.clear();
    };
    if (cfg_.adaptive_reveal_pilot > 0) {
      const int pilot = cfg_.adaptive_reveal_pilot;
      sampling_.pilot_worlds = pilot;
      build_trees(0, pilot);
      flush(root_eval);
      // Rank actions using the pilot only. A variance score on contrasts to
      // the other leading actions schedules a dark SOURCE, not an identity
      // prediction. It does not prove that source causes all observed noise.
      std::vector<std::pair<double, int>> ranking;
      for (int mi = 0; mi < int(root_moves.size()); ++mi) {
        double mean = 0.0;
        for (int wi = 0; wi < pilot; ++wi)
          mean -= trees[wi]->child_by_key.at(move_key(root_moves[mi]))->Q() / pilot;
        ranking.push_back({mean, mi});
      }
      std::sort(ranking.begin(), ranking.end(), [&](const auto& a, const auto& b) {
        if (a.first != b.first) return a.first > b.first;
        return move_key(root_moves[a.second]) < move_key(root_moves[b.second]);
      });
      const int shortlist = std::min(4, int(ranking.size()));
      focal = Position{};
      double best_variance = -1.0;
      for (int rank = 0; rank < shortlist; ++rank) {
        const Move& m = root_moves[ranking[rank].second];
        const Piece* pc = real.board().get(m.from);
        if (!pc || pc->revealed || pc->owner != us || shortlist < 2) continue;
        double sum = 0.0, sq = 0.0;
        for (int wi = 0; wi < pilot; ++wi) {
          double contrast = -trees[wi]->child_by_key.at(move_key(m))->Q();
          for (int other_rank = 0; other_rank < shortlist; ++other_rank) {
            if (other_rank == rank) continue;
            const Move& rival = root_moves[ranking[other_rank].second];
            contrast += trees[wi]->child_by_key.at(move_key(rival))->Q() / (shortlist - 1);
          }
          sum += contrast; sq += contrast * contrast;
        }
        double variance = std::max(0.0, sq / pilot - (sum / pilot) * (sum / pilot));
        if (variance > best_variance) {
          best_variance = variance; focal = m.from;
          sampling_.focal_candidate_rank = rank + 1;
          sampling_.pilot_gap_variance = variance;
        }
      }
      sampling_.slot = focal.valid() ? focal.index() : -1;
      if (focal.valid()) {
        RevealBatch batch = sampler.sample_reveal_after_pilot(us, focal, cfg_.worlds, pilot);
        sampling_.stratified = batch.stratified;
        for (int wi = 0; wi < cfg_.worlds; ++wi) {
          chosen[wi] = std::move(batch.samples[wi].world);
          weights[wi] = batch.samples[wi].weight;
        }
        for (int wi = 0; wi < pilot; ++wi) trees[wi]->weight = weights[wi];
      }
      // No eligible source in shortlist: retain the original K IID worlds.
      build_trees(pilot, cfg_.worlds);
      flush(root_eval);
    } else {
      build_trees(0, cfg_.worlds);
      flush(root_eval);
    }
    if (focal.valid()) {
      for (int t = 0; t < PT_COUNT; ++t)
        if (belief.residual[idx(us)][t] > 0) ++sampling_.possible_types;
      for (const auto& w : chosen) ++sampling_.counts[pidx(w.t[idx(us)][focal.index()])];
      for (int c : sampling_.counts) if (c > 0) ++sampling_.covered_types;
    }
    double weight_sum = 0.0, weight_sq = 0.0;
    for (double w : weights) { weight_sum += w; weight_sq += w * w; }
    sampling_.weight_ess = weight_sum * weight_sum / weight_sq;


    for(size_t mi=0;mi<root_moves.size();++mi){
      const Move& m=root_moves[mi];double sum=0;int visits=0;
      for(auto& th:trees){Node* c=th->child_by_key.at(move_key(m));sum-=th->weight*c->Q();visits+=c->N;}
      std::string u=m.uci();u[1]=char('0'+9-int(m.from.row));u[3]=char('0'+9-int(m.to.row));
      std::printf("diagroot move=%s initial=%.17g prior=%.17g initial_visits=%d dark=%d\n",u.c_str(),sum/weight_sum,shared_policy[mi],visits,int(!real.board().get(m.from)->revealed));
    }
    auto t_puct_start = std::chrono::steady_clock::now();

    // ---- 每个世界内部 PUCT 精化 ----
    // batch_rounds > 1 时，连续做 R 轮选择/展开再一次性推理：
    // 原来每轮只凑到 ≤K 个叶子（K=12），单次批量固定开销主导（实测 sims=96 时约 96 次批量）。
    // 多轮收集后批量变为 R*K，明显摊薄开销。同批次内用【虚拟损失】避免重复走同一条线。
    auto apply_virtual = [](Node* n) {
      for (Node* c = n; c; c = c->parent) c->N += 1;
      n->W += -1.0;
    };
    auto undo_virtual = [](Node* n) {
      n->W -= -1.0;
      for (Node* c = n; c; c = c->parent) c->N -= 1;
    };
    const int rounds = cfg_.nn_budget > 0 ? cfg_.nn_budget : cfg_.sims;
    for (int rnd = 0; rnd < rounds; rnd += cfg_.batch_rounds) {
      // Finish full root evaluation and complete batches; never leave virtual losses.
      if (cfg_.movetime_ms > 0 && std::chrono::steady_clock::now() >= deadline) break;
      if (cfg_.nn_budget > 0 && nn_evals_+actor_evals_ >= cfg_.nn_budget) break;
      std::vector<Node*> leaf_eval;
      int wave_expansions=0;
      int reps = std::min(cfg_.batch_rounds, rounds - rnd);
      for (int r = 0; r < reps; ++r) {
        for (auto& th : trees) {
          if (cfg_.nn_budget > 0 && nn_evals_+actor_evals_ + int(leaf_eval.size()) >= cfg_.nn_budget) break;
          Node* forced=nullptr;
          if(cfg_.global_root){
            std::vector<std::vector<RootCell>> cells;
            std::vector<double> weights;
            for(const auto& t:trees){std::vector<RootCell> row;
              for(const auto& m:root_moves){auto* c=t->child_by_key.at(move_key(m));row.push_back({-c->Q(),c->N,cfg_.abj_search_rules?c->closed():solved(c->proof)});}
              cells.push_back(row);weights.push_back(t->weight);
            }
            int w=int(&th-&trees[0]);int a=global_root_action(cells,weights,w,rnd+r);
            if(a<0)continue;forced=th->child_by_key.at(move_key(root_moves[a]));++global_choices_;
          }
          pending_budget_=int(leaf_eval.size());
          Node* node = select(th.get(),forced);
          if (!node) continue;  // 整棵树已解（全终局）
          if(cfg_.nn_budget>0 && nn_evals_+actor_evals_+int(leaf_eval.size())>=cfg_.nn_budget)break;
          Node* child = expand(th.get(), node);
          if (!child) continue;
          ++wave_expansions;
          if (child->terminal) {
            diag_record(child,true);
            backprop_opp(child, terminal_value(*child));
          } else if(child->search_value.active()){
            child->neural_ready=true;child->diagnostic_initial_value=child->search_value.value(search_scope_);
            ++abj_cutoffs_;backprop_opp(child,child->diagnostic_initial_value);
          } else {
            if (reps > 1) apply_virtual(child);
            leaf_eval.push_back(child);
          }
        }
      }
      if (reps > 1)
        for (Node* n : leaf_eval) undo_virtual(n);
      flush(leaf_eval);  // 批量：R * K 个叶子一次推理
      // An empty policy wave does not certify exhaustion.
      if(!wave_expansions && !cfg_.actor_plies)break;
      if(cfg_.proven_results){
        bool all_solved=true;
        for(const auto& th:trees)for(const auto& c:th->root->children)
          if(!solved(c->proof))all_solved=false;
        if(all_solved)break; // completed batches: no outstanding virtual visits
      }
    }

    auto t_agg_start = std::chrono::steady_clock::now();

    // ---- 跨世界聚合（mean - lambda*std，风险敏感）----
    std::vector<ActionStat> stats;
    int max_vis = 1;   // Gumbel: sigma(Q) 里的 max_visits（跨世界取最大访问）
    if (cfg_.gumbel_root) {
      for (auto& th : trees) {
        for (auto& ch : th->root->children) {
          int v = (int)ch->N;
          if (v > max_vis) max_vis = v;
        }
      }
    }
    for (const Move& m : root_moves) {
      int mk = move_key(m);
      double sum = 0, sq = 0, mass = 0;
      double total_weight = 0;
      int cnt = 0, vis = 0;
      for (auto& th : trees) {
        auto it = th->child_by_key.find(mk);
        if (it == th->child_by_key.end() || it->second->N == 0) continue;
        double q;
        if (cfg_.minimax_backup && !it->second->children.empty()) {
          // 极小极大：该根着法之后轮到对手，对手会挑【最不利于我方】的应着。
          // 子节点 g 的行棋方是我方，故 g->Q() 已是"我方视角"的价值，直接取 min。
          double worst = 1e30;
          for (const auto& g : it->second->children) {
            double v = g->Q();
            if (v < worst) worst = v;
          }
          q = worst;
        } else {
          q = -it->second->Q();  // 换成根行棋方视角
        }
        const double world_weight = cfg_.stratify_each_root ? it->second->sample_weight : th->weight;
        sum += world_weight * q;
        sq += world_weight * q * q;
        total_weight += world_weight;
        if (cfg_.world_stats) {
          std::string uci = m.uci();
          uci[1] = char('0' + 9 - int(m.from.row));
          uci[3] = char('0' + 9 - int(m.to.row));
          std::printf("rootworld move=%s world=%d q=%.9f weight=%.9f\n",
                      uci.c_str(), int(&th - &trees[0]), q, world_weight);
        }
        // AB-JChess V11：mass 域 = 归一化（除以端点 E）的 tanh(score/2τ)。
        // ★适配要点：他们的输入是【分数】（与优势近似线性），而我们的 q 是网络 tanh
        // 输出、【本身已经饱和】。所以必须先乘 A=360.835（引擎原生胜率-分数刻度）
        // 做 atanh 反变换回到分数域，才是他们算子的定义域；否则是双重饱和 ✗。
        // 合并后等价于 tanh(A·atanh(q)/2τ)。
        if (cfg_.agg_tau > 0.0) {
          const double A = 360.83524;              // 引擎 FlipWinrateScaling
          const double T2 = cfg_.agg_tau * 2000.0; // 还原成他们的 2τ
          double qc = std::clamp(q, -0.999999, 0.999999);
          mass += world_weight * std::tanh(A * std::atanh(qc) / T2);
        }
        cnt++;
        vis += it->second->N;
      }
      if (cnt == 0) continue;
      double mean = sum / total_weight;
      double var = std::max(0.0, sq / total_weight - mean * mean);
      double sd = std::sqrt(var);
      // 跨世界聚合。两种模式：
      //   ① 默认（agg_tau <= 0）：mean − lambda·std（风险敏感线性聚合）
      //   ② 启用 agg_tau > 0：AB-JChess V11 的 tanh 质量聚合（源码逐位等价）
      //        mass   = mean( tanh(q / (2τ)) )
      //        result = 2τ · atanh(mass)
      //      其中 2τ 用【我们的单位】表示：他们把分数刻度定在 ±2000，
      //      部署 τ=5000/9≈555.5556 ⇒ 2τ=1111.111 ⇒ 换到我们 [-1,1] 的刻度上
      //      就是 1111.111/2000 = 0.555556。这个 τ 已用 sha256 验证：
      //      0.2c 包里两张查表与该 τ 的解析输出【逐位相同】。
      //      注意 agg_tau <= 0 时必须与旧路径逐位一致（零权重=原引擎）。
      double sc;
      if (cfg_.agg_tau > 0.0) {
        // AB-JChess V11 的 tanh 质量聚合（源码等价，τ 已用 0.2c 包 sha256 验证）：
        //   E = tanh(SCORE_MAX/2τ)；mass = 950·tanh(s/2τ)/E；result = 2τ·atanh((mass/950)·E)
        // 在归一化质量域（±1）里等价于：
        //   u_i = tanh(v_i/K)/E ；u = mean(u_i) ；sc = K·atanh(u·E)
        // 其中 K = 2τ 在本刻度下的值（作者部署 τ=5000/9 ⇒ K = 1111.111/2000 = 0.5555556）。
        // 数学含义：这是"在胜率空间取平均"的单调重标定 —— 把极端世界压向和棋，
        // 对均值≈0 的对称分布严格不变（全体一致时恒等，可自检）。
        // E 不硬编码：E = tanh(SCORE_MAX/2τ)，而 SCORE_MAX/2τ 在本刻度下正是 1/K。
        const double E = std::tanh(1.0 / cfg_.agg_tau);
        const double A2 = 360.83524;
        const double T22 = cfg_.agg_tau * 2000.0;
        double u = std::clamp(mass / total_weight / E, -0.999999, 0.999999);
        // 反变换：mass → (分数/2τ) → 分数 → 回到 q 的胜率刻度
        sc = std::tanh(T22 * std::atanh(u * E) / A2);
      } else {
        sc = mean - cfg_.lambda * sd;
      }
    if (cfg_.gumbel_root && !gumbel_g.empty()) {
      auto git = gumbel_g.find(move_key(m));
      if (git != gumbel_g.end()) {
        // 论文中的单调变换：sigma(Q) = (c_visit + max_visits) * c_scale * Q
        double sigma = (cfg_.gumbel_c_visit + (double)max_vis) *
                       cfg_.gumbel_c_scale * mean;
        sc = git->second + sigma;
      }
    }
    // 揭棋软性偏置：暗子安静着法的安全性加成（只影响优先级，不砍着法）
    if (cfg_.reveal.quiet_enabled() && is_quiet_dark_move(real, m)) {
      const QuietSafety qs = reveal_quiet_safety(real, us, m);
      const QuietRevealFeatures qf =
          make_quiet_reveal_features(real, us, qs, int(mean * 800.0));
      sc += reveal_quiet_bonus(cfg_.reveal, qf) / cfg_.reveal_scale;
    }

    auto d=diag_counts[mk];
    std::string du=m.uci();du[1]=char('0'+9-int(m.from.row));du[3]=char('0'+9-int(m.to.row));
    std::printf("diagfinal move=%s mean=%.17g sd=%.17g score=%.17g visits=%d evals=%lld depthsum=%lld maxdepth=%lld terminals=%lld\n",du.c_str(),mean,sd,sc,vis,d[0],d[1],d[2],d[3]);
    double distance=-1;
    if(cfg_.rule_bounds && (mean==1. || mean==-1.)){
      double sum_distance=0;bool known=true;
      for(const auto& th:trees){auto* c=th->child_by_key.at(mk);
        if(c->bound.lower!=c->bound.upper || -c->bound.lower!=mean || c->bound.distance<0){known=false;break;}
        sum_distance+=th->weight*(c->bound.distance+1);
      }
      if(known)distance=sum_distance/total_weight;
    }
    stats.push_back({m, vis, mean, sd, sc,distance});
    }

    // No node mutations or extra evaluations: inspect completed trees.
    std::map<int,std::array<long long,8>> widths;
    for(auto& th:trees){
      std::vector<std::pair<Node*,int>> stack{{th->root.get(),0}};
      while(!stack.empty()){
        auto entry=stack.back();stack.pop_back();Node* n=entry.first;int depth=entry.second;
        auto& d=widths[depth];++d[0];if(!n->terminal)++d[1];
        d[2]+=n->untried.size();d[3]+=n->children.size();
        d[4]+=n->untried.size()+n->children.size();
        if(!n->terminal && !n->untried.empty() && !n->children.empty())++d[5];
        if(!n->terminal && n->untried.empty() && !n->children.empty())++d[6];
        if(!n->terminal && n->children.empty())++d[7];
        for(auto& child:n->children)stack.push_back({child.get(),depth+1});
      }
    }
    for(const auto& entry:widths){int depth=entry.first;const auto& d=entry.second;const auto stops=diag_width_stops_[depth];
      std::printf("diagwidth depth=%d nodes=%lld nonterminal=%lld remaining=%lld expanded=%lld legal=%lld partial=%lld full=%lld childless=%lld expansion_stops=%lld stops_with_existing_child=%lld\n",depth,d[0],d[1],d[2],d[3],d[4],d[5],d[6],d[7],stops[0],stops[1]);
    }

    long long ready_nodes=0;
    for(auto& th:trees){
      std::vector<Node*> todo{th->root.get()};
      while(!todo.empty()){
        Node* n=todo.back();todo.pop_back();
        if(n->N<0 || !std::isfinite(n->W))throw std::runtime_error("invalid visit/value accounting");
        if(n->parent && !n->terminal && !n->search_value.active()){
          if(!n->neural_ready)throw std::runtime_error("unflushed leaf");
          ++ready_nodes;
        }
        for(auto& c:n->children)todo.push_back(c.get());
      }
    }
    if(ready_nodes!=nn_evals_)throw std::runtime_error("node/evaluation accounting mismatch");
    std::printf("diagpw coefficient=%.3f ready_only=%d partial_descents=%lld pending_skips=%lld forced_expansions=%lld ready_nodes=%lld\n",
      cfg_.internal_widen,int(cfg_.internal_ready_only),diag_partial_descents_,diag_pending_skips_,diag_forced_expansions_,ready_nodes);
    std::printf("diagadaptive mode=%d breadth=%lld tactical=%lld quiet=%lld\n",
      cfg_.adaptive_internal,diag_adaptive_breadth_,diag_adaptive_tactical_,diag_adaptive_quiet_);
    std::printf("architecture bounds=%d global=%d actor_plies=%d actor_evals=%d actor_hits=%d actor_fallbacks=%d actor_scored=%d actor_worlds=%d actor_deferrals=%d actor_key_builds=%d actor_node_hits=%d global_choices=%lld leaf_calls=%lld leaf_nodes=%lld leaf_clips=%lld leaf_skips=%lld total_nn=%d\n",
      int(cfg_.rule_bounds),int(cfg_.global_root),cfg_.actor_plies,actor_evals_,actor_hits_,actor_fallbacks_,actor_scored_,actor_worlds_used_,actor_deferrals_,actor_key_builds_,actor_node_hits_,global_choices_,leaf_rule_calls_,leaf_rule_nodes_,leaf_rule_clips_,leaf_rule_skips_,nn_evals_+actor_evals_);
    const char* bound_path=std::getenv("JIEQI_BOUND_AUDIT");
    if(bound_path){FILE* f=std::fopen(bound_path,"wb");if(!f)throw std::runtime_error("bound audit open");
      auto uci=[](const Move& m){auto s=m.uci();s[1]=char('0'+9-m.from.row);s[3]=char('0'+9-m.to.row);return s;};
      for(size_t w=0;w<trees.size();++w){std::vector<std::pair<Node*,std::string>> todo{{trees[w]->root.get(),""}};
        while(!todo.empty()){auto entry=todo.back();todo.pop_back();auto* n=entry.first;
          std::fprintf(f,"{\"world\":%d,\"path\":\"%s\",\"lower\":%d,\"upper\":%d,\"distance\":%d,\"witness\":%d,\"raw\":%.17g,\"effective\":%.17g,\"no_progress\":%d,\"repeat\":%d,\"leaf_lower\":%d,\"leaf_upper\":%d,\"leaf_distance\":%d,\"cnn\":%.17g,\"backed_initial\":%.17g}\n",
            int(w),entry.second.c_str(),n->bound.lower,n->bound.upper,n->bound.distance,n->bound.witness,n->N?n->W/n->N:0,n->Q(),n->st.no_progress(),n->st.repetition_count(n->st.public_hash()),n->leaf_bound.lower,n->leaf_bound.upper,n->leaf_bound.distance,n->raw_cnn_value,n->diagnostic_initial_value);
          for(auto& c:n->children)todo.push_back({c.get(),entry.second.empty()?uci(c->move):entry.second+"_"+uci(c->move)});
        }}std::fclose(f);}
    std::printf("abjsearch enabled=%d queries=%lld cutoffs=%lld scope=%llu\n",int(cfg_.abj_search_rules),abj_queries_,abj_cutoffs_,(unsigned long long)search_scope_);
    export_proof_audit(trees);
    auto t_end = std::chrono::steady_clock::now();
    std::fflush(stdout);  // keep stderr timing out of partial protocol lines
    auto ms = [](auto a, auto b) {
      return std::chrono::duration_cast<std::chrono::milliseconds>(b - a).count();
    };
    std::fprintf(stderr,
                 "[timing] world=%lld rootbuild=%lld rootflushincl puct=%lld "
                 "agg=%lld total=%lld (nn_evals=%d)\n",
                 (long long)ms(t_world_start, t_root_start),
                 (long long)ms(t_root_start, t_puct_start),
                 (long long)ms(t_puct_start, t_agg_start),
                 (long long)ms(t_agg_start, t_end),
                 (long long)ms(t_world_start, t_end), nn_evals_);
    if (cfg_.opp_avg && std::getenv("JIEQI_OPP_DEBUG")) {
      std::fprintf(stderr,
                   "[opp-avg] hit=%ld miss=%ld big(|d|>0.05)=%ld mean|d|=%.4f "
                   "table=%zu\n",
                   opp_hit_, opp_miss_, opp_big_,
                   opp_hit_ ? opp_delta_ / opp_hit_ : 0.0, opp_stat_.size());
    }
    return stats;
  }

  int64_t nn_us() const { return nn_us_; }
  int nn_evals() const { return nn_evals_; }
  const SamplingStat& sampling() const { return sampling_; }

 private:
  // ---- 离线数据生产：导出搜索中评估过的叶子局面 ----
  // 输出两份配套文件：<prefix>.bin（JQVN，真身填充 planes，label 占位 0）
  //                  <prefix>.fen（每行一个真实棋盘 FEN，供 Pika 打标签）
  // 二者行序严格一一对应；打标签脚本按行回填 label。
  void dump_leaves(const std::vector<Node*>& nodes,
                   const std::vector<ValueInput>& x) {
    if (cfg_.dump_leaves_prefix.empty() || cfg_.dump_leaves_cap <= 0) return;
    if (dumped_ >= cfg_.dump_leaves_cap) return;
    if (!dump_bin_) {
      dump_bin_.reset(std::fopen((cfg_.dump_leaves_prefix + ".bin").c_str(), "wb"));
      dump_fen_.reset(std::fopen((cfg_.dump_leaves_prefix + ".fen").c_str(), "w"));
      if (!dump_bin_ || !dump_fen_) { dump_bin_.reset(); dump_fen_.reset(); return; }
      const uint32_t ver = 1, ch = VN_CH, hh = 10, ww = 9;
      const uint64_t zero = 0;
      std::fwrite("JQVN", 1, 4, dump_bin_.get());
      std::fwrite(&ver, 4, 1, dump_bin_.get());
      std::fwrite(&ch, 4, 1, dump_bin_.get());
      std::fwrite(&hh, 4, 1, dump_bin_.get());
      std::fwrite(&ww, 4, 1, dump_bin_.get());
      std::fwrite(&zero, 8, 1, dump_bin_.get());
    }
    for (size_t i = 0; i < nodes.size() && dumped_ < cfg_.dump_leaves_cap; ++i) {
      Node* n = nodes[i];
      const uint64_t seed = 0;              // 占位：打标签脚本按行对应，不需要种子
      const uint32_t gid = 0;
      const uint16_t ply = (uint16_t)std::min<int>(n->st.ply(), 65535);
      const uint8_t side = n->st.side_to_move() == Player::RED ? 0 : 1;
      const uint8_t pad = 0;
      const float lab = 0.0f;               // 占位，打标签后回填
      std::fwrite(&seed, 8, 1, dump_bin_.get());
      std::fwrite(&gid, 4, 1, dump_bin_.get());
      std::fwrite(&ply, 2, 1, dump_bin_.get());
      std::fwrite(&side, 1, 1, dump_bin_.get());
      std::fwrite(&pad, 1, 1, dump_bin_.get());
      std::fwrite(&lab, 4, 1, dump_bin_.get());
      unsigned char buf[VN_SIZE];
      for (int k = 0; k < VN_SIZE; ++k) {
        int b = (int)(x[i][k] + 0.5f);
        buf[k] = (unsigned char)(b < 0 ? 0 : (b > 255 ? 255 : b));
      }
      std::fwrite(buf, 1, VN_SIZE, dump_bin_.get());
      std::string f = true_fen(n->st);
      std::fwrite(f.data(), 1, f.size(), dump_fen_.get());
      std::fputc('\n', dump_fen_.get());
      ++dumped_;
    }
    std::fflush(dump_bin_.get());
    std::fflush(dump_fen_.get());
    // 回填记录数（头部第 20 字节起 8 字节）
    if (dump_bin_) {
      long pos = std::ftell(dump_bin_.get());
      std::fseek(dump_bin_.get(), 20, SEEK_SET);
      uint64_t cnt = (uint64_t)dumped_;
      std::fwrite(&cnt, 8, 1, dump_bin_.get());
      std::fseek(dump_bin_.get(), pos, SEEK_SET);
    }
  }

  struct FileCloser { void operator()(std::FILE* f) const { if (f) std::fclose(f); } };
  std::unique_ptr<std::FILE, FileCloser> dump_bin_, dump_fen_;
  int dumped_ = 0;

  // 生成未展开着法并据此判定终局。
  // 性能要点：apply(m, evaluate_terminal=true) 内部会再调一次 generate_legal，
  // 于是每个节点会生成两遍合法着法（实测各约 100us，是每节点 0.35ms 的主要来源）。
  // 改为 apply(..., false) + 由这里【唯一一次】生成的结果推导终局（无合法着法=将死/困毙），
  // 语义完全等价。
  void finish_node(Node* node, Rng& rng) {
    // A deferred draw is provisional until mate/stalemate has been checked.
    // Reuse this legal set rather than generating it twice at a terminal leaf.
    const auto result = node->st.result();
    if (result != GameResult::RED_WIN && result != GameResult::BLACK_WIN) {
      prepare_untried(node, node->st, rng);
      node->st.finalize_terminal_from_legal(!node->untried.empty());
    }
    if(cfg_.adaptive_internal){
      node->adaptive_dark=0;
      for(const auto& p:node->st.board().cells())
        if(p.present && !p.revealed)++node->adaptive_dark;
      node->adaptive_depth=node->parent?node->parent->adaptive_depth+1:0;
      node->adaptive_checked=rules_.in_check(node->st.board(),node->st.side_to_move());
      const Piece* target=node->parent?node->parent->st.board().get(node->move.to):nullptr;
      node->adaptive_capture=target && target->present;
    }
    node->bound_enabled=cfg_.rule_bounds;
    node->untried_ready = true;
    node->terminal = node->st.result() != GameResult::ONGOING;
    node->search_scope=search_scope_;
    if(cfg_.abj_search_rules && !node->terminal){
      int depth=node->st.ply()-root_ply_;
      // ABJ's finite internal search horizon is 246. Deeper nodes retain CNN.
      if(depth>0 && depth<246){
        auto p=node->st.rule_context().native_abj;
        if(!p)throw std::runtime_error("missing per-node ABJ history");
        auto j=p->search_judgment(depth);++abj_queries_;
        node->search_value=ScopedSearchValue::from_abj(j.judged,j.value,search_scope_,depth);
        if(node->search_value.active()){node->untried.clear();node->untried_prior.clear();}
      }
    }
    if (node->terminal) {
      node->untried.clear();
      node->untried_prior.clear();
    }
  }

  // Defensive compatibility for existing callers; finish_node normally makes
  // every newly created node ready before its first evaluation.
  void ensure_untried(Node* node, Rng& rng) {
    if (node->untried_ready) return;
    finish_node(node, rng);
  }

  // 生成某节点的未展开着法表。order_untried=false 时打乱（传统 MCTS 随机展开）；
  // =true 时按公开启发式先验【升序】排列——expand() 从尾部 pop，故尾部即最有希望的着法。
  void prepare_untried(Node* node, const TrueState& s, Rng& rng) {
    node->untried =
        cfg_.lite_rules
            ? gen_.generate_legal(s.board(), s.side_to_move(), nullptr)
            : gen_.generate_legal(s.board(), s.side_to_move(), &s.rule_context());
    if (cfg_.order_untried) {
      // 性能要点：heuristic_prior 每次调用都会复制两次棋盘，若放进比较器里
      // 会被重算 O(n log n) 次（实测这是 sims 放大后最主要的额外开销）。
      // 因此每个着法只算一次，再按预算分数排序。
      std::vector<std::pair<double, Move>> sc;
      sc.reserve(node->untried.size());
      const double mat_before = visible_material_sum(
          rules_, s.board(), s.side_to_move(), 3.2);
      // 先验来源：0=启发式（原行为）1=纯策略网 2=策略网（回退启发式）
      // 只有靠近根的节点才用策略网（省掉大量单条推理 ✗）
      const bool pol_here =
          cfg_.prior_mode >= 1 &&
          (cfg_.prior_depth < 0 ||
           (s.ply() - root_ply_) <= cfg_.prior_depth);
      std::vector<float> pol =
          pol_here ? policy_scores(s, node->untried) : std::vector<float>();
      const bool use_pol = !pol.empty() && pol.size() == node->untried.size();
      for (size_t i = 0; i < node->untried.size(); ++i) {
        double h = heuristic_prior(rules_, s, node->untried[i], 3.2, mat_before);
        double v = h;
        if (use_pol) {
          v = (cfg_.prior_mode == 1) ? static_cast<double>(pol[i])
                                     : 0.5 * static_cast<double>(pol[i]) + 0.5 * h;
        }
        sc.emplace_back(v, node->untried[i]);
      }
      std::stable_sort(sc.begin(), sc.end(),
                       [](const std::pair<double, Move>& a,
                          const std::pair<double, Move>& b) {
                         return a.first < b.first;
                       });
      node->untried_prior.resize(sc.size());
      for (size_t i = 0; i < sc.size(); ++i) {
        node->untried[i] = sc[i].second;
        node->untried_prior[i] = static_cast<float>(sc[i].first);
      }
      // 先验短名单 → 价值网复排：只复核尾部（最优）N 个候选，按“对行棋方更优”重排，
      // 使 expand() 取出的仍是网络认为最好的一步。
      // 注意：这里【不能】因为启用策略就跳过价值网复排 ✗ ——
      // 上一版这么做，等于把已被验证有效的组件拆掉，实验不干净（实测 -20.7±63.4 ✗）。
      // 策略只负责给排序打底，价值网复排照旧 ✓（复排会同步重排 untried_prior ✓）。
      int M = std::min<int>(cfg_.order_net_top, (int)node->untried.size());
      if (M > 1) {
        int base = (int)node->untried.size() - M;
        std::vector<ValueInput> xs;
        std::vector<int> idx;
        xs.reserve(M);
        idx.reserve(M);
        for (int i = base; i < (int)node->untried.size(); ++i) {
          TrueState cs = s;
          if (!cs.apply(node->untried[i], /*evaluate_terminal=*/true)) continue;
          xs.push_back(build_search_value_input(cs, cs.side_to_move(), cfg_.mask_true));
          idx.push_back(i);
        }
        if (xs.size() > 1) {
          auto t0 = std::chrono::steady_clock::now();
          std::vector<float> v = eval_.PredictBatch(xs);
          auto t1 = std::chrono::steady_clock::now();
          nn_us_ += std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0)
                        .count();
          nn_evals_ += (int)v.size();
          std::vector<std::pair<float, Move>> tmp;
          tmp.reserve(v.size());
          for (size_t k = 0; k < v.size(); ++k) {
            // 子节点视角价值 v；对行棋方而言该着法价值 = -v。
            // 升序排列（v 大在前）→ 尾部即“-v 最大”= 对行棋方最优。
            tmp.emplace_back(v[k], node->untried[idx[k]]);
          }
          std::stable_sort(tmp.begin(), tmp.end(),
                           [](const std::pair<float, Move>& a,
                              const std::pair<float, Move>& b) {
                             return a.first > b.first;
                           });
          for (size_t k = 0; k < tmp.size(); ++k) {
            int pos = base + (int)k;
            // 同步搬运先验分（否则 untried_prior 会与 untried 错位 ✗）
            if (pos < (int)node->untried_prior.size() &&
                idx[k] < (int)node->untried_prior.size()) {
              std::swap(node->untried_prior[pos], node->untried_prior[idx[k]]);
            }
            node->untried[pos] = tmp[k].second;
          }
        }
      }
    } else {
      rng.shuffle(node->untried);
    }
  }

  // PUCT 选择：落到一个还有未尝试着法的非终局节点；终局子节点不再重复选择。
  // 先验：非终局孩子按启发式分 softmax，未扩展着法按中性 1.0 分摊质量。
  Node* select(Tree* th,Node* forced=nullptr) {
    Node* node = forced?forced:th->root.get();

    const bool guarded=cfg_.proven_results || cfg_.internal_ready_only || cfg_.internal_widen>0 || cfg_.adaptive_internal;
    // The synthetic root integrates actions across worlds: keep searching
    // its unknown actions even if this single world has a winning action.
    while (!node->terminal && !node->search_value.active() && (!node->children.empty() || (cfg_.actor_plies && node!=th->root.get()))) {
      if(node!=th->root.get() && solved(node->proof))return nullptr;
      int actor_depth=0;for(auto* p=node;p->parent;p=p->parent)++actor_depth;
      if(cfg_.actor_plies && actor_depth>0 && actor_depth<=cfg_.actor_plies){
        auto* shared=node->observer_policy;
        if(!shared){
        ++actor_key_builds_;
        auto obs=build_observation(node->st,node->st.side_to_move());auto key=observation_key(obs);
        auto it=actor_policies_.find(key);
        if(it==actor_policies_.end()){
          // Reserve at most a quarter of the fixed work budget for actor beliefs.
          int cap=cfg_.nn_budget>0?std::max(0,std::min(std::min(cfg_.nn_budget/4,cfg_.actor_nn_limit)-actor_evals_,cfg_.nn_budget-nn_evals_-actor_evals_-pending_budget_)):std::max(0,cfg_.actor_nn_limit-actor_evals_);
          if(cfg_.movetime_ms>0 && std::chrono::steady_clock::now()>=deadline_)cap=0;
          if(actor_policies_.size()>=64)cap=0;
          std::vector<Move> legal=node->untried;for(const auto& c:node->children)legal.push_back(c->move);
          auto result=actor_observation_policy(rules_,obs,cfg_.actor_worlds,cap,[&](const std::vector<ValueInput>& x){
            auto t=std::chrono::steady_clock::now();std::vector<float> v;
            int limit=cfg_.eval_batch_limit>0?cfg_.eval_batch_limit:int(x.size());
            for(size_t i=0;i<x.size();i+=limit){
              auto p=eval_.PredictBatch(std::vector<ValueInput>(x.begin()+i,x.begin()+std::min(x.size(),i+limit)));
              v.insert(v.end(),p.begin(),p.end());
            }
            nn_us_+=std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now()-t).count();
            actor_evals_+=int(x.size());return v;},legal);
          if(result.fallback)++actor_fallbacks_;else ++actor_scored_;
          actor_worlds_used_+=result.worlds;
          it=actor_policies_.emplace(key,ActorSharedPolicy(std::move(result),key)).first;
        }else ++actor_hits_;
        shared=&it->second;node->observer_policy=shared;
        }else {++actor_hits_;++actor_node_hits_;}
        Move action=shared->next();
        Node* chosen=nullptr;
        for(auto& c:node->children)if(c->move==action){chosen=c.get();break;}
        if(chosen){
          if(solved(chosen->proof)){++actor_deferrals_;return nullptr;}
          if(!chosen->terminal && !chosen->neural_ready){++actor_deferrals_;return nullptr;}
          node=chosen;continue;
        }
        auto pos=std::find(node->untried.begin(),node->untried.end(),action);
        if(pos==node->untried.end())throw std::runtime_error("actor policy unavailable legal move");
        size_t i=pos-node->untried.begin();std::swap(node->untried[i],node->untried.back());
        if(i<node->untried_prior.size())std::swap(node->untried_prior[i],node->untried_prior.back());
        break;
      }
      if(node->children.empty())break;
      InternalPlan plan;
      if(cfg_.adaptive_internal){
        plan=adaptive_internal_plan(cfg_.adaptive_internal,int(node->untried.size()),
          int(node->children.size()),node->N,node->adaptive_dark,node->adaptive_checked,
          node->adaptive_depth,node->adaptive_descents,node==th->root.get());
        if(plan.expand){++diag_adaptive_breadth_;break;}
      }else if(internal_expand_now(int(node->untried.size()), int(node->children.size()),
                             node->N, cfg_.internal_widen, node==th->root.get()))break;
      if(!node->untried.empty())++diag_partial_descents_;

      double mx = 0.0;
      int nact = static_cast<int>(node->children.size() + node->untried.size());
      for (auto& c : node->children)
        if (!c->closed()) mx = std::max(mx, cfg_.prior_beta * c->hp);
      double den = static_cast<double>(node->untried.size());  // 未扩展：exp(0)
      for (auto& c : node->children)
        if (!c->closed()) den += std::exp(cfg_.prior_beta * c->hp - mx);
      double shift = mx + std::log(std::max(1.0, den));
      const bool use_root_policy=cfg_.root_policy_mode && node==th->root.get();
      double root_mass=0;
      if(use_root_policy)for(const auto& c:node->children)if(!c->closed())root_mass+=c->root_policy_p;
      Node* best = nullptr;
      double bestu = -1e30;
      for (auto& c : node->children) {
        if(c->closed())continue;
        if(!internal_child_eligible(c->terminal,c->neural_ready,guarded)){
          if(guarded && !c->terminal && !c->neural_ready)++diag_pending_skips_;
          continue;
        } // terminal/pending are not selectable
        if(cfg_.adaptive_internal && !node->untried.empty() &&
           plan.tactical_only && !c->adaptive_checked && !c->adaptive_capture)continue;
        if (c->N == 0) {
          best = c.get();
          break;  // 先保证每个非终局孩子至少评估一次
        }
        double prior =
            std::exp(cfg_.prior_beta * c->hp - shift) *
            static_cast<double>(nact);  // 归一到“平均先验=1”的尺度
        if(use_root_policy)prior=root_mass>0?c->root_policy_p/root_mass*nact:1;
        double q_used = c->Q();
        if (cfg_.opp_avg && node->st.side_to_move() != root_us_) {
          // 对手节点：用"本着法在 K 个世界上的均值"评价（我方视角），
          // 近似"对手只能按期望选着，而不是看穿当前世界"。
          uint64_t k = node->path_hash * 1000003ULL ^
                       (uint64_t)(uint32_t)move_key(c->move);
          auto it = opp_stat_.find(k);
          if (it != opp_stat_.end() && it->second.second > 0) {
            q_used = it->second.first / it->second.second;
            opp_hit_ += 1;
            opp_delta_ += std::fabs(q_used - c->Q());
            if (std::fabs(q_used - c->Q()) > 0.05) opp_big_ += 1;
          } else {
            opp_miss_ += 1;
          }
        }
        double u = -q_used +
                   cfg_.c_puct * prior *
                       std::sqrt(static_cast<double>(node->N)) / (1.0 + c->N);
        if (u > bestu) {
          bestu = u;
          best = c.get();
        }
      }

      if (!best) {
        // A partial node with terminal/pending children is NOT a solved tree.
        if(!node->untried.empty()){++diag_forced_expansions_;break;}
        // Closure is scheduling state, never proof. Pending neural
        // children prevent closure; a fully closed subtree can be skipped.
        bool closed=std::all_of(node->children.begin(),node->children.end(),
          [](const auto& c){return c->closed();});
        if(cfg_.abj_search_rules && closed){
          node->search_exhausted=true;
          if(node->parent){node=node->parent;continue;}
        }
        return nullptr;
      }
      if(guarded && !best->neural_ready)throw std::runtime_error("selected pending neural value");

      if(cfg_.adaptive_internal && !node->untried.empty()){
        ++node->adaptive_descents;
        if(plan.tactical_only || node->adaptive_checked || best->adaptive_checked || best->adaptive_capture)++diag_adaptive_tactical_;
        else ++diag_adaptive_quiet_;
      }
      node = best;
    }

    if(!node->terminal && !node->search_value.active() && !node->untried.empty()){
      int depth=0;for(Node* p=node;p->parent;p=p->parent)++depth;
      ++diag_width_stops_[depth][0];
      if(!node->children.empty())++diag_width_stops_[depth][1];
    }
    return node->terminal || node->search_value.active() || solved(node->proof) ? nullptr : node;
  }

  Node* expand(Tree* th, Node* node) {
    // Older callers may still set the retired lazy flag.
    if (cfg_.lazy_untried) ensure_untried(node, th->rng);
    if (node->untried.empty() || node->search_value.active() || solved(node->proof)) return nullptr;
    Move m = node->untried.back();
    node->untried.pop_back();
    if(cfg_.adaptive_internal)node->adaptive_descents=0;
    // 注意：对应先验在下面设置 ch->hp 时弹出（见 untried_prior）
    TrueState cs = node->st;
    // evaluate_terminal=false：终局改由 finish_node() 唯一一次生成的结果推导
    const bool ok = cfg_.lite_rules ? cs.apply_lite(m)
                                    : cs.apply(m, /*evaluate_terminal=*/false);
    if (!ok){if(cfg_.proven_results)throw std::runtime_error("proof legal move apply failed");return nullptr;}
    auto ch = std::make_unique<Node>(std::move(cs), m);
    ch->parent = node;
    ch->path_hash = node->path_hash * 1000003ULL ^
                    (uint64_t)(uint32_t)move_key(m);
    if (cfg_.prior_beta > 0.0)
      if (!node->untried_prior.empty()) {
      ch->hp = node->untried_prior.back();
      node->untried_prior.pop_back();
    } else {
      ch->hp = heuristic_prior(rules_, node->st, m);
    }
    ch->terminal = ch->st.result() != GameResult::ONGOING;
    finish_node(ch.get(), th->rng);
    Node* cp = ch.get();
    node->children.push_back(std::move(ch));
    return cp;
  }

  // ---- 对手信念建模用状态 ----
  Player root_us_ = Player::RED;
  int root_ply_ = 0;
  uint64_t search_scope_=0;
  long long abj_queries_=0,abj_cutoffs_=0;
  std::unordered_map<uint64_t, std::pair<double, int>> opp_stat_;
  long opp_hit_ = 0, opp_miss_ = 0, opp_big_ = 0;
  double opp_delta_ = 0.0;

  // backprop 包装：在对手节点上把子节点（我方视角）的价值累计进跨世界表。
  void backprop_opp(Node* leaf, float v) {
    double val = v;
    Node* child = nullptr;
    for (Node* cur = leaf; cur; cur = cur->parent) {
      cur->W += val;
      cur->N += 1;
      if(cfg_.proven_results)refresh_proof(cur);
      if (child && cfg_.opp_avg && cur->st.side_to_move() != root_us_) {
        uint64_t k = cur->path_hash * 1000003ULL ^
                     (uint64_t)(uint32_t)move_key(child->move);
        auto& e = opp_stat_[k];
        e.first += child->Q();
        e.second += 1;
      }
      child = cur;
      val = -val;
    }
  }


  void export_proof_audit(const std::vector<std::unique_ptr<Tree>>& trees) {
    const char* path=std::getenv("JIEQI_PROOF_AUDIT");
    if(!path)return;
    FILE* out=std::fopen(path,"wb");if(!out)throw std::runtime_error("proof audit open");
    auto uci=[](const Move& m){auto s=m.uci();s[1]=char('0'+9-m.from.row);s[3]=char('0'+9-m.to.row);return s;};
    for(size_t wi=0;wi<trees.size();++wi){
      auto& th=trees[wi];
      std::vector<std::pair<Node*,std::string>> todo{{th->root.get(),""}};
      while(!todo.empty()){
        auto entry=todo.back();todo.pop_back();Node* n=entry.first;
        int strict=-1;
        // Independently replay each terminal certificate with full history/rules.
        if(n->terminal){
          TrueState s=th->root->st;
          for(size_t start=0;start<entry.second.size();start+=5){
            auto t=entry.second.substr(start,4);
            Move m(Position(9-(t[1]-'0'),t[0]-'a'),Position(9-(t[3]-'0'),t[2]-'a'));
            if(s.result()!=GameResult::ONGOING || !s.apply(m,true))
              throw std::runtime_error("illegal proof certificate path");
          }
          if(s.result()!=n->st.result())throw std::runtime_error("rule certificate mismatch");
          strict=int(s.result());
        }
        if(n->search_value.active() && (n->terminal || solved(n->proof) || n->bound.lower!=-1 || n->bound.upper!=1))
          throw std::runtime_error("scope/proof audit contamination");
        int dark=0;for(const auto& p:n->st.board().cells())if(p.present && !p.revealed)++dark;
        std::fprintf(out,"{\"world\":%llu,\"weight\":%.17g,\"path\":\"%s\",\"proof\":%d,\"terminal\":%s,\"result\":%d,\"strict_result\":%d,\"side\":%d,\"dark\":%d,\"initialized\":%s,\"remaining\":%llu,\"children\":%llu,\"N\":%d,\"W\":%.17g,\"raw\":%.17g,\"effective\":%.17g,\"initial\":%.17g,\"cycle\":%s,\"scope\":%llu,\"cycle_depth\":%d,\"cycle_native\":%d}\n",
          (unsigned long long)wi,th->weight,entry.second.c_str(),int(n->proof),n->terminal?"true":"false",int(n->st.result()),strict,idx(n->st.side_to_move()),dark,n->untried_ready?"true":"false",(unsigned long long)n->untried.size(),(unsigned long long)n->children.size(),n->N,n->W,n->N?n->W/n->N:0,n->Q(),n->diagnostic_initial_value,n->search_value.active()?"true":"false",(unsigned long long)n->search_value.scope(),n->search_value.depth(),n->search_value.native_value());
        for(auto& c:n->children)todo.push_back({c.get(),entry.second.empty()?uci(c->move):entry.second+"_"+uci(c->move)});
      }
    }
    std::fclose(out);
  }

  std::map<std::string,ActorSharedPolicy> actor_policies_;
  int actor_evals_=0,actor_hits_=0,actor_fallbacks_=0,actor_scored_=0,actor_worlds_used_=0,actor_deferrals_=0,pending_budget_=0;
  int actor_key_builds_=0,actor_node_hits_=0;
  long long global_choices_=0,leaf_rule_calls_=0,leaf_rule_nodes_=0,leaf_rule_clips_=0,leaf_rule_skips_=0;
  std::chrono::steady_clock::time_point deadline_;
  long long diag_adaptive_breadth_=0,diag_adaptive_tactical_=0,diag_adaptive_quiet_=0;
  long long diag_partial_descents_=0,diag_pending_skips_=0,diag_forced_expansions_=0;
  std::map<int,std::array<long long,2>> diag_width_stops_;
  const Rules& rules_;
  // 策略网（可选）：每节点只推理一次，得到 from/to logits，给各合法着法打分
  std::unique_ptr<PolicyModel> policy_;
  std::shared_ptr<PolicyModel> root_policy_;

  // 该局面下每个着法的策略分（= from_logits[f] + to_logits[t]）。
  // 张量是【行棋方视角】（黑方时行序翻转，见 build_value_input），
  // 所以查表用的行列索引必须做同样翻转。
  std::vector<float> policy_scores(const TrueState& s,
                                   const std::vector<Move>& moves) {
    std::vector<float> out;
    if (!policy_ || moves.empty()) return out;
    ValueInput vi = build_search_value_input(s, s.side_to_move(), cfg_.mask_true);
    auto res = policy_->PredictBatch({vi});
    const std::vector<float>& fl = res.first;
    const std::vector<float>& tl = res.second;
    if (fl.size() < 90 || tl.size() < 90) return out;
    const bool red = s.side_to_move() == Player::RED;
    out.reserve(moves.size());
    for (const Move& m : moves) {
      int fr = red ? m.from.row : 9 - m.from.row;
      int tr = red ? m.to.row : 9 - m.to.row;
      int f = fr * 9 + m.from.col;
      int t = tr * 9 + m.to.col;
      out.push_back(fl[f] + tl[t]);
    }
    return out;
  }

  OnnxEvaluator& eval_;
  MCTSConfig cfg_;
  MoveGenerator gen_;
  int64_t nn_us_ = 0;
  int nn_evals_ = 0;
  SamplingStat sampling_;
};

BeliefSearch::BeliefSearch(const Rules& rules, OnnxEvaluator& evaluator,
                           MCTSConfig cfg)
    : rules_(rules), eval_(evaluator), cfg_(cfg) {}

Move BeliefSearch::choose_move(const TrueState& real, Player us,
                               uint64_t decision_key,
                               std::vector<ActionStat>* dbg,
                               const IdBias* id_bias) {
  BeliefSearchImpl impl(rules_, eval_, cfg_);
  std::vector<ActionStat> stats = impl.run(real, us, decision_key, id_bias);
  nn_us_ = impl.nn_us();
  nn_evals_ = impl.nn_evals();
  sampling_ = impl.sampling();
  if (dbg) *dbg = stats;
  if (stats.empty()) return Move{};
  if (cfg_.temperature <= 0.0) {
    const ActionStat* best = &stats[0];
    for (auto& s : stats)
      if (s.score > best->score) best = &s;
      else if(cfg_.rule_bounds && s.score==best->score && s.mean==best->mean &&
              s.rule_distance>=0 && best->rule_distance>=0 &&
              ((s.mean==1. && s.rule_distance<best->rule_distance) ||
               (s.mean==-1. && s.rule_distance>best->rule_distance)))best=&s;
    return best->move;
  }
  // 按 score softmax 采样（自弈多样性）
  double mx = -1e30;
  for (auto& s : stats) mx = std::max(mx, s.score);
  std::vector<double> w(stats.size());
  double sum = 0;
  for (size_t i = 0; i < stats.size(); ++i) {
    w[i] = std::exp((stats[i].score - mx) / cfg_.temperature);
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

int64_t BeliefSearch::last_nn_us() const { return nn_us_; }
int BeliefSearch::last_nn_evals() const { return nn_evals_; }

}  // namespace jieqi
