// SPDX-License-Identifier: MIT
// Step 11.3/11.4：采样化 Belief-MCTS（Determinized PIMC + 内部 PUCT）。
//
// 合规要点：
//  - 搜索节点的具体世界【只能】来自 ConstrainedSampler（对 viewer 信念的精确后验采样），
//    经 init_from_world + 公共历史重放实例化；绝不读取真实未翻暗子身份（real.truth()）。
//  - 根合法着法来自公开棋盘（MoveGenerator），在所有采样世界中一致。
//  - 每个采样世界内跑一棵 PUCT 树；叶子 = ValueNet（视角规范化）；
//    根动作价值跨 K 个世界按 mean - lambda*std 聚合（风险敏感）。
//  - 微批次：所有世界的根后继一次性批量评估（K*nActions），每轮叶子再凑 K 批量。
#pragma once

#include <array>
#include <map>
#include <memory>
#include <vector>
#include "../core/game.h"
#include "../core/movegen.h"
#include "../core/rules.h"
#include "../core/types.h"
#include "reveal_bias.h"
#include "../information/observation.h"
#include "onnx_evaluator.h"

namespace jieqi {

struct MCTSConfig {
  bool abj_search_rules=false;
  bool rule_bounds=false,global_root=false;
  int actor_plies=0,actor_worlds=2,actor_nn_limit=512,leaf_rule_plies=0,leaf_rule_nodes=64,leaf_rule_total_nodes=512;
  int adaptive_internal = 0; // 0 off, 1 tactics, 2 tactics + sparse quiet
  bool proven_results = false;
  double internal_widen = 0;
  bool internal_ready_only = false;
  int root_policy_mode = 0; // 0 off, 1 single, 2 split, 3 uniform control
  double root_policy_mix = 0.5;
  std::string root_policy_path;
  int movetime_ms = 0;  // 0 disables the isolated wall-clock cutoff.
  int worlds = 6;          // K：根信念采样的具体世界数
  int sims = 12;           // 每个世界内部 PUCT 模拟数（根后继预评估之后）
  double c_puct = 1.5;
  double lambda = 0.5;     // 风险惩罚：mean - lambda*std
  // 跨世界聚合的第二种模式（AB-JChess V11 的 tanh 质量聚合，逐位等价）：
  //   >0 时忽略 lambda，改为  mass = mean(tanh(q/agg_tau));  sc = agg_tau*atanh(mass)
  // agg_tau 单位 = 我们的分数刻度 = 2τ/2000。作者部署 τ=5000/9 ⇒ 2τ=1111.111
  // ⇒ 在我们 [-1,1] 刻度上 agg_tau = 0.5555556（已用 0.2c 包里两张查表的 sha256 验证）。
  double agg_tau = 0.0;    // 0 = 关闭（保持旧的 mean-lambda*std 路径，逐位一致）
  double prior_beta = 0.0; // 公开启发式先验 softmax 系数（0=均匀先验；实测 0.3 显著增多和棋，默认关闭，可用 --prior 开启实验）
  double temperature = 0.0;  // 0=argmax；>0 时按访问次数 softmax 采样
  int proposal_worlds = 0;   // >0：根 PL 提议 M 个世界→IS 校正→重采样 worlds 个
  bool truth_mode = false;   // 诊断：所有根世界用真身（全知 oracle，测信息价值上界）
  // 展开顺序：true（默认）= 按公开启发式先验排序，使 expand() 取出的是最有希望的着法；
  // false = 传统 MCTS（打乱后随机取子）。
  // 实测（120 发牌配对，Pika 锚定）：随机展开 → 排序 = **+130 Elo（z=4.51）**，
  // 额外开销仅 ~24%（先验已改为每着法只算一次）。
  bool order_untried = true;
  // >0 时：在启发式先验排出的前 N 个候选上，用价值网做一次 1-ply 复核并重排
  // （先验短名单 → 网络复排）。额外成本 = 每次展开多 N 次网络评估。
  int order_net_top = 0;
  // true 时：根动作价值用【极小极大】聚合——对手节
  // 点取其已展开应着中对“我方”最不利者，而不是 MCTS 的访问均值。
  // 依据：排序修好后，对手被展开的应着正是它最优的一步，取 min 才用得上这个信息；
  // 均值会把对手最狠的一步稀释掉。
  bool minimax_backup = false;
  // 批推理轮数：连续做 R 轮选择/展开后一次性推理（批量 = R*K）。1 = 旧行为（每轮一批）。
  // 单次批量固定开销主导时（sims 较大），调大 R 可显著提速。
  int batch_rounds = 4;
  // 搜索内部使用“轻量规则”：apply_lite + 不做长将/长捉判罚的生成合法着法。
  // 实测 apply 118.5us -> 0.7us、generate_legal 135us -> 54us（每节点省约 200us，约 2.2 倍）。
  // 根节点着法表与真实对局仍走完整规则；--strict-rules 可关闭本项回退旧行为。
  bool lite_rules = true;
  // 对手信念建模（MO-ISMCTS 最小版）：在【对手行棋的节点】上，
  // 不用"该着法在本世界的价值"，而用"该着法在 K 个世界上的均值"来评价——
  // 近似"对手不知道哪个世界是真的"。当前实现里每个采样世界内的对手是全知的，
  // 深搜会因此找到大量"只有知道我真身才成立"的反驳，导致我们回避好棋。
  bool opp_avg = false;
  // 叶节点静态搜索（quiescence，v1）：
  // 只在叶节点做"吃子序列"的极小极大（stand-pat=0），把净子力收益折算成价值增量加到网络值上。
  // 动机：网络看到的是搜索中途的战术局面（不知道对方会回吃），深搜因此系统性失准。
  // 这里不额外调用网络（我们已 GPU 受限），只用子力差做修正。
  // ---- 策略网先验（把蒸馏出的策略头接进 MCTS 的排序与 PUCT）----
  // 动机：手工启发式排序曾值 +130 Elo（项目单次最大收益），学出来的策略应更好。
  // 0 = 启发式（原行为）；1 = 纯策略网；2 = 同时用（策略排序 + 启发式 PUCT 兜底）
  int prior_mode = 0;
  // 策略先验只对【距根 <= prior_depth 层】的节点生效：每节点一次单独推理
  // （无批量）实测约 15ms，1000 节点就是 15 秒 ✗；而先验对根附近最关键 ✓。
  // 更深处回退启发式 ✓。
  int prior_depth = 3;
  std::string policy_model_path;
  // 人类棋理（《揭棋心得》）：揭棋首着应走【暗兵】✓，慎动炮/马位暗子 ✗
  // 实测我们的首着 67% 走炮/马位 ✗ → 用本开关在前 N 手只允许兵位着法 ✓
  // ---- Gumbel 根选择（Danihelka et al., ICLR 2022）----
  // 动机（本轮实测）：每个世界 96 次模拟而根有 44 个着法，
  // 每着法只摊到约 2 次访问，导致 SNR≈1:4、换种子一致率仅 25~67%。
  // Gumbel-Top-k 只保留 m 个候选，把预算集中到它们身上（访问数 x(m/44) 倍）。
  // 最终选择用改进后的策略：argmax( g(a) + sigma(Q(a)) )，
  // sigma(Q) = (c_visit + max_visits) * c_scale * Q  （论文中的单调变换）。
  // ---- 揭棋软性偏置（移植自 AB-JChess，见 docs/ABJChess设计剖析.md）----
  // 全部系数为 0 时整条路径关闭，零开销。
  // 注意：这是【软性偏置】（只改优先级），与失败的 --open-pawn（硬性砍着法）本质不同。
  RevealParams reveal;
  double reveal_scale = 1024.0;  // 把 AB-JChess 的厘兵量纲换算到网络值量纲
  bool gumbel_root = false;
  int gumbel_m = 12;            // 保留的候选动作数
  double gumbel_c_visit = 50.0; // sigma 的访问项
  double gumbel_c_scale = 1.0;  // sigma 的缩放
  bool open_pawn = false;
  int open_pawn_plies = 2;   // 生效手数（半回合）
  bool qsearch = false;
  // ★★ 根后继惰性评估（性能 ✓）
  // 实测（[timing] 行，同一进程、CUDA 已热）：w12/s48 时 rootbuild=123 ms，
  // 占每步 264 ms 的 47% ✗；而 rootbuild 里 nn_evals=1104 = 12 世界 × 92 根后继，
  // 但 s=48 时每个世界【最多只访问 48 条路径】✗ → 大部分预评估是浪费 ✗✗。
  // 标准做法（AlphaZero 同款）：根后继【不预评估】，值由 PUCT 里第一次访问时的
  // 批量 flush(leaf_eval) 自然给出 ✓。
  // 默认 false = 【保持原行为】✓（这是生产引擎，改行为必须可回退 ✗）。
  bool lazy_root = false;
  // Retired optimization: skipping node initialization also skipped mate and
  // stalemate detection before neural evaluation. Retain the field for source
  // compatibility; finish_node always prepares nodes eagerly.
  bool lazy_untried = false;
  // ---- 论文式测试时搜索（arXiv 2511.07312）：无树的"策略 rollout + 价值平均" ----
  // 0 = 现有 PIMC/PUCT；1 = rollout 模式。
  // 动机：论文实测"rollout 越深越强"，而我们现有树搜索"越深越差"（本项目实测 -67 Elo），
  // 若本模式能复现"随深度上升"，就绕开了卡住我们的瓶颈。
  int search_mode = 0;
  int rollouts = 64;        // 用多少个采样世界（每世界一条 rollout）
  int rollout_depth = 16;   // rollout 层数（半回合）
  // 只对【先验最好的前 K 个根着法】做 rollout：逐着法推进时每层一次批推理，
  // 若不裁剪，40 个候选 × 16 层 = 640 次批推理/步（实测 12.4 秒/步 ✗）。
  int rollout_topk = 8;

  // IS-MCTS architecture selector. 0 keeps the historical single-tree
  // implementation; 1 enables the research Graph/Chance implementation.
  // It is deliberately opt-in so the frozen production path remains a
  // reproducible baseline.
  bool graph_chance = false;
  int graph_depth = 16;
  // Graph/chance batching is experimental and reuses batch_rounds. A pending
  // leaf receives a temporary virtual visit and virtual loss so another job
  // in the same batch does not select the identical edge.
  // Live default changed by user on 2026-11-29; graph/NN sharing remains enabled.
  bool graph_transposition_stop = false;
  // Expensive end-of-search invariants for graph/chance development audits.
  bool graph_contract_checks = false;
  bool graph_nn_diagnostics = false;
  bool graph_coalesce_evaluations = false;
  bool graph_immediate_backup = false;
  // Keep evaluated-state identity separate from the optional full policy
  // buffer. Eager caching trades earlier legal generation for lower memory.
  bool graph_release_policy_logits = false;
  bool graph_eager_policy_cache = false;
  bool graph_fast_q_cache = false;
  bool graph_compact_policy = false;
  bool graph_arena = false;
  bool graph_observer_policy = false;
  bool graph_history_text_cache = false;
  bool graph_reuse_leaf_material = false;
  bool graph_fpu_reduction = false;
  double graph_fpu_value = 0.2;
  double graph_virtual_loss = 1.0;
  // Optional extension plies when the side to move is in check at the normal
  // graph depth boundary. Zero preserves the fixed-depth search.
  int graph_check_extensions = 0;
  // Experimental KataGo-style graph Q: derive node/edge Q recursively from
  // the fixed NN estimate U and local edge visits. Only affects graph-chance.
  bool graph_recursive_q = true;
  bool graph_stratified_world_batches = false;
  double graph_policy_temperature = 1.0;
  // Zero inherits graph_policy_temperature; positive values affect root only.
  double graph_root_policy_temperature = 0.0;
  double graph_policy_uniform_mix = 0.0;

  int qsearch_depth = 4;      // 吃子序列最大深度（半回合）
  double qsearch_scale = 0.10;  // 1 个"兵"的子力单位折算成多少价值
  // 与训练侧 --mask-true 对齐：暗子位置不暴露采样世界中的真身。
  bool mask_true = false;


  // 离线数据生产：把搜索中评估过的叶子局面导出（真身填充 planes + 真实棋盘 FEN）。
  // 动机：深搜会走到价值网络未见过的局面（分布外），这些正是需要补训练数据的地方。
  std::string dump_leaves_prefix;   // 空 = 关闭；会写 <prefix>.bin 与 <prefix>.fen
  int dump_leaves_cap = 0;          // 每次决策最多导出多少个叶子

   // 实测 sims=96 时提速 25%（1.18s -> 0.89s/步）
  uint64_t rng_seed = 0x12345;

  // 实验：在固定 K 个世界内做平衡循环排列采样；默认关闭以保持旧口径。
  bool balanced_worlds = false;
  bool stratify_reveal = false;
  int adaptive_reveal_pilot = 0;  // default off; pilot worlds count inside K
  bool stratify_each_root = false;  // static-only coupled action integrals
  int forest_root = 0;  // 0=old PIMC; 1=action forests IID; 2=coupled reveal strata
  bool forest_verify = false;  // expensive initial-world replay checks for tests
  // Research-only bounded first-reply policy: 0=off, 1=cost-matched control,
  // 2=restrict the first opponent action in the top two action forests.
  int observation_reply = 0;
  bool observation_audit = false;  // diagnostic ONLY: extra evals never guide search
  bool observation_batch = false; // combine observer policy inference across groups
  bool observation_wide = false;  // all-action scan then independent shortlist check
  bool observation_conflict_trace = false; // post-search diagnostics only
  bool observation_multiple_only = false; // skip singleton groups
  bool forest_terminal_check = false; // isolate root terminal work in strict/off
  int stratify_slot = -1;  // internal square index; -1 = public-only selector
  int nn_budget = 0;      // 0 = original per-world sims; >0 = hard value-eval cap
  bool world_stats = false;  // root-world values for sampling diagnostics only
  int eval_batch_limit = 0;  // split inference batches without changing leaf count
};

struct SamplingStat {
  int slot = -1;
  int possible_types = 0;
  int covered_types = 0;
  bool stratified = false;
  int pilot_worlds = 0;
  int focal_candidate_rank = -1;
  double pilot_gap_variance = 0.0;
  int stratified_root_actions = 0;
  int forest_actions = 0;
  int forest_particles = 0;
  int forest_jobs = 0;
  bool forest_exhausted = false;
  int observation_groups = 0;
  int observation_policy_evals = 0;
  int observation_restricted_particles = 0;
  int observation_fallback_particles = 0;
  int observation_singleton_skipped = 0;
  int observation_wide_groups = 0;
  int observation_unstable_particles = 0;
  int64_t observation_group_us = 0;
  int64_t observation_prepare_us = 0;
  int64_t observation_nn_us = 0;
  int64_t observation_apply_us = 0;
  int64_t observation_audit_us = 0;
  int observation_audit_evals = 0;
  int64_t forest_init_us = 0;
  int64_t forest_terminal_us = 0;
  double weight_ess = 0.0;  // weight concentration only, NOT an independence ESS
  std::array<int, PT_COUNT> counts{};
};

struct ObservedTerminalStats {
  uint64_t wins = 0;
  uint64_t losses = 0;
  uint64_t draws = 0;
  uint64_t plies_sum = 0;
  int min_plies = -1;
  int max_plies = 0;
};

struct OpponentReplyStat {
  Move move;
  uint64_t samples = 0;
  ObservedTerminalStats terminal;
};

struct ActionStat {
  Move move;
  int visits = 0;
  double mean = 0.0;     // 行棋方视角
  double stddev = 0.0;
  double score = 0.0;    // mean - lambda*std
  double rule_distance=-1;
  // Diagnostics from concrete sampled worlds; these are not information-set
  // proofs. Reply samples count paths that reached the opponent's first move.
  ObservedTerminalStats sampled_terminals;
  uint64_t opponent_reply_samples = 0;
  std::vector<OpponentReplyStat> opponent_replies;
};

// 根身份偏置：id_probs 已按 viewer 视角网格给出（每格每类型）。
struct IdBias {
  bool on = false;
  std::array<std::array<float, PT_COUNT>, N_SQ> grid{};
};

class BeliefSearch {
 public:
  BeliefSearch(const Rules& rules, OnnxEvaluator& evaluator,
               MCTSConfig cfg = {});

  // 为行棋方 us 选择着法。real 仅用于：取公开合法着法、构建 viewer 观测/信念、重放。
  Move choose_move(const TrueState& real, Player us, uint64_t decision_key,
                   std::vector<ActionStat>* debug_stats = nullptr,
                   const IdBias* id_bias = nullptr);

  int64_t last_nn_us() const;
  int last_nn_evals() const;
  const SamplingStat& last_sampling() const { return sampling_; }

 private:
  const Rules& rules_;
  OnnxEvaluator& eval_;
  MCTSConfig cfg_;
  int64_t nn_us_ = 0;
  int nn_evals_ = 0;
  SamplingStat sampling_;
};

}  // namespace jieqi
