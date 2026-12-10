// SPDX-License-Identifier: MIT
// Step 11.6：揭棋 Belief-MCTS 的 UCI 外壳。
//   - 可被“象棋界面程序2.7”等 UCI 棋软加载（position startpos / go）。
//   - 也作为 headless 对战 PikaJieQi 的真相方：本引擎持有当局随机身份，
//     自定义命令 `jieqifen` 输出【公开 FEN】（暗子只显示 X/x + 各方剩余多集计数，
//     不含暗子真身），供驱动程序转发给只接收公开信息的对手引擎。
//   - 生产视角的搜索只经 ConstrainedSampler，零信息泄露；FEN 亦只含公开信息。
//
// 公开 FEN / UCI 坐标约定（与 PikaJieQi / pikafish 系一致）：
//   - 先手方=红=我方 row9=UCI row0=大写=w；黑=我方 row0=UCI row9=小写=b
//   - 坐标纵向翻转：UCI 行 ru 与我方行 r 满足 r = 9 - ru
//   - 暗子：红 X / 黑 x；明子：红大写 RNCBAKP / 黑小写
//   - FEN 行序：UCI row9（我方 row0）→ UCI row0（我方 row9）
//   - 多集串顺序 R A C P N B（跳过 0），不含 K；红（大写）在前
#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <iostream>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "belief_mcts.h"
#include "fen_util.h"
#include "heuristic_prior.h"
#include "belief_state.h"
#include "is_mcts.h"
#include "network_input_v2.h"
#include "game.h"
#include "movegen.h"
#include "observation.h"
#include "onnx_evaluator.h"
#include "rules.h"
#include "rulespec.h"
#include "sampler.h"
#include "tensor_builder.h"
#include "types.h"

using namespace jieqi;
#include "setup_context.h"
#include "setup_command.inc"

// kLetterUpper 已移到 engine/fen_util.h（true_fen 与 FEN 输出共用）

// 由真相局面构造【公开 FEN】（Pika 约定；暗子真身绝不出现）。
static std::string public_fen(const TrueState& st) {
  std::string fen;
  for (int r = 0; r < ROWS; ++r) {  // 我方 row0→row9（= UCI row9→row0）
    int empty = 0;
    for (int c = 0; c < COLS; ++c) {
      const Piece* p = st.board().get(Position(r, c));
      if (!p) {
        ++empty;
        continue;
      }
      if (empty) { fen += char('0' + empty); empty = 0; }
      bool red = p->owner == Player::RED;  // 先手方=红=大写
      if (!p->revealed) {
        fen += red ? 'X' : 'x';
      } else {
        int pi = static_cast<int>(p->type);
        fen += red ? kLetterUpper[pi]
                   : (char)std::tolower((unsigned char)kLetterUpper[pi]);
      }
    }
    if (empty) fen += char('0' + empty);
    if (r < ROWS - 1) fen += '/';
  }
  static const PieceType kOrder[6] = {PieceType::R, PieceType::A,
                                     PieceType::C, PieceType::P,
                                     PieceType::N, PieceType::B};
  auto pool = [&](Player owner, bool upper) {
    std::map<PieceType, int> cnt;
    for (const Piece* p : st.board().pieces())
      if (p->owner == owner && !p->revealed) cnt[p->type]++;
    std::string s;
    for (PieceType t : kOrder) {
      int n = cnt[t];
      if (n <= 0) continue;
      int pi = static_cast<int>(t);
      s += upper ? kLetterUpper[pi]
                 : (char)std::tolower((unsigned char)kLetterUpper[pi]);
      s += char('0' + n);
    }
    return s;
  };
  fen += ' ';
  fen += pool(Player::RED, true);
  fen += pool(Player::BLACK, false);  // Pika: red+black pools in one token
  fen += st.side_to_move() == Player::RED ? " w " : " b ";
  fen += "- - 0 ";
  fen += std::to_string(1 + st.ply() / 2);
  return fen;
}

// 由真相局面构造【viewer 视角 FEN】：棋盘暗子仍 X/x；pool 不再用真值精确计数，
// 而是该视角信息集内无偏采样的真身多集——
//   · viewer 吃对方暗子（私下看到）/ 公开翻明：类型精确；
//   · viewer 自己的暗子被吃（看不到）：该离场子按 viewer 信念约束随机采样真身，
//     绝不暴露真值。pool 总数严格等于棋盘现存暗子数。
static std::string viewer_fen(const TrueState& st, Player viewer) {
  std::string fen;
  for (int r = 0; r < ROWS; ++r) {  // 我方 row0→row9（= UCI row9→row0）
    int empty = 0;
    for (int c = 0; c < COLS; ++c) {
      const Piece* p = st.board().get(Position(r, c));
      if (!p) {
        ++empty;
        continue;
      }
      if (empty) { fen += char('0' + empty); empty = 0; }
      bool red = p->owner == Player::RED;
      if (!p->revealed) {
        fen += red ? 'X' : 'x';
      } else {
        int pi = static_cast<int>(p->type);
        fen += red ? kLetterUpper[pi]
                   : (char)std::tolower((unsigned char)kLetterUpper[pi]);
      }
    }
    if (empty) fen += char('0' + empty);
    if (r < ROWS - 1) fen += '/';
  }

  // viewer 视角信念 → 采样一个自洽世界（key 绑定 game_seed+viewer，不含 ply，
  // unknown 集合不变时世界跨步稳定）。
  Observation obs = build_observation(st, viewer);
  BeliefState belief = build_belief(st.rules(), obs);
  uint64_t wkey = splitmix64_const(
      st.game_seed() ^
      (viewer == Player::RED ? 0x56494557524544ULL : 0x56494557424C41ULL));
  ConstrainedSampler samp(st.rules(), belief, wkey);
  InitialWorld W = samp.sample(0);

  static const PieceType kOrder[6] = {PieceType::R, PieceType::A,
                                     PieceType::C, PieceType::P,
                                     PieceType::N, PieceType::B};
  auto pool = [&](Player owner, bool upper) {
    // 初始暗子多集（下标即 pidx），减去 viewer 对该方已知的全部 pin。
    std::array<int, PT_COUNT> cnt{};
    for (int pi = 0; pi < PT_COUNT; ++pi) cnt[pi] = st.spec().dark_pool[pi];
    for (const auto& kv : belief.pins[idx(owner)])
      cnt[pidx(kv.second.type)]--;
    // owner 暗子被暗吃、但 viewer 是被吃方（看不到）→ 幽灵离场格，
    // 按采样世界 W 指派的真身从多集扣除（不暴露真值）。
    for (const PrivateCapture& pc : st.truth_dark_captures()) {
      if (pc.owner != owner) continue;
      if (belief.pins[idx(owner)].find(pc.start_square.index())
          != belief.pins[idx(owner)].end())
        continue;  // 该格 viewer 已 pin（看到 / 公开），上面已精确扣除
      cnt[pidx(W.at(owner, pc.start_square))]--;
    }
    std::string s;
    for (PieceType t : kOrder) {
      int n = cnt[pidx(t)];
      if (n <= 0) continue;
      int pi = static_cast<int>(t);
      s += upper ? kLetterUpper[pi]
                 : (char)std::tolower((unsigned char)kLetterUpper[pi]);
      s += char('0' + n);
    }
    return s;
  };

  fen += ' ';
  fen += pool(Player::RED, true);
  fen += pool(Player::BLACK, false);  // red+black pools in one token
  fen += st.side_to_move() == Player::RED ? " w " : " b ";
  fen += "- - 0 ";
  fen += std::to_string(1 + st.ply() / 2);
  return fen;
}

// UCI（Pika 坐标）着法 → 我方内部着法（纵向翻转）。
static Move parse_uci(const std::string& s) {
  int c0 = s[0] - 'a', ru0 = s[1] - '0';
  int c1 = s[2] - 'a', ru1 = s[3] - '0';
  return Move(Position(ROWS - 1 - ru0, c0), Position(ROWS - 1 - ru1, c1));
}

// 我方内部着法 → UCI（Pika 坐标）字符串。
static std::string to_uci(const Move& m) {
  std::string s;
  s += char('a' + m.from.col);
  s += char('0' + (ROWS - 1 - m.from.row));
  s += char('a' + m.to.col);
  s += char('0' + (ROWS - 1 - m.to.row));
  return s;
}

// 数据生产：obs（VN_CH*90）转十六进制文本，供驱动程序落 JQVN。
// 棋盘平面为 0/1；私有歼灭计数平面为 0..5 的小整数，按字节原值编码。
static std::string hex_obs(const ValueInput& v) {
  static const char* hx = "0123456789abcdef";
  constexpr int N = VN_SIZE;
  std::string s;
  s.reserve(N * 2);
  for (int k = 0; k < N; ++k) {
    int b = static_cast<int>(v[k] + 0.5f);
    if (b < 0) b = 0;
    if (b > 255) b = 255;
    s.push_back(hx[b >> 4]);
    s.push_back(hx[b & 15]);
  }
  return s;
}

static std::string hex_network_input_v2(const NetworkInputV2& input) {
  std::array<uint8_t, 260> bytes{};
  constexpr int kPieceBits = 16 * N_SQ;
  for (int i = 0; i < kPieceBits; ++i) {
    const float value = input.board[i];
    if (value != 0.0f && value != 1.0f)
      throw std::runtime_error("network v2 piece plane is not binary");
    if (value == 1.0f) bytes[i / 8] |= static_cast<uint8_t>(1U << (i % 8));
  }
  std::memcpy(bytes.data() + 180, input.global.data(),
              input.global.size() * sizeof(float));

  static const char* hex = "0123456789abcdef";
  std::string out;
  out.reserve(bytes.size() * 2);
  for (uint8_t byte : bytes) {
    out.push_back(hex[byte >> 4]);
    out.push_back(hex[byte & 15]);
  }
  return out;
}

int main(int argc, char** argv) {
  std::set_terminate([] {
    try {
      if (auto error = std::current_exception()) std::rethrow_exception(error);
    } catch (const std::exception& error) {
      std::fprintf(stderr, "[jieqi_uci] unhandled_exception=%s\n", error.what());
    } catch (...) {
      std::fprintf(stderr, "[jieqi_uci] unhandled_exception=unknown\n");
    }
    std::abort();
  });
  std::string model = "build/value_net.onnx", spec = "rulespec.yaml";
  MCTSConfig mc;
#ifdef JIEQI_DEPLOY_COUPLED
  // Production profile; research builds retain their explicit legacy defaults.
  bool legacy_profile = false;
  for (int i = 1; i < argc; ++i) {
    if (std::string(argv[i]) == "--legacy-search" ||
        (std::string(argv[i]) == "--forest-root" && i + 1 < argc &&
         std::string(argv[i + 1]) == "legacy")) legacy_profile = true;
  }
  if (!legacy_profile) {
    mc.worlds = 12;
    mc.sims = 96;
    mc.lambda = 0.0;
    mc.forest_root = 2;
    mc.nn_budget = 2048;
    mc.eval_batch_limit = 256;
  }
#endif
  bool gpu = true, truth_only = false, use_ismcts = false, bench_internals = false;
  bool value_cache = true;
  bool network_v2 = false;
  bool joint_batch_buckets = false;
  bool joint_batch_12 = false;
  int tensorrt_fixed_batch = 0;
  bool warmup_joint_batches = false;
  bool ort_io_binding = false;
  uint64_t seed = 0x12345678;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto nx = [&](const char* d) { return i + 1 < argc ? argv[++i] : d; };
    if (a == "--model") model = nx(model.c_str());
    else if (a == "--network-v2") network_v2 = true;
    else if (a == "--rulespec") spec = nx(spec.c_str());
    else if (a == "--movetime") mc.movetime_ms = std::atoi(nx("0"));
    else if (a == "--worlds") mc.worlds = std::atoi(nx("6"));
    else if (a == "--sims") mc.sims = std::atoi(nx("96"));  // 实测 4× 搜索 = +76 Elo；默认给 96
    else if (a == "--lambda") mc.lambda = std::atof(nx("0.5"));
    // AB-JChess V11 式 tanh 质量聚合（在胜率空间取平均，把极端世界压向和棋）。
    // 作者部署 τ=5000/9 ⇒ 我们刻度上的 2τ/2000 = 0.5555556。0（默认）= 关闭。
    else if (a == "--agg-tau") mc.agg_tau = std::atof(nx("0"));
    else if (a == "--temp") mc.temperature = std::atof(nx("0"));
    else if (a == "--seed") seed = std::strtoull(nx("0"), nullptr, 0);
    else if (a == "--no-value-cache") value_cache = false;
    else if (a == "--value-cache") value_cache = true;
    else if (a == "--cpu") gpu = false;
    else if (a == "--ismcts") use_ismcts = true;
    else if (a == "--graph-chance") {
      use_ismcts = true;
      mc.graph_chance = true;
    }
    else if (a == "--search-architecture") {
      std::string mode = nx("");
      if (mode == "legacy") {
        mc.graph_chance = false;
      } else if (mode == "graph-chance") {
        use_ismcts = true;
        mc.graph_chance = true;
      } else {
        std::fprintf(stderr,
                     "--search-architecture requires legacy or graph-chance\n");
        return 2;
      }
    }
    else if (a == "--graph-depth") mc.graph_depth = std::atoi(nx("16"));
    else if (a == "--graph-check-extensions") mc.graph_check_extensions = std::atoi(nx("0"));
    else if (a == "--graph-transposition-stop") mc.graph_transposition_stop = true;
    else if (a == "--no-graph-transposition-stop") mc.graph_transposition_stop = false;
    else if (a == "--graph-contract-checks") mc.graph_contract_checks = true;
    else if (a == "--graph-history-text-cache") mc.graph_history_text_cache = true;
    else if (a == "--graph-reuse-leaf-material") mc.graph_reuse_leaf_material = true;
    else if (a == "--graph-nn-diagnostics") mc.graph_nn_diagnostics = true;
    else if (a == "--graph-coalesce-evaluations") mc.graph_coalesce_evaluations = true;
    else if (a == "--graph-release-policy-logits") mc.graph_release_policy_logits = true;
    else if (a == "--graph-eager-policy-cache") mc.graph_eager_policy_cache = true;
    else if (a == "--graph-fast-q-cache") mc.graph_fast_q_cache = true;
    else if (a == "--graph-compact-policy") mc.graph_compact_policy = true;
    else if (a == "--graph-arena") mc.graph_arena = true;
    else if (a == "--graph-observer-policy") mc.graph_observer_policy = true;
    else if (a == "--graph-immediate-backup") mc.graph_immediate_backup = true;
    else if (a == "--graph-feedback-pipeline") {
      mc.graph_feedback_pipeline = true;
      mc.graph_immediate_backup = true;
    }
    else if (a == "--graph-reuse-evaluated") mc.graph_reuse_evaluated = true;
    else if (a == "--graph-fpu-reduction") {
      mc.graph_fpu_reduction = true;
      mc.graph_fpu_value = std::atof(nx("0.2"));
    }
    else if (a == "--graph-virtual-loss") mc.graph_virtual_loss = std::atof(nx("1"));
    else if (a == "--graph-recursive-q") mc.graph_recursive_q = true;
    else if (a == "--no-graph-recursive-q") mc.graph_recursive_q = false;
    else if (a == "--graph-stratified-worlds") mc.graph_stratified_world_batches = true;
    else if (a == "--no-graph-stratified-worlds") mc.graph_stratified_world_batches = false;
    else if (a == "--policy-temperature") mc.graph_policy_temperature = std::atof(nx("1"));
    else if (a == "--root-policy-temperature") mc.graph_root_policy_temperature = std::atof(nx("0"));
    else if (a == "--policy-uniform-mix") mc.graph_policy_uniform_mix = std::atof(nx("0"));
    else if (a == "--joint-batch-buckets") joint_batch_buckets = true;
    else if (a == "--joint-batch-buckets-12") {
      joint_batch_buckets = true;
      joint_batch_12 = true;
    }
    else if (a == "--tensorrt-fixed-batch")
      tensorrt_fixed_batch = std::atoi(nx("0"));
    else if (a == "--no-joint-batch-buckets") {
      joint_batch_buckets = false;
      joint_batch_12 = false;
    }
    else if (a == "--warmup-joint-batches") warmup_joint_batches = true;
    else if (a == "--ort-io-binding") ort_io_binding = true;
    else if (a == "--no-ort-io-binding") ort_io_binding = false;
    else if (a == "--truth-only") truth_only = true;
    else if (a == "--truth-mode") mc.truth_mode = true;
    else if (a == "--order") mc.order_untried = true;
    else if (a == "--no-order") mc.order_untried = false;
    else if (a == "--rule-bounds") mc.rule_bounds=true;
    else if (a == "--global-root") mc.global_root=true;
    else if (a == "--actor-plies") mc.actor_plies=std::atoi(nx("0"));
    else if (a == "--actor-worlds") mc.actor_worlds=std::atoi(nx("2"));
    else if (a == "--actor-nn-limit") mc.actor_nn_limit=std::atoi(nx("512"));
    else if (a == "--leaf-rule-plies") mc.leaf_rule_plies=std::atoi(nx("0"));
    else if (a == "--leaf-rule-nodes") mc.leaf_rule_nodes=std::atoi(nx("64"));
    else if (a == "--leaf-rule-total-nodes") mc.leaf_rule_total_nodes=std::atoi(nx("512"));
    else if (a == "--adaptive-internal") mc.adaptive_internal = std::atoi(nx("0"));
    else if (a == "--internal-widen") mc.internal_widen = std::atof(nx("0"));
    else if (a == "--internal-ready-only") mc.internal_ready_only = true;
    else if (a == "--order-net") mc.order_net_top = std::atoi(nx("8"));
    else if (a == "--minimax") mc.minimax_backup = true;
    else if (a == "--proven-results") mc.proven_results = true;
    else if (a == "--abj-search-rules") mc.abj_search_rules=true;
    else if (a == "--strict-rules") mc.lite_rules = false;
    else if (a == "--batch-rounds") mc.batch_rounds = std::atoi(nx("1"));
    else if (a == "--bench-internals") bench_internals = true;
    else if (a == "--c-puct") mc.c_puct = std::atof(nx("1.5"));
    else if (a == "--opp-avg") mc.opp_avg = true;
    else if (a == "--rollout-search") mc.search_mode = 1;
    else if (a == "--rollouts") mc.rollouts = std::atoi(nx("64"));
    else if (a == "--rollout-depth") mc.rollout_depth = std::atoi(nx("16"));
    else if (a == "--rollout-topk") mc.rollout_topk = std::atoi(nx("8"));
    else if (a == "--prior-depth") mc.prior_depth = std::atoi(nx("3"));
    else if (a == "--prior-mode") mc.prior_mode = std::atoi(nx("1"));
    // ★ 根后继惰性评估（性能）—— 默认关闭以保持原行为 ✓
    else if (a == "--lazy-root") mc.lazy_root = true;
    else if (a == "--no-lazy-root") mc.lazy_root = false;
    // Accept old launch scripts while restoring eager terminal detection.
    else if (a == "--lazy-untried") {
      mc.lazy_untried = false;
      std::fprintf(stderr, "[jieqi_uci] --lazy-untried retired: using eager terminal checks\n");
    }
    else if (a == "--no-lazy-untried") mc.lazy_untried = false;
    // 【关键】prior_beta 是 PUCT 里先验的 softmax 系数；
    // 默认 0.0 会让 prior = softmax(0*hp) = 均匀，等于【先验完全失效】。
    // 之前没有这个开关，导致"策略先验"实验实际上是空操作。
    else if (a == "--prior-beta") mc.prior_beta = std::atof(nx("0.3"));
    else if (a == "--policy-model") mc.policy_model_path = nx("");
    else if (a == "--root-policy") mc.root_policy_path = nx("");
    else if (a == "--root-policy-mode") mc.root_policy_mode = std::atoi(nx("0"));
    else if (a == "--root-policy-mix") mc.root_policy_mix = std::atof(nx("0.5"));
    else if (a == "--open-pawn") mc.open_pawn = true;
    else if (a == "--gumbel-root") mc.gumbel_root = true;
    // 揭棋软性偏置：系数串形如 "phase=8,pool=-4,unknown=6,qsafety=12"
    else if (a == "--reveal-params") mc.reveal = RevealParams::parse(nx(""));
    else if (a == "--reveal-scale") mc.reveal_scale = std::atof(nx("1024"));
    else if (a == "--gumbel-m") mc.gumbel_m = std::atoi(nx("12"));
    else if (a == "--gumbel-c-visit") mc.gumbel_c_visit = std::atof(nx("50"));
    else if (a == "--gumbel-c-scale") mc.gumbel_c_scale = std::atof(nx("1"));
    else if (a == "--qsearch") mc.qsearch = true;
    else if (a == "--qsearch-depth") mc.qsearch_depth = std::atoi(nx("4"));
    else if (a == "--qsearch-scale") mc.qsearch_scale = std::atof(nx("0.1"));
    else if (a == "--mask-true") mc.mask_true = true;
    else if (a == "--balanced-worlds") mc.balanced_worlds = true;
    else if (a == "--stratify-reveal") mc.stratify_reveal = true;
    else if (a == "--adaptive-reveal-pilot") mc.adaptive_reveal_pilot = std::atoi(nx("0"));
    else if (a == "--stratify-each-root") mc.stratify_each_root = true;
    else if (a == "--forest-root") {
      std::string mode = nx("");
      if (mode == "legacy") mc.forest_root = 0;
      else if (mode == "iid") mc.forest_root = 1;
      else if (mode == "coupled") mc.forest_root = 2;
      else { std::fprintf(stderr, "--forest-root requires legacy, iid or coupled\n"); return 2; }
    }
    else if (a == "--legacy-search") { /* Defaults selected before parsing. */ }
    else if (a == "--forest-verify") mc.forest_verify = true;
    else if (a == "--observation-reply") {
      std::string mode = nx("");
      if (mode == "off") mc.observation_reply = 0;
      else if (mode == "control") mc.observation_reply = 1;
      else if (mode == "shared") mc.observation_reply = 2;
      else { std::fprintf(stderr, "--observation-reply requires off, control or shared\n"); return 2; }
    }
    else if (a == "--stratify-slot") {
      std::string sq = nx("");
      if (sq.size() != 2 || sq[0] < 'a' || sq[0] > 'i' || sq[1] < '0' || sq[1] > '9') {
        std::fprintf(stderr, "invalid --stratify-slot (expected UCI square)\n"); return 2;
      }
      mc.stratify_slot = Position(9 - (sq[1] - '0'), sq[0] - 'a').index();
    }
    else if (a == "--nn-budget") mc.nn_budget = std::atoi(nx("0"));
    else if (a == "--observation-audit") mc.observation_audit = true;
    else if (a == "--observation-batch") mc.observation_batch = true;
    else if (a == "--observation-wide") mc.observation_wide = true;
    else if (a == "--observation-conflict-trace") mc.observation_conflict_trace = true;
    else if (a == "--observation-multiple-only") mc.observation_multiple_only = true;
    else if (a == "--forest-terminal-check") mc.forest_terminal_check = true;
    else if (a == "--world-stats") mc.world_stats = true;
    else if (a == "--eval-batch-limit") mc.eval_batch_limit = std::atoi(nx("0"));

    else if (a == "--dump-leaves") mc.dump_leaves_prefix = nx("");
    else if (a == "--dump-leaves-cap") mc.dump_leaves_cap = std::atoi(nx("2000"));
  }

  Rules rules(load_rulespec_file(spec),mc.abj_search_rules);
  if (network_v2 && (!mc.graph_chance || truth_only || bench_internals)) {
    std::fprintf(stderr, "--network-v2 requires graph-chance search\n");
    return 2;
  }
  if (use_ismcts && (mc.stratify_reveal || mc.stratify_each_root || mc.forest_root || mc.adaptive_reveal_pilot || mc.nn_budget > 0 || mc.world_stats)) {
    std::fprintf(stderr, "reveal/budget diagnostics require PIMC\n"); return 2;
  }
  if (mc.graph_chance && (mc.search_mode || mc.observation_reply || mc.root_policy_mode ||
                          mc.prior_mode || mc.gumbel_root || mc.qsearch)) {
    std::fprintf(stderr, "graph-chance requires the plain IS-MCTS option set\n");
    return 2;
  }
  std::unique_ptr<OnnxEvaluator> ev;
  // ---- 内置微基准（--bench-internals）----
  // 目的：把"每节点约 0.35ms"的真实构成拆开，避免继续靠猜做性能优化。
  if (bench_internals) {
    Rules rules(load_rulespec_file(spec),mc.abj_search_rules);
    TrueState s(rules);
    s.init_random(960000);
    MoveGenerator gen(rules);
    Rng rng(1234567);
    for (int i = 0; i < 6; ++i) {
      std::vector<Move> ms =
          gen.generate_legal(s.board(), s.side_to_move(), &s.rule_context());
      if (ms.empty()) break;
      s.apply(ms[rng.next() % ms.size()]);
    }
    std::vector<Move> mv =
        gen.generate_legal(s.board(), s.side_to_move(), &s.rule_context());
    volatile size_t sink = 0;
    auto timeit = [&](const char* name, int n, auto fn) {
      fn();  // 预热
      auto t0 = std::chrono::steady_clock::now();
      for (int i = 0; i < n; ++i) fn();
      auto t1 = std::chrono::steady_clock::now();
      double us = std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0)
                      .count() /
                  double(n);
      std::printf("%-24s %9.2f us/次\n", name, us);
      std::fflush(stdout);
    };
    std::printf("局面: ply=%d 着法数=%d\n", s.ply(), (int)mv.size());
    timeit("TrueState 拷贝", 30000, [&] { TrueState c = s; sink += (size_t)c.ply(); });
    timeit("apply_lite(搜索用)", 30000, [&] {
      TrueState c = s;
      c.apply_lite(mv[0]);
      sink += (size_t)c.ply();
    });
    timeit("apply(一步)", 30000, [&] {
      TrueState c = s;
      c.apply(mv[0]);
      sink += (size_t)c.ply();
    });
    timeit("generate_legal", 5000, [&] {
      auto v = gen.generate_legal(s.board(), s.side_to_move(), &s.rule_context());
      sink += v.size();
    });
    timeit("heuristic_prior x1", 100000,
           [&] { sink += (size_t)heuristic_prior(rules, s, mv[0]); });
    timeit("heuristic_prior 全着法", 3000, [&] {
      double a = 0;
      for (const Move& m : mv) a += heuristic_prior(rules, s, m);
      sink += (size_t)a;
    });
    timeit("build_value_input", 30000, [&] {
      ValueInput v = build_value_input(s, s.side_to_move());
      sink += (size_t)v[0];
    });
    timeit("in_check(对方)", 100000,
           [&] { sink += (size_t)rules.in_check(s.board(), other(s.side_to_move())); });
    timeit("generate_pseudo", 5000, [&] {
      auto v = gen.generate_pseudo(s.board(), s.side_to_move());
      sink += v.size();
    });
    timeit("generate_legal(ctx=null)", 5000, [&] {
      auto v = gen.generate_legal(s.board(), s.side_to_move(), nullptr);
      sink += v.size();
    });
    timeit("rules.legal x1(+ctx)", 50000, [&] {
      sink += (size_t)rules.legal(s.board(), mv[0], s.side_to_move(), &s.rule_context());
    });
    timeit("rules.legal x1(no ctx)", 50000, [&] {
      sink += (size_t)rules.legal(s.board(), mv[0], s.side_to_move(), nullptr);
    });
    timeit("checking_pieces", 20000, [&] {
      auto v = rules.checking_pieces(s.board(), s.side_to_move());
      sink += v.size();
    });
    timeit("detect_chase", 20000, [&] {
      PieceId a, b2;
      sink += (size_t)rules.detect_chase(s.board(), s.side_to_move(), PieceId{}, a, b2);
    });
    timeit("compute_public_hash", 20000, [&] { sink += (size_t)s.public_hash(); });
    const PieceId mover_id =
        s.board().get(mv[0].from) ? s.board().get(mv[0].from)->id : PieceId{};
    timeit("perpetual_forbidden", 50000, [&] {
      bool a = false, b2 = false;
      sink += (size_t)rules.perpetual_forbidden(s.board(), s.side_to_move(),
                                                mover_id, s.rule_context(), a, b2);
    });
    std::printf("sink=%zu\n", (size_t)sink);
    return 0;
  }

  if(mc.abj_search_rules && use_ismcts)throw std::invalid_argument("ABJ search profile requires BeliefSearch");
  if (mc.graph_check_extensions < 0 || mc.graph_check_extensions > 16) {
    std::fprintf(stderr, "--graph-check-extensions must be in [0,16]\n");
    return 2;
  }
  if (!std::isfinite(mc.graph_policy_temperature) || mc.graph_policy_temperature <= 0.0 ||
      !std::isfinite(mc.graph_root_policy_temperature) || mc.graph_root_policy_temperature < 0.0 ||
      !std::isfinite(mc.graph_policy_uniform_mix) ||
      mc.graph_policy_uniform_mix < 0.0 || mc.graph_policy_uniform_mix > 1.0)
    throw std::invalid_argument("policy temperature must be positive and uniform mix in [0,1]");
  std::unique_ptr<BeliefSearch> search;
  std::unique_ptr<IsMctsSearch> is_search;
  if (!truth_only) {
    ev = std::make_unique<OnnxEvaluator>(model, 1, gpu, network_v2,
                                         tensorrt_fixed_batch);
    ev->set_joint_batch_buckets(joint_batch_buckets, joint_batch_12);
    if (ort_io_binding) ev->set_io_binding(true);
    ev->set_value_cache(value_cache ? 4096 : 0);
    if (warmup_joint_batches && network_v2) {
      const int64_t warmup_us = ev->warmup_joint_batch_shapes(32);
      std::fprintf(stderr,
                   "[jieqi_uci] joint_batch_warmup=1 fixed_batch=%d max_batch=%d elapsed_us=%lld\n",
                   ev->tensorrt_fixed_batch(),
                   ev->tensorrt_fixed_batch() > 0 ? ev->tensorrt_fixed_batch() : 32,
                   static_cast<long long>(warmup_us));
    }
    if (mc.graph_feedback_pipeline) ev->enable_cross_request_batching(32, 0);
    if (use_ismcts) {
      is_search = std::make_unique<IsMctsSearch>(rules, *ev, mc);
    } else {
      search = std::make_unique<BeliefSearch>(rules, *ev, mc);
    }
    std::fprintf(stderr, "[jieqi_uci] cuda_ep=%d tensorrt_ep=%d trt_fixed_batch=%d io_binding=%d worlds=%d sims=%d ismcts=%d graph_chance=%d graph_depth=%d graph_recursive_q=%d mask_true=%d balanced=%d\n",
                 ev->cuda_active() ? 1 : 0, ev->tensorrt_active() ? 1 : 0,
                 ev->tensorrt_fixed_batch(), ev->io_binding_active() ? 1 : 0,
                 mc.worlds, mc.sims,
                 use_ismcts ? 1 : 0, mc.graph_chance ? 1 : 0, mc.graph_depth,
                 mc.graph_recursive_q ? 1 : 0,
                 mc.mask_true ? 1 : 0,
                 mc.balanced_worlds ? 1 : 0);
    std::fprintf(stderr, "[jieqi_uci] forest_root=%d nn_budget=%d lambda=%.6f eval_batch_limit=%d\n",
                 mc.forest_root, mc.nn_budget, mc.lambda, mc.eval_batch_limit);
    if (mc.graph_chance && !mc.mask_true)
      std::fprintf(stderr,
                   "[jieqi_uci] graph-chance forces hidden identity masking\n");
  } else {
    std::fprintf(stderr, "[jieqi_uci] truth-only mode (no model loaded)\n");
  }
  std::unique_ptr<TrueState> st;
  uint64_t game_seed = seed;
  // Optional diagnostic stream. Default searches retain their historical key.
  // Changing this seed must never change the hidden deal or observed history.
  bool search_seed_override = false;
  uint64_t search_seed = 0;
  int game_counter = 0;

  std::printf("id name Jieqi Belief-MCTS v0.1\n");
  std::printf("id author jieqi-ai\n");
  std::printf("info string configuration via CLI; query jqconfig\n");
  std::printf("uciok\n");
  std::fflush(stdout);

  std::string line;
  while (std::getline(std::cin, line)) {
    std::istringstream iss(line);
    std::string tok;
    iss >> tok;
    if (tok == "uci") {
      std::printf("uciok\n");
    } else if (tok == "isready") {
      std::printf("readyok\n");
    } else if (tok == "ucinewgame") {
      search_seed_override = false;
      if (is_search) is_search->clear_graph_context();
      ++game_counter;  // 确定性派生当局真相种子，可复现
      game_seed = splitmix64_const(seed ^ (uint64_t)game_counter *
                                               0x9E3779B97F4A7C15ULL);
      st.reset();
    } else if (tok == "jqbudget") {
      int simulations = 0, movetime = -1;
      std::string extra;
      if (!(iss >> simulations >> movetime) || (iss >> extra) ||
          simulations < 1 || simulations > 10000000 || movetime < 0 ||
          movetime > 60000 || truth_only || !ev || !mc.graph_chance) {
        std::printf("budget error invalid\n");
      } else {
        mc.sims = simulations;
        mc.movetime_ms = movetime;
        if (use_ismcts) is_search = std::make_unique<IsMctsSearch>(rules, *ev, mc);
        else search = std::make_unique<BeliefSearch>(rules, *ev, mc);
        std::printf("budget ok sims=%d movetime_ms=%d\n", mc.sims, mc.movetime_ms);
      }
    } else if (tok == "setoption") {
      std::printf("error setoption unsupported; use CLI and query jqconfig\n");
    } else if (tok == "jqconfig") {
      std::printf("feedback_config pipeline=%d reuse_evaluated=%d service=%d\n",
          int(mc.graph_feedback_pipeline),int(mc.graph_reuse_evaluated),
          int(ev && ev->cross_request_batching_active()));
      std::printf("ruleprofile native_abj=%d revision=%s family=%s natural_enabled=%d natural_plies=%d repetition_enabled=%d move_limit_enabled=%d\n",int(rules.native_abj()),rules.spec().spec_revision.c_str(),rules.spec().rule_family.c_str(),int(rules.spec().natural_enabled),rules.spec().natural_plies,int(rules.spec().repetition_enabled),int(rules.spec().move_limit_enabled));
      std::printf("config worlds=%d sims=%d lambda=%.9g graph_chance=%d graph_depth=%d move_limit_plies=%d natural_plies=%d truth_only=%d network_v2=%d graph_recursive_q=%d joint_buckets=%d joint_bucket_12=%d policy_temperature=%.9g root_policy_temperature=%.9g policy_uniform_mix=%.9g graph_check_extensions=%d batch_rounds=%d c_puct=%.9g\n",
                  mc.worlds,mc.sims,mc.lambda,mc.graph_chance?1:0,mc.graph_depth,
                  rules.spec().move_limit_plies,rules.spec().natural_plies,truth_only?1:0,
                  network_v2?1:0,mc.graph_recursive_q?1:0,
                  joint_batch_buckets?1:0,joint_batch_12?1:0,
                  mc.graph_policy_temperature,mc.graph_root_policy_temperature,
                  mc.graph_policy_uniform_mix,mc.graph_check_extensions,
                  mc.batch_rounds,mc.c_puct);
      std::printf("search_experiments coalesce=%d immediate_backup=%d fpu_reduction=%d fpu_value=%.9g virtual_loss=%.9g asynchronous_transfers=%d\n",
                  mc.graph_coalesce_evaluations?1:0,mc.graph_immediate_backup?1:0,
                  mc.graph_fpu_reduction?1:0,mc.graph_fpu_value,mc.graph_virtual_loss,
                  (ev && ev->asynchronous_transfers())?1:0);
      std::printf("policy_storage release_logits=%d eager_cache=%d fast_q_cache=%d compact_policy=%d arena=%d observer_policy=%d\n",
                  mc.graph_release_policy_logits?1:0,mc.graph_eager_policy_cache?1:0,
                  mc.graph_fast_q_cache?1:0,mc.graph_compact_policy?1:0,mc.graph_arena?1:0,
                  mc.graph_observer_policy?1:0);
    } else if (tok == "position") {
      std::string kind, word;
      iss >> kind;
      bool valid = kind == "startpos";
      auto next = std::make_unique<TrueState>(rules);
      next->init_random(game_seed);
      if(iss >> word) {
        if(word != "moves")valid=false;
        while(valid && (iss >> word)) {
          if(word.size()!=4 || word[0]<'a' || word[0]>'i' || word[2]<'a' || word[2]>'i' ||
             word[1]<'0' || word[1]>'9' || word[3]<'0' || word[3]>'9' ||
             !next->apply_checked(parse_uci(word)))valid=false;
        }
      }
      if(valid)st=std::move(next);
      else std::printf("error position invalid; state unchanged; only startpos moves supported\n");
    } else if (tok == "jieqifen") {
      std::string who;
      iss >> who;
      if (st) {
        if (who == "red")
          std::printf("fen %s\n", viewer_fen(*st, Player::RED).c_str());
        else if (who == "black")
          std::printf("fen %s\n", viewer_fen(*st, Player::BLACK).c_str());
        else
          std::printf("fen %s\n", public_fen(*st).c_str());  // 向后兼容
      }
    } else if (tok == "jqseed") {
      // 数据生产：驱动程序显式指定当局真相种子并重置局面。
      std::string vs;
      iss >> vs;
      game_seed = std::strtoull(vs.c_str(), nullptr, 10);
      search_seed_override = false;
      if (is_search) is_search->clear_graph_context();
      st = std::make_unique<TrueState>(rules);
      st->init_random(game_seed);
      std::printf("ok seed %llu\n", (unsigned long long)game_seed);
    } else if(tok=="jqsetup") {
      std::string cells,side,red,black,seedtext,extra;iss>>cells;
      if(cells=="off") {ui_setup::context={};if(is_search)is_search->clear_graph_context();std::printf("setup off\n");}
      else if(!(iss>>side>>red>>black>>seedtext)||(iss>>extra))std::printf("setup error arguments\n");
      else {
        char* end=nullptr;errno=0;uint64_t seed=std::strtoull(seedtext.c_str(),&end,10);std::string error;
        if(seedtext.empty()||seedtext.front()=='-'||!end||*end||errno==ERANGE)std::printf("setup error seed\n");
        else if(ui_load_setup(rules,cells,side,red,black,seed,st,error)) {
          game_seed=seed;search_seed_override=false;if(is_search)is_search->clear_graph_context();std::printf("setup ok\n");
        }else std::printf("setup error %s\n",error.c_str());
      }
    } else if(tok=="jqanalysis") {
      std::string mode;iss>>mode;
      if(mode!="on"&&mode!="off")throw std::invalid_argument("analysis mode");
#if defined(_WIN32)
      _putenv_s("JIEQI_UI_CONTINUOUS",mode=="on"?"1":"0");
#else
      setenv("JIEQI_UI_CONTINUOUS",mode=="on"?"1":"0",1);
#endif
      std::printf("analysisok %s\n",mode.c_str());
    } else if (tok == "jqcapabilities") {
      std::printf("capabilities searchseed=1 teacher_history=1 architecture_contracts=1 observer_input_v3=1 legal_moves=1 root_visits=1\n");
    } else if (tok == "jqfeaturesv2") {
      if (!st) {
        std::printf("featuresv2 none\n");
      } else {
        const Player viewer = st->side_to_move();
        Observation obs = build_observation(*st, viewer);
        BeliefState belief = build_belief(rules, obs);
        NetworkInputV2 input =
            build_network_input_v2(obs, belief, rules.spec());
        std::printf("featuresv2 ply=%d side=%d encoding=pack16le-f32le hex=%s\n",
                    st->ply(), static_cast<int>(viewer),
                    hex_network_input_v2(input).c_str());
      }
    } else if (tok == "jqlegal") {
      if (!st) {
        std::printf("legal none\n");
      } else {
        MoveGenerator movegen(rules);
        const auto legal = movegen.generate_legal(
            st->board(), st->side_to_move(), &st->rule_context());
        std::printf("legal ply=%d side=%d count=%zu moves=", st->ply(),
                    static_cast<int>(st->side_to_move()), legal.size());
        for (size_t i = 0; i < legal.size(); ++i) {
          if (i) std::putchar(',');
          std::printf("%s", to_uci(legal[i]).c_str());
        }
        std::putchar('\n');
      }
    } else if (tok == "jqsearchseed") {
      std::string vs;
      iss >> vs;
      if (vs == "default") {
        search_seed_override = false;
        std::printf("ok searchseed default\n");
      } else {
        char* end = nullptr;
        errno = 0;
        unsigned long long parsed = std::strtoull(vs.c_str(), &end, 10);
        if (vs.empty() || vs.front() == '-' || !end || *end || errno == ERANGE) {
          std::printf("error searchseed invalid\n");
        } else {
          search_seed = static_cast<uint64_t>(parsed);
          search_seed_override = true;
          std::printf("ok searchseed %llu\n", parsed);
        }
      }
    } else if (tok == "jqapply") {
      // 数据生产：在当前真相局面上应用一步 UCI 着法。
      std::string ms;
      iss >> ms;
      if (!st) {
        st = std::make_unique<TrueState>(rules);
        st->init_random(game_seed);
      }
      bool ok = false;
      std::string extra;
      if(ms.size()==4 && ms[0]>='a' && ms[0]<='i' && ms[2]>='a' && ms[2]<='i' &&
         ms[1]>='0' && ms[1]<='9' && ms[3]>='0' && ms[3]<='9' && !(iss>>extra))
        ok=st->apply_checked(parse_uci(ms));
      std::printf("apply %s res=%d ply=%d\n", ok ? "ok" : "illegal",
                  st ? (int)st->result() : 0, st ? st->ply() : 0);
    } else if (tok == "jqteacherfen") {
      std::string who;iss>>who;
      if(!st || (who!="red" && who!="black"))std::printf("error teacher viewer/state\n");
      else {
        Player viewer=who=="red"?Player::RED:Player::BLACK;
        auto belief=build_belief(rules,build_observation(*st,viewer));
        std::string board=public_fen(*st).substr(0,public_fen(*st).find(' ')),pool;
        for(int k=0;k<2;++k)for(auto t:{PieceType::R,PieceType::A,PieceType::C,PieceType::P,PieceType::N,PieceType::B}){
          int count=belief.residual[k][int(t)];if(!count)continue;
          char c=kLetterUpper[int(t)];pool+=k?char(std::tolower((unsigned char)c)):c;pool+=std::to_string(count);
        }
        std::printf("teacherfen %s %s %s %d %d\n",board.c_str(),st->side_to_move()==Player::RED?"w":"b",
                    pool.empty()?"-":pool.c_str(),st->no_progress(),1+st->ply()/2);
      }
    } else if (tok == "jqteacher") {
      std::string who;iss>>who;
      if(!st || (who!="red" && who!="black"))std::printf("error teacher viewer/state\n");
      else {
        Player viewer=who=="red"?Player::RED:Player::BLACK;
        TrueState initial(rules);initial.init_random(0);
        std::string initial_fen=public_fen(initial);
        std::istringstream fs(initial_fen);std::string board,pool,side,unused;
        fs>>board>>pool>>side;
        std::string command="position fen "+board+" w "+pool+" 0 1 moves";
        for(const auto& rec:st->history()){
          command+=" "+to_uci(Move(rec.from,rec.to));
          auto letter=[](PieceType t,Player owner){char c=kLetterUpper[int(t)];return owner==Player::RED?c:char(std::tolower((unsigned char)c));};
          if(rec.mover_dark)command+=letter(rec.revealed_type,rec.side);
          if(rec.cap.target_dark){
            PieceType known=rec.cap.dark_type_public?rec.cap.revealed_type:PieceType::NONE;
            for(const auto& pc:st->private_captures(viewer))if(pc.ply==rec.ply)known=pc.type;
            if(known!=PieceType::NONE)command+=letter(known,other(rec.side));
          }
        }
        std::printf("teacher %s\n",command.c_str());
      }
    } else if(tok=="jqabjstate"){
      if(!st || !st->rule_context().native_abj)std::printf("abjstate off\n");
      else {auto p=st->rule_context().native_abj;auto j=p->search_judgment(0);
        std::printf("abjstate counter=%d action=%d count=%d root_judged=%d root_value=%d bytes=%llu\n",p->counter(),p->action(),p->count(),int(j.judged),j.value,(unsigned long long)AbjRuleState::storage_bytes());}
    } else if (tok == "jqresult") {
      if (st)
        std::printf("result %d ply=%d\n", (int)st->result(), st->ply());
      else
        std::printf("result 0 ply=0\n");
    } else if (tok == "jqtruefen") {
      // 价值蒸馏打标签用：输出真实棋盘 FEN（与 jqsample 的真身填充输入同一棋盘）。
      if (st) std::printf("fen %s\n", true_fen(*st).c_str());
    } else if (tok == "jqsample") {
      // 数据生产：输出当前行棋方视角 obs（hex 1350 字节）；可选 viewer 参数。
      if (st) {
        Player side = st->side_to_move();
        std::string vw;
        if (iss >> vw) {
          if (vw == "red") side = Player::RED;
          else if (vw == "black") side = Player::BLACK;
        }
        ValueInput vi = build_value_input(*st, side);
        std::printf("sample ply=%d side=%d obs=%s\n", st->ply(),
                    static_cast<int>(side), hex_obs(vi).c_str());
      }
    } else if (tok == "jqdiag") {
      // 诊断（不改任何搜索/评估行为）：同一公开局面下同时给出
      //   (a) 真身填充 tensor 的 value（= 训练输入分布）
      //   (b) M 个 ConstrainedSampler 采样世界 tensor 的 value（= 推理输入分布）
      // 用途：量化"训练填真身 / 推理填采样"这一输入分布差异对价值精度的影响。
      int M = 32;
      iss >> M;
      if (!st || !ev) {
        std::printf("diag none\n");
      } else {
        Player us = st->side_to_move();
        ValueInput vt = build_value_input(*st, us);
        Observation obs = build_observation(*st, us);
        BeliefState belief = build_belief(st->rules(), obs);
        uint64_t wkey = splitmix64_const(
            st->game_seed() ^
            (uint64_t)st->ply() * 0x9E3779B97F4A7C15ULL ^
            (us == Player::RED ? 0x44494147524544ULL : 0x44494147424C41ULL));
        ConstrainedSampler samp(st->rules(), belief, wkey);
        std::vector<ValueInput> xs;
        xs.reserve(M + 1);
        xs.push_back(vt);
        for (int i = 0; i < M; ++i) {
          InitialWorld w = samp.sample(i);
          TrueState c(st->rules());
          c.init_from_world(w);
          bool good = true;
          for (const PublicRecord& rec : obs.public_history) {
            Move m(rec.from, rec.to);
            if (!st->rules().legal(c.board(), m, rec.side) ||
                !c.apply(m, /*evaluate_terminal=*/false)) {
              good = false;
              break;
            }
          }
          if (!good) continue;
          c.reevaluate_terminal();
          xs.push_back(build_value_input(c, us));
        }
        std::vector<float> v = ev->PredictBatch(xs);
        double sum = 0.0, sq = 0.0;
        float mn = 1e9f, mx = -1e9f;
        std::string vals;
        for (size_t i = 1; i < v.size(); ++i) {
          sum += v[i];
          sq += static_cast<double>(v[i]) * v[i];
          mn = std::min(mn, v[i]);
          mx = std::max(mx, v[i]);
          vals += std::to_string(v[i]);
          vals += ',';
        }
        int n = static_cast<int>(v.size()) - 1;
        double mean = n ? sum / n : 0.0;
        double sd = n ? std::sqrt(std::max(0.0, sq / n - mean * mean)) : 0.0;
        std::printf(
            "diag ply=%d side=%d truth=%.4f n=%d mean=%.4f sd=%.4f "
            "min=%.4f max=%.4f vals=%s\n",
            st->ply(), static_cast<int>(us), v.empty() ? 0.0f : v[0], n, mean,
            sd, n ? mn : 0.0f, n ? mx : 0.0f, vals.c_str());
      }
    } else if (tok == "go" || tok == "jqdecide") {
      bool want_stats = (tok == "jqdecide");
      if (!search && !is_search) {
        std::fprintf(stderr, "[jieqi_uci] go unavailable in truth-only mode\n");
        std::printf("bestmove (none)\n");
      } else {
        if (!st) {
          st = std::make_unique<TrueState>(rules);
          st->init_random(game_seed);
        }
        Player us = st->side_to_move();
        uint64_t dkey =
            splitmix64_const((search_seed_override ? search_seed : game_seed) ^
                             (uint64_t)st->ply() * 0x9E3779B97F4A7C15ULL);
        if (want_stats)
          std::printf("searchkey %llu\n", (unsigned long long)dkey);
        auto cache_before = ev->cache_stats();
        auto rows_before = ev->network_rows(), calls_before = ev->network_calls();
        const auto pipeline_before = ev->pipeline_stats();
        std::vector<ActionStat> dbg_stats;
        Move bm;
        if (is_search) {
          bm = is_search->choose_move(
              *st, us, dkey, want_stats ? &dbg_stats : nullptr);
        } else {
          bm = search->choose_move(
              *st, us, dkey, want_stats ? &dbg_stats : nullptr);
        }
        if (want_stats) {
          // 根访问分布：按 visits 降序，供 policy 标签 / ActionStat 诊断。
          std::vector<ActionStat> ordered = dbg_stats;
          std::sort(ordered.begin(), ordered.end(),
                    [](const ActionStat& a, const ActionStat& b) {
                      return a.visits > b.visits;
                    });
          for (const auto& s : ordered) {
            std::printf(
                "rootstat move=%s visits=%d mean=%.4f stddev=%.4f score=%.4f\n",
                to_uci(s.move).c_str(), s.visits, s.mean, s.stddev, s.score);
          }
          if (is_search && mc.graph_chance) {
            for (const auto& s : ordered) {
              const auto& t = s.sampled_terminals;
              const uint64_t terminal_n = t.wins + t.losses + t.draws;
              const double mean_plies = terminal_n
                  ? static_cast<double>(t.plies_sum) / terminal_n : -1.0;
              std::printf(
                  "rootdiag move=%s sample_terminals=%llu sample_wins=%llu "
                  "sample_losses=%llu sample_draws=%llu sample_terminal_plies_mean=%.4f "
                  "sample_terminal_plies_min=%d sample_terminal_plies_max=%d "
                  "opponent_reply_samples=%llu\n",
                  to_uci(s.move).c_str(), (unsigned long long)terminal_n,
                  (unsigned long long)t.wins, (unsigned long long)t.losses,
                  (unsigned long long)t.draws, mean_plies, t.min_plies, t.max_plies,
                  (unsigned long long)s.opponent_reply_samples);
              const size_t reply_count = std::min<size_t>(5, s.opponent_replies.size());
              for (size_t i = 0; i < reply_count; ++i) {
                const auto& reply = s.opponent_replies[i];
                const auto& rt = reply.terminal;
                const uint64_t reply_terminal_n = rt.wins + rt.losses + rt.draws;
                const double reply_mean_plies = reply_terminal_n
                    ? static_cast<double>(rt.plies_sum) / reply_terminal_n : -1.0;
                std::printf(
                    "rootreply root=%s move=%s samples=%llu sample_terminals=%llu "
                    "sample_wins=%llu sample_losses=%llu sample_draws=%llu "
                    "sample_terminal_plies_mean=%.4f\n",
                    to_uci(s.move).c_str(), to_uci(reply.move).c_str(),
                    (unsigned long long)reply.samples,
                    (unsigned long long)reply_terminal_n,
                    (unsigned long long)rt.wins, (unsigned long long)rt.losses,
                    (unsigned long long)rt.draws, reply_mean_plies);
              }
            }
          }
          // ★ 支柱③（价值蒸馏标签）：输出【搜索对所选用着法的期望值】。
          // ActionStat::mean 的注释明确写着"行棋方视角"，与训练标签 z 的约定
          // （行棋方视角 ±1）完全一致 → 可以直接当标签用，无需符号翻转 ✓。
          // 作者 AB-JChess 的 train_v8.py:714 里 --lambda 默认 1.0，含义就是
          // "完全不用对局胜负，只用引擎自己搜索出的期望胜率做蒸馏" ✓。
          double rootvalue = 0.0;
          bool rv_found = false;
          for (const auto& s : ordered) {
            if (s.move == bm) { rootvalue = s.mean; rv_found = true; break; }
          }
          // 兜底：着法不在统计表里（例如回退着法）时取访问最多者
          if (!rv_found && !ordered.empty()) rootvalue = ordered.front().mean;
          std::printf("rootvalue %.4f\n", rootvalue);
        }
        // 等算力实验的前提：报告本步的【实际网络评估次数】与根着法数。
        // 口径：总量 ≈ K × (根着法数 + sims)，所以固定 K×sims 并不等于固定算力 ✗。
        // 注意：IS-MCTS 路径下 search 为空 ✗（只有 is_search）→ 必须分支 ✓
        if (search) {
          std::printf("stats nn_evals=%d nn_us=%lld worlds=%d sims=%d\n",
                      search->last_nn_evals(),
                      (long long)search->last_nn_us(), mc.worlds, mc.sims);
          if (want_stats && (mc.stratify_reveal || mc.stratify_each_root || mc.forest_root || mc.adaptive_reveal_pilot || mc.nn_budget > 0 || mc.world_stats)) {
            const auto& ss = search->last_sampling();
            std::string focal = ss.slot < 0 ? "none" :
                to_uci(Move(pos_from_index(ss.slot), pos_from_index(ss.slot))).substr(0, 2);
            std::printf("sampling slot=%s stratified=%d possible=%d covered=%d weight_ess=%.6f budget=%d counts=%d,%d,%d,%d,%d,%d,%d pilot=%d rank=%d pilot_gap_var=%.9f root_strata_actions=%d\n",
                        focal.c_str(), ss.stratified ? 1 : 0, ss.possible_types,
                        ss.covered_types, ss.weight_ess, mc.nn_budget,
                        ss.counts[0], ss.counts[1], ss.counts[2], ss.counts[3],
                        ss.counts[4], ss.counts[5], ss.counts[6], ss.pilot_worlds,
                        ss.focal_candidate_rank, ss.pilot_gap_variance, ss.stratified_root_actions);
            if (mc.forest_root)
              std::printf("forest mode=%d actions=%d particles=%d jobs=%d exhausted=%d\n",
                          mc.forest_root, ss.forest_actions, ss.forest_particles,
                          ss.forest_jobs, ss.forest_exhausted ? 1 : 0);
            if (mc.observation_reply)
              std::printf("observation mode=%d groups=%d policy_evals=%d restricted=%d fallback=%d\n",
                          mc.observation_reply, ss.observation_groups, ss.observation_policy_evals,
                          ss.observation_restricted_particles, ss.observation_fallback_particles);
            if (mc.observation_reply)
              std::printf("observationtime group_us=%lld prepare_us=%lld policy_nn_us=%lld apply_us=%lld audit_us=%lld audit_evals=%d\n",
                  (long long)ss.observation_group_us, (long long)ss.observation_prepare_us,
                  (long long)ss.observation_nn_us, (long long)ss.observation_apply_us,
                  (long long)ss.observation_audit_us, ss.observation_audit_evals);
            if (mc.observation_reply)
              std::printf("observationcoverage wide_groups=%d singleton_skipped=%d unstable=%d\n",
                  ss.observation_wide_groups, ss.observation_singleton_skipped,
                  ss.observation_unstable_particles);
            if (mc.forest_root)
              std::printf("foresttime init_us=%lld terminal_us=%lld\n",
                  (long long)ss.forest_init_us, (long long)ss.forest_terminal_us);
          }
        } else if (is_search) {
          std::printf("stats nn_evals=%d nn_us=%lld worlds=%d sims=%d ismcts=1 graph_chance=%d\n",
                      is_search->last_nn_evals(),
                      (long long)is_search->last_nn_us(), mc.worlds, mc.sims,
                      mc.graph_chance ? 1 : 0);
          if (want_stats && mc.graph_chance) {
            const auto& gt = is_search->last_graph_timing();
            const auto& gs = gt.stages;
            std::printf("graphcache leaf_material_hits=%llu leaf_material_misses=%llu history_prefix_bytes=%llu\n",
                (unsigned long long)gt.leaf_material_hits,(unsigned long long)gt.leaf_material_misses,
                (unsigned long long)gt.history_prefix_bytes);
            if (gs.enabled)
              std::printf("graphstages run_us=%lld init_us=%lld batches_us=%lld prepare_us=%lld descent_us=%lld network_us=%lld backup_us=%lld contract_us=%lld results_us=%lld apply_nested_us=%lld key_nested_us=%lld links_nested_us=%lld queue_nested_us=%lld construct_us=%lld destroy_us=%lld\n",
                (long long)(gs.run/1000),(long long)(gs.initialize/1000),
                (long long)(gs.batches/1000),(long long)(gs.prepare/1000),
                (long long)(gs.descent/1000),(long long)(gs.network/1000),
                (long long)(gs.backup/1000),(long long)(gs.contracts/1000),
                (long long)(gs.results/1000),(long long)(gs.apply/1000),
                (long long)(gs.key/1000),(long long)(gs.links/1000),
                (long long)(gs.queue/1000),(long long)(gs.construct/1000),(long long)(gs.destroy/1000));
            std::printf(
                "graphtiming replay_us=%lld legal_us=%lld selection_us=%lld "
                "info_us=%lld key_us=%lld tensor_us=%lld nn_us=%lld "
                "batches=%llu simulations=%llu leaves=%llu terminal_leaves=%llu "
                "check_extension_nodes=%llu "
                "edge_hits=%llu edge_creates=%llu node_hits=%llu "
                "node_creates=%llu outcome_hits=%llu outcome_creates=%llu "
                "transposition_links=%llu "
                "transposition_stops=%llu recursive_q_calls=%llu "
                "recursive_q_nodes=%llu recursive_q_us=%lld "
                "recursive_q_cache_hits=%llu recursive_q_invalidated_nodes=%llu "
                "recursive_q_invalidation_us=%lld legal_cache_hits=%llu "
                "legal_cache_misses=%llu policy_cache_hits=%llu "
                "policy_cache_misses=%llu root_legal_moves=%llu "
                "root_prior_entropy=%.9f root_prior_max=%.9f "
                "information_cache_hits=%llu information_cache_misses=%llu "
                "node_visit_leaves=%llu transposition_reused_leaves=%llu\n",
                (long long)gt.replay_us, (long long)gt.legal_us,
                (long long)gt.selection_us, (long long)gt.info_us,
                (long long)gt.key_us, (long long)gt.tensor_us,
                (long long)gt.nn_us, (unsigned long long)gt.batches,
                (unsigned long long)gt.simulations,
                (unsigned long long)gt.leaves,
                (unsigned long long)gt.terminal_leaves,
                (unsigned long long)gt.check_extension_nodes,
                (unsigned long long)gt.edge_hits,
                (unsigned long long)gt.edge_creates,
                (unsigned long long)gt.node_hits,
                (unsigned long long)gt.node_creates,
                (unsigned long long)gt.outcome_hits,
                (unsigned long long)gt.outcome_creates,
                (unsigned long long)gt.transposition_links,
                (unsigned long long)gt.transposition_stops,
                (unsigned long long)gt.recursive_q_calls,
                (unsigned long long)gt.recursive_q_nodes,
                (long long)gt.recursive_q_us,
                (unsigned long long)gt.recursive_q_cache_hits,
                (unsigned long long)gt.recursive_q_invalidated_nodes,
                (long long)gt.recursive_q_invalidation_us,
                (unsigned long long)gt.legal_cache_hits,
                (unsigned long long)gt.legal_cache_misses,
                (unsigned long long)gt.policy_cache_hits,
                (unsigned long long)gt.policy_cache_misses,
                (unsigned long long)gt.root_legal_moves,
                gt.root_prior_entropy, gt.root_prior_max,
                (unsigned long long)gt.information_cache_hits,
                (unsigned long long)gt.information_cache_misses,
                (unsigned long long)gt.node_visit_leaves,
                (unsigned long long)gt.transposition_reused_leaves);
            std::printf("graphfeedback submissions=%llu early=%llu polls=%llu wait_us=%lld peak_pending=%llu reused_nodes=%llu reused_predictions=%llu discarded_visits=%llu reuse_prepare_us=%lld\n",
                (unsigned long long)gt.feedback_submissions,(unsigned long long)gt.feedback_early,
                (unsigned long long)gt.feedback_polls,(long long)gt.feedback_wait_us,
                (unsigned long long)gt.feedback_peak_pending,(unsigned long long)gt.reused_nodes,
                (unsigned long long)gt.reused_predictions,(unsigned long long)gt.reused_root_visits_discarded,
                (long long)gt.reuse_prepare_us);
            std::printf("nnbatchhist");
            for (size_t batch = 1; batch < gt.nn_batch_calls.size(); ++batch)
              if (gt.nn_batch_calls[batch] != 0)
                std::printf(" %zu:%llu:%lld", batch,
                            (unsigned long long)gt.nn_batch_calls[batch],
                            (long long)gt.nn_batch_us[batch]);
            std::printf("\n");
            std::printf("nnduplicates requested=%llu unique=%llu duplicates=%llu same_node=%llu diagnostic_us=%lld coalesced=%llu immediate=%llu\n",
                        (unsigned long long)gt.nn_requested_rows,
                        (unsigned long long)gt.nn_unique_rows,
                        (unsigned long long)gt.nn_duplicate_rows,
                        (unsigned long long)gt.nn_same_node_duplicates,
                        (long long)gt.nn_diagnostic_us,
                        (unsigned long long)gt.nn_coalesced_rows,
                        (unsigned long long)gt.immediate_backups);
            std::printf("graphmemory policy_live_bytes=%llu policy_peak_bytes=%llu policy_releases=%llu policy_released_bytes=%llu legal_policy_bytes=%llu\n",
                        (unsigned long long)gt.policy_logits_live_bytes,
                        (unsigned long long)gt.policy_logits_peak_bytes,
                        (unsigned long long)gt.policy_logits_releases,
                        (unsigned long long)gt.policy_logits_released_bytes,
                        (unsigned long long)gt.legal_policy_capacity_bytes);
          }
        }
        const auto& cs = ev->cache_stats();
        const auto ps = ev->pipeline_stats();
        std::printf("nnpipeline calls=%llu logical_rows=%llu physical_rows=%llu prepare_us=%lld h2d_us=%lld run_us=%lld d2h_us=%lld publish_us=%lld total_us=%lld gpu_h2d_us=%.3f gpu_compute_us=%.3f gpu_d2h_us=%.3f\n",
            (unsigned long long)(ps.calls-pipeline_before.calls),
            (unsigned long long)(ps.logical_rows-pipeline_before.logical_rows),
            (unsigned long long)(ps.physical_rows-pipeline_before.physical_rows),
            (long long)(ps.prepare_us-pipeline_before.prepare_us),
            (long long)(ps.h2d_us-pipeline_before.h2d_us),
            (long long)(ps.run_us-pipeline_before.run_us),
            (long long)(ps.d2h_us-pipeline_before.d2h_us),
            (long long)(ps.publish_us-pipeline_before.publish_us),
            (long long)(ps.total_us-pipeline_before.total_us),
            ps.gpu_h2d_us-pipeline_before.gpu_h2d_us,
            ps.gpu_compute_us-pipeline_before.gpu_compute_us,
            ps.gpu_d2h_us-pipeline_before.gpu_d2h_us);
        std::printf("valuecache enabled=%d requested=%llu hits=%llu duplicates=%llu unique_inputs=%llu network_rows=%llu calls=%llu entries=%llu evictions=%llu\n",
          int(value_cache),(unsigned long long)(cs.requested-cache_before.requested),
          (unsigned long long)(cs.hits-cache_before.hits),(unsigned long long)(cs.duplicates-cache_before.duplicates),
          (unsigned long long)(cs.unique_inputs-cache_before.unique_inputs),(unsigned long long)(ev->network_rows()-rows_before),
          (unsigned long long)(ev->network_calls()-calls_before),(unsigned long long)ev->cache_entries(),
          (unsigned long long)(cs.evictions-cache_before.evictions));
        std::printf("bestmove %s\n", to_uci(bm).c_str());
      }
    } else if (tok == "stop" || tok == "ponderhit") {
      // 同步搜索，无需中断
    } else if (tok == "quit") {
      break;
    } else if (tok == "d" || tok == "jieqid") {
      if (st) std::printf("Fen: %s\n", public_fen(*st).c_str());
    }
    std::fflush(stdout);
  }
  return 0;
}
