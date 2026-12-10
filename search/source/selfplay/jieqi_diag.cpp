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
#include <cmath>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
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

int main(int argc, char** argv) {
  std::string model = "build/value_net.onnx", spec = "rulespec.yaml";
  MCTSConfig mc;
  bool gpu = true, truth_only = false, use_ismcts = false, bench_internals = false;
  uint64_t seed = 0x12345678;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto nx = [&](const char* d) { return i + 1 < argc ? argv[++i] : d; };
    if (a == "--model") model = nx(model.c_str());
    else if (a == "--rulespec") spec = nx(spec.c_str());
    else if (a == "--worlds") mc.worlds = std::atoi(nx("6"));
    else if (a == "--sims") mc.sims = std::atoi(nx("96"));  // 实测 4× 搜索 = +76 Elo；默认给 96
    else if (a == "--lambda") mc.lambda = std::atof(nx("0.5"));
    // AB-JChess V11 式 tanh 质量聚合（在胜率空间取平均，把极端世界压向和棋）。
    // 作者部署 τ=5000/9 ⇒ 我们刻度上的 2τ/2000 = 0.5555556。0（默认）= 关闭。
    else if (a == "--agg-tau") mc.agg_tau = std::atof(nx("0"));
    else if (a == "--temp") mc.temperature = std::atof(nx("0"));
    else if (a == "--seed") seed = std::strtoull(nx("0"), nullptr, 0);
    else if (a == "--cpu") gpu = false;
    else if (a == "--ismcts") use_ismcts = true;
    else if (a == "--truth-only") truth_only = true;
    else if (a == "--truth-mode") mc.truth_mode = true;
    else if (a == "--order") mc.order_untried = true;
    else if (a == "--no-order") mc.order_untried = false;
    else if (a == "--order-net") mc.order_net_top = std::atoi(nx("8"));
    else if (a == "--minimax") mc.minimax_backup = true;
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
    // 【关键】prior_beta 是 PUCT 里先验的 softmax 系数；
    // 默认 0.0 会让 prior = softmax(0*hp) = 均匀，等于【先验完全失效】。
    // 之前没有这个开关，导致"策略先验"实验实际上是空操作。
    else if (a == "--prior-beta") mc.prior_beta = std::atof(nx("0.3"));
    else if (a == "--policy-model") mc.policy_model_path = nx("");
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
    else if (a == "--balanced-worlds") mc.balanced_worlds = true;

    else if (a == "--dump-leaves") mc.dump_leaves_prefix = nx("");
    else if (a == "--dump-leaves-cap") mc.dump_leaves_cap = std::atoi(nx("2000"));
  }

  Rules rules(load_rulespec_file(spec));
  std::unique_ptr<OnnxEvaluator> ev;
  // ---- 内置微基准（--bench-internals）----
  // 目的：把"每节点约 0.35ms"的真实构成拆开，避免继续靠猜做性能优化。
  if (bench_internals) {
    Rules rules(load_rulespec_file(spec));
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

  std::unique_ptr<BeliefSearch> search;
  std::unique_ptr<IsMctsSearch> is_search;
  if (!truth_only) {
    ev = std::make_unique<OnnxEvaluator>(model, 1, gpu);
    if (use_ismcts) {
      is_search = std::make_unique<IsMctsSearch>(rules, *ev, mc);
    } else {
      search = std::make_unique<BeliefSearch>(rules, *ev, mc);
    }
    std::fprintf(stderr, "[jieqi_uci] cuda_ep=%d worlds=%d sims=%d ismcts=%d\n",
                 ev->cuda_active() ? 1 : 0, mc.worlds, mc.sims,
                 use_ismcts ? 1 : 0);
  } else {
    std::fprintf(stderr, "[jieqi_uci] truth-only mode (no model loaded)\n");
  }
  std::unique_ptr<TrueState> st;
  uint64_t game_seed = seed;
  int game_counter = 0;

  std::printf("id name Jieqi Belief-MCTS v0.1\n");
  std::printf("id author jieqi-ai\n");
  std::printf("option name ModelFile type string default %s\n", model.c_str());
  std::printf("option name Worlds type spin default %d min 1 max 32\n",
              mc.worlds);
  std::printf("option name Sims type spin default %d min 0 max 2000\n",
              mc.sims);
  std::printf("option name Lambda type string default 0.5\n");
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
      ++game_counter;  // 确定性派生当局真相种子，可复现
      game_seed = splitmix64_const(seed ^ (uint64_t)game_counter *
                                               0x9E3779B97F4A7C15ULL);
      st.reset();
    } else if (tok == "setoption") {
      // 本外壳通过命令行参数配置；setoption 仅吞掉不报错。
    } else if (tok == "position") {
      std::string kind;
      iss >> kind;
      // startpos 与初始 fen 都从标准暗子布局随机实例化（中盘 fen 暂不支持）；
      // 真相身份由本引擎持有，随后按 moves 重放。
      st = std::make_unique<TrueState>(rules);
      st->init_random(game_seed);
      std::string m;
      bool after_moves = false;
      while (iss >> m) {
        if (m == "moves") { after_moves = true; continue; }
        if (after_moves && m.size() >= 4) {
          Move mv = parse_uci(m);
          if (!st->apply(mv))
            std::fprintf(stderr, "[jieqi_uci] illegal move in history: %s\n",
                         m.c_str());
        }
      }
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
      st = std::make_unique<TrueState>(rules);
      st->init_random(game_seed);
      std::printf("ok seed %llu\n", (unsigned long long)game_seed);
    } else if (tok == "jqapply") {
      // 数据生产：在当前真相局面上应用一步 UCI 着法。
      std::string ms;
      iss >> ms;
      if (!st) {
        st = std::make_unique<TrueState>(rules);
        st->init_random(game_seed);
      }
      bool ok = false;
      if (ms.size() >= 4) ok = st->apply(parse_uci(ms));
      std::printf("apply %s res=%d ply=%d\n", ok ? "ok" : "illegal",
                  st ? (int)st->result() : 0, st ? st->ply() : 0);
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
            splitmix64_const(game_seed ^
                             (uint64_t)st->ply() * 0x9E3779B97F4A7C15ULL);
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
        }
        // 等算力实验的前提：报告本步的【实际网络评估次数】与根着法数。
        // 口径：总量 ≈ K × (根着法数 + sims)，所以固定 K×sims 并不等于固定算力 ✗。
        // 注意：IS-MCTS 路径下 search 为空 ✗（只有 is_search）→ 必须分支 ✓
        if (search) {
          std::printf("stats nn_evals=%d nn_us=%lld worlds=%d sims=%d\n",
                      search->last_nn_evals(),
                      (long long)search->last_nn_us(), mc.worlds, mc.sims);
        } else if (is_search) {
          std::printf("stats nn_evals=%d nn_us=%lld worlds=%d sims=%d ismcts=1\n",
                      is_search->last_nn_evals(),
                      (long long)is_search->last_nn_us(), mc.worlds, mc.sims);
        }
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
