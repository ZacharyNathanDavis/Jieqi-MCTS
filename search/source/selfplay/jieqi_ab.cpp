// SPDX-License-Identifier: MIT
// ============================================================
//  R1：最小 alpha-beta 搜索（换路线方案的第一步）
//
//  目的：验证「alpha-beta + 局部 chance node」这条路能否"越深越强"。
//  依据：docs/换路线_ABJ式搜索方案.md（直接读 AB-JChess 源码得出）
//
//  用法：
//    jieqi_ab --model build/value_net.onnx --seed 960000 --nmoves 6 --depth 4
//    jieqi_ab --model ... --sweep 100 --depths 2,4,6     深度扫描（输出差距）
//
//  ★ R1 的设计取舍（诚实记录）：
//    · R1 用【真实状态】搜索（不做世界采样）—— 目的只是把 alpha-beta 框架跑通
//      并确认「评估/走法生成/终局」三件接口都对。**R1 单独测不出"越深越强"**
//      （真实状态下深度当然有益，那是完全信息搜索）。
//    · R2 才加 chance node（对方刚吃暗子 → 枚举池子 → 加权），R3 才是决定性判据。
//
//  ★ 与现有代码一致的两点：
//    · 每层【拷贝 TrueState】而不是 undo（core/game.h 没有 undo；
//      belief_mcts/is_mcts 都是拷贝 + apply_lite；拷贝成本已实测）
//    · 叶子评估用 build_value_input(st, st.side_to_move()) → 行棋方视角
//      → negamax 直接取负，与价值网的 [-1,1] 约定一致
// ============================================================
#include "../core/game.h"
#include "../core/movegen.h"
#include "../core/rulespec.h"
#include "../engine/onnx_evaluator.h"
#include "../engine/tensor_builder.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

using namespace jieqi;

namespace {

struct AbStats {
  long long nodes = 0;
  long long leaves = 0;
  long long cutoffs = 0;
};

class AlphaBeta {
 public:
  AlphaBeta(const Rules& rules, OnnxEvaluator* ev, int depth)
      : rules_(rules), ev_(ev), depth_(depth) {}

  // negamax，返回【当前行棋方视角】的价值 ∈ [-1,1]
  //
  // ★★ 热路径必须与正式搜索（belief_mcts）一致 ✗✓ —— 已实测（jieqi_diag --bench-internals）：
  //     apply(一步, 终局评估)   119.26 µs  ✗✗  ← 做长将/长捉判定，极贵
  //     apply_lite(搜索用)        0.58 µs  ✓✓  ← 【快 200 倍】
  //     generate_legal(ctx)     139.50 µs  ✗✗  ← ctx 版做历史裁决
  //     generate_legal(nullptr)  54.49 µs  ✓
  //     TrueState 拷贝           0.65 µs  ✓   build_value_input 0.77 µs ✓
  //   is_mcts.cpp L102 的注释写明："belief_mcts 用 lite_rules（nullptr + apply_lite）"✓
  //   → 我第一版用了全量 API ✗ → 每节点约 260 µs ✗ → depth4 要 17 秒 ✗✗
  float search(const TrueState& st, int depth, float alpha, float beta) {
    ++stats_.nodes;
    if (depth <= 0) return eval(st);
    if (st.result() != GameResult::ONGOING) return terminal_value(st);

    std::vector<Move> moves =
        gen_.generate_legal(st.board(), st.side_to_move(), nullptr);   // ★ nullptr ✓
    if (moves.empty()) return -1.0f;   // 无着可走 = 被将死/困毙 = 输 ✓

    order(st, moves);                  // ★ 走法排序（吃子优先）—— 决定剪枝效率

    float best = -2.0f;
    for (const Move& m : moves) {
      TrueState c = st;                                   // 拷贝 0.65 µs ✓
      if (!c.apply_lite(m)) continue;                     // ★ lite ✓ 0.58 µs
      float v = -search(c, depth - 1, -beta, -alpha);     // negamax ✓
      if (v > best) best = v;
      if (best > alpha) alpha = best;
      if (alpha >= beta) { ++stats_.cutoffs; break; }     // 剪枝 ✓
    }
    return best;
  }

  // 根节点：返回每个着法的价值（用于看"深度改变了什么"）
  std::vector<std::pair<Move, float>> root(const TrueState& st, int depth) {
    std::vector<std::pair<Move, float>> out;
    std::vector<Move> moves =
        gen_.generate_legal(st.board(), st.side_to_move(), nullptr);   // ★ nullptr ✓
    order(st, moves);
    float alpha = -2.0f;
    for (const Move& m : moves) {
      TrueState c = st;
      if (!c.apply_lite(m)) continue;
      float v = -search(c, depth - 1, -2.0f, -alpha);
      out.emplace_back(m, v);
      if (v > alpha) alpha = v;
    }
    std::sort(out.begin(), out.end(),
              [](const auto& a, const auto& b) { return a.second > b.second; });
    return out;
  }

  AbStats& stats() { return stats_; }
  const std::vector<Move>& last_moves() const { return last_moves_; }

 private:
  float eval(const TrueState& st) {
    ++stats_.leaves;
    ValueInput vi = build_value_input(st, st.side_to_move());
    return ev_->PredictBatch({vi})[0];
  }

  float terminal_value(const TrueState& st) {
    GameResult r = st.result();
    if (r == GameResult::DRAW) return 0.0f;
    Player winner = (r == GameResult::RED_WIN) ? Player::RED : Player::BLACK;
    return (winner == st.side_to_move()) ? 1.0f : -1.0f;
  }

  // ★ 走法排序：吃子优先（MVV-ish 的简化版）。
  //   alpha-beta 的效率几乎全在这里；R1 先做最简版，够用即可。
  //   注意：Move 只有 from/to（core/types.h），【翻子 = from == to】（位置不变）。
  void order(const TrueState& st, std::vector<Move>& moves) {
    const Board& b = st.board();
    std::stable_sort(moves.begin(), moves.end(), [&](const Move& a, const Move& c) {
      auto score = [&](const Move& m) {
        int s = 0;
        if (m.from == m.to) s += 5;              // 翻子（信息动作）✓
        else if (!b.is_empty(m.to)) s += 10;     // 吃子 ✓
        return s;
      };
      return score(a) > score(c);
    });
  }

  const Rules& rules_;
  OnnxEvaluator* ev_;
  int depth_;
  MoveGenerator gen_{rules_};
  AbStats stats_;
  std::vector<Move> last_moves_;
};

std::string move_str(const Move& m) {
  // Move 只有 from/to，两者都有 uci()（core/types.h）✓
  // 翻子（from == to）显式标出来，便于看搜索是否倾向于"揭子"
  if (m.from == m.to) return m.from.uci() + "=reveal";
  return m.from.uci() + m.to.uci();
}

}  // namespace

int main(int argc, char** argv) {
  std::string spec = "rulespec.yaml";
  std::string model = "build/value_net.onnx";
  uint64_t seed = 960000;
  int nmoves = 6;
  int depth = 4;
  int sweep = 0;
  std::string depths = "2,4,6";

  // ★ 参数取值必须用【独立下标】✗✓ ——
  //   不能写 `(++argv)[0]`：那会把 argv 指针整体移位 ✗，
  //   而循环体里仍按 argv[i] 读 → 越界 → 0xC0000005 段错误（已踩 ✓）。
  int i = 1;
  auto nx = [&](const char* d) {
    if (i + 1 < argc) return std::string(argv[++i]);
    return std::string(d);
  };
  for (; i < argc; ++i) {
    const char* a = argv[i];
    if (!std::strcmp(a, "--model")) model = nx("build/value_net.onnx");
    else if (!std::strcmp(a, "--rulespec")) spec = nx("rulespec.yaml");
    else if (!std::strcmp(a, "--seed")) seed = std::strtoull(nx("960000").c_str(), nullptr, 10);
    else if (!std::strcmp(a, "--nmoves")) nmoves = std::atoi(nx("6").c_str());
    else if (!std::strcmp(a, "--depth")) depth = std::atoi(nx("4").c_str());
    else if (!std::strcmp(a, "--sweep")) sweep = std::atoi(nx("0").c_str());
    else if (!std::strcmp(a, "--depths")) depths = nx("2,4,6");
  }

  Rules rules(load_rulespec_file(spec));
  auto ev = std::make_unique<OnnxEvaluator>(model, 8, false);
  std::printf("model=%s  seed=%llu  nmoves=%d\n", model.c_str(),
              (unsigned long long)seed, nmoves);
  std::fflush(stdout);

  if (sweep > 0) {
    // ★ 深度扫描：在 sweep 个随机局面（同一 seed 序列 ✓ 可复现 ✓）上，
    //   对每个深度求根节点最佳着法与其价值，并统计"深度间选着是否一致"。
    std::vector<int> ds;
    for (size_t p = 0, q = depths.find(',');; p = q + 1, q = depths.find(',', p)) {
      ds.push_back(std::atoi(depths.substr(p, q - p).c_str()));
      if (q == std::string::npos) break;
    }
    std::vector<long long> agree(ds.size(), 0), tot(ds.size(), 0);
    for (int g = 0; g < sweep; ++g) {
      TrueState s(rules);
      s.init_random(seed + g * 7919);
      MoveGenerator gen(rules);
      for (int k = 0; k < nmoves; ++k) {
        auto ms = gen.generate_legal(s.board(), s.side_to_move(), &s.rule_context());
        if (ms.empty()) break;
        s.apply(ms[(g * 31 + k * 17) % ms.size()]);
      }
      if (s.result() != GameResult::ONGOING) continue;
      std::vector<std::string> best(ds.size());
      std::vector<float> val(ds.size());
      for (size_t i = 0; i < ds.size(); ++i) {
        AlphaBeta ab(rules, ev.get(), ds[i]);
        auto r = ab.root(s, ds[i]);
        if (r.empty()) { best[i] = "(none)"; val[i] = 0; continue; }
        best[i] = move_str(r[0].first);
        val[i] = r[0].second;
        if (i > 0) { ++tot[i]; if (best[i] == best[i - 1]) ++agree[i]; }
      }
      if (g % 10 == 0)
        std::printf("  [%3d/%d] ply=%d  " , g, sweep, s.ply()), 
        std::fflush(stdout),
        std::printf("%s\n", [&]{ std::string t; for (size_t i=0;i<ds.size();++i) t += "d" + std::to_string(ds[i]) + "=" + best[i] + "(" + std::to_string(val[i]).substr(0,5) + ") "; return t; }().c_str()),
        std::fflush(stdout);
    }
    std::printf("\n★ 相邻深度选着一致率（越低 = 深度改变判断越多）:\n");
    for (size_t i = 1; i < ds.size(); ++i)
      std::printf("  depth %d → %d : %lld / %lld = %.1f%%\n", ds[i - 1], ds[i],
                  agree[i], tot[i], tot[i] ? 100.0 * agree[i] / tot[i] : 0.0);
    return 0;
  }

  // 单局面模式
  TrueState s(rules);
  s.init_random(seed);
  MoveGenerator gen(rules);
  for (int k = 0; k < nmoves; ++k) {
    auto ms = gen.generate_legal(s.board(), s.side_to_move(), &s.rule_context());
    if (ms.empty()) break;
    s.apply(ms[(seed + k * 17) % ms.size()]);
  }
  std::printf("局面: ply=%d 行棋方=%s 合法着=%d\n", s.ply(),
              s.side_to_move() == Player::RED ? "红" : "黑",
              (int)gen.generate_legal(s.board(), s.side_to_move(), &s.rule_context()).size());

  AlphaBeta ab(rules, ev.get(), depth);
  auto t0 = std::chrono::steady_clock::now();
  auto r = ab.root(s, depth);
  auto t1 = std::chrono::steady_clock::now();
  double ms = std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count() / 1000.0;
  std::printf("深度 %d: 节点 %lld 叶子 %lld 剪枝 %lld  用时 %.1f ms\n", depth,
              ab.stats().nodes, ab.stats().leaves, ab.stats().cutoffs, ms);
  for (size_t i = 0; i < r.size() && i < 8; ++i)
    std::printf("  %-6s %+.4f\n", move_str(r[i].first).c_str(), r[i].second);
  return 0;
}
