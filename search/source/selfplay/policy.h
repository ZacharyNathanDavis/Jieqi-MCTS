// SPDX-License-Identifier: MIT
// Step 9 数据策略：启发式走子（用于生成“按自身局面判断决策”的策略自弈数据）。
//
// 关键反作弊约束：行棋方【不知道己方未翻暗子的真身】（揭棋暗子对双方均不可见，
// 走第一步按位置假子型、走完才翻开）。因此本策略在评估“翻子/暗子首步”时，
// 一律按暗子期望值与位置假子型打分，【绝不读取暗子真实类型】，否则会人为制造
// 现实中不存在的“翻子位置↔真身”相关，污染 BeliefNet。
#pragma once

#include <algorithm>
#include <cmath>
#include <vector>
#include "../core/game.h"
#include "../core/movegen.h"

namespace jieqi {

struct HeuristicConfig {
  double epsilon = 0.15;    // 以该概率纯随机，保证多样性
  double temperature = 1.0;
  double dark_value = 3.2;  // 暗子期望子力（暗子池均值≈3.2）
};

// 棋子对行棋方的可见价值：明子用真实子力，暗子用期望值（不偷看真身）。
inline double visible_value(const Rules& rules, const Piece& p,
                            double dark_value) {
  if (!p.revealed) return dark_value;
  if (p.type == PieceType::K) return 0.0;  // 将不参与子力合计
  return rules.spec().value[static_cast<int>(p.type)];
}

inline double next_unit(Rng& rng) {
  return (rng.next() >> 11) * (1.0 / (1ULL << 53));  // [0,1)
}

// 仅依据行棋方合法可见信息为一条着法打分（分数越高越优先）。
inline double score_move(const Rules& rules, const TrueState& s, const Move& m,
                         const HeuristicConfig& cfg) {
  Player us = s.side_to_move(), them = other(us);
  const Board& b = s.board();
  const Piece* mover = b.get(m.from);
  bool mover_dark = mover && !mover->revealed;
  double mover_val = mover ? visible_value(rules, *mover, cfg.dark_value) : 0.0;

  const Piece* tgt = b.get(m.to);
  bool cap = (tgt != nullptr);
  double cap_gain = 0.0;
  if (cap) {
    cap_gain = tgt->revealed
                   ? (tgt->type == PieceType::K ? 1000.0
                       : rules.spec().value[static_cast<int>(tgt->type)])
                   : cfg.dark_value;
  }

  // 两个模拟盘：ev 不翻开（用于不偷看真身的子力评估）；real 翻开（用于将军/受击几何）
  Board ev = b, real = b;
  if (cap) { ev.remove(m.to); real.remove(m.to); }
  ev.move(m.from, m.to);
  real.move(m.from, m.to);
  if (mover_dark) real.set_revealed(m.to, true);

  // 子力差（暗子按期望值，故不含真身信息）
  double mat = 0.0;
  for (const Piece* p : ev.pieces()) {
    double v = visible_value(rules, *p, cfg.dark_value);
    mat += (p->owner == us ? v : -v);
  }

  double score = 0.0;
  score += cap_gain * 1.0;
  score += 0.05 * mat;
  if (rules.in_check(real, them)) score += 4.0;          // 将军
  if (rules.attacked_by_revealed(real, them, m.to))     // 移动子落点受击（风险）
    score -= 0.6 * mover_val;

  // 暗子首步（翻子）：只按“位置假子型潜力”鼓励开发，绝不用真身
  if (mover_dark) {
    PieceType fake = rules.fake_type(us, m.from);
    double fv = rules.spec().value[static_cast<int>(fake)];
    score += 0.25 * fv;
  } else if (mover->type == PieceType::P) {
    // 明兵过河意愿：朝敌方推进
    int fwd = us == Player::BLACK ? 1 : -1;
    if (m.to.row - m.from.row == fwd) score += 0.15;
  } else {
    // 明子活跃度：鼓励展开到目标更多的位置
    auto tg = rules.piece_pseudo(real, m.to);
    score += 0.03 * static_cast<double>(tg.size());
  }
  return score;
}

inline Move choose_heuristic(const Rules& rules, TrueState& s, Rng& rng,
                             const HeuristicConfig& cfg) {
  MoveGenerator gen(rules);
  std::vector<Move> legal =
      gen.generate_legal(s.board(), s.side_to_move(), &s.rule_context());
  if (legal.empty()) return Move{};
  if (next_unit(rng) < cfg.epsilon) return legal[rng.below(legal.size())];
  std::vector<double> sc(legal.size());
  double mx = -1e30;
  for (size_t i = 0; i < legal.size(); ++i) {
    sc[i] = score_move(rules, s, legal[i], cfg);
    mx = std::max(mx, sc[i]);
  }
  std::vector<double> w(legal.size());
  double sum = 0.0;
  for (size_t i = 0; i < legal.size(); ++i) {
    w[i] = std::exp((sc[i] - mx) / std::max(cfg.temperature, 1e-6));
    sum += w[i];
  }
  double r = next_unit(rng) * sum, acc = 0.0;
  for (size_t i = 0; i < legal.size(); ++i) {
    acc += w[i];
    if (r <= acc) return legal[i];
  }
  return legal.back();
}

}  // namespace jieqi
