// SPDX-License-Identifier: MIT
// Step 11.3：PUCT 启发式先验（仅用公开/期望信息）。
//
// 作用：为 Move 打一个“子力/将军/受击/开发”先验分，作为 PUCT 的策略先验，
// 缓解 ValueNet 1-ply 子力不敏感、搜索过浅时的被动漏着。
//
// 信息合规：
//   - 该函数在【单个采样具体世界】内被调用（determinized PIMC），本世界内
//     使用该世界的具体身份是合法的；跨 K 个世界聚合后真身被积分掉。
//   - 对未翻暗子一律按期望值 dark_value 计，不读真身，因此即使直接用于
//     真实公开局面也不构成信息泄露。
#pragma once

#include <cmath>
#include <vector>

#include "../core/game.h"
#include "../core/rules.h"
#include "../core/types.h"

namespace jieqi {

inline double visible_prior_value(const Rules& rules, const Piece& p,
                                  double dark_value) {
  if (!p.revealed) return dark_value;
  return rules.spec().value[static_cast<int>(p.type)];
}

// 本节点“我方视角”的可见物质和（暗子按 dark_value 计）。
// 供 heuristic_prior 每节点只算一次：走子后的子力和 = 本值 − 被吃子价值，
// 与原实现（复制棋盘后全盘扫描）完全等价，但省掉一次棋盘复制 + 一次 90 格扫描。
inline double visible_material_sum(const Rules& rules, const Board& b, Player us,
                                   double dark_value) {
  double mat = 0.0;
  for (const Piece& p : b.cells()) {
    if (!p.present) continue;
    double v = visible_prior_value(rules, p, dark_value);
    mat += (p.owner == us ? v : -v);
  }
  return mat;
}

// 与 selfplay/policy.h 的 score_move 同口径（默认暗子期望 3.2）。
// mat_before < 0 时退回旧路径（自行扫描棋盘）。
inline double heuristic_prior(const Rules& rules, const TrueState& s,
                              const Move& m, double dark_value = 3.2,
                              double mat_before = -1.0) {
  Player us = s.side_to_move(), them = other(us);
  const Board& b = s.board();
  const Piece* mover = b.get(m.from);
  bool mover_dark = mover && !mover->revealed;
  double mover_val =
      mover ? visible_prior_value(rules, *mover, dark_value) : 0.0;

  const Piece* tgt = b.get(m.to);
  bool cap = (tgt != nullptr);
  double cap_gain = 0.0;
  // 注意：cap_gain 用于“吃子收益”项（吃将记 1000 以压倒一切），
  // 而子力和的扣减必须用该子按 visible_prior_value 的真实可见价值（cap_mat），
  // 两者口径不同，不能合并。
  double cap_mat = 0.0;
  if (cap) {
    cap_mat = visible_prior_value(rules, *tgt, dark_value);
    cap_gain = tgt->revealed
                   ? (tgt->type == PieceType::K
                          ? 1000.0
                          : rules.spec().value[static_cast<int>(tgt->type)])
                   : dark_value;
  }

  // real 仍需一份“走子后”的棋盘（翻子/将军/受击判定要用）；
  // ev 已取消：其唯一用途是算子力和，而 ev 与 b 的差别只有“被吃的那个子”，
  // 且暗子走子方在 ev 中不翻面，故 mat = mat_before − cap_gain 严格等价。
  Board real = b;
  if (cap) real.remove(m.to);
  real.move(m.from, m.to);
  if (mover_dark) real.set_revealed(m.to, true);

  const double mat = (mat_before >= 0.0)
                         ? (mat_before - cap_mat)
                         : visible_material_sum(rules, b, us, dark_value) -
                               cap_mat;

  double score = 0.0;
  score += cap_gain;
  score += 0.05 * mat;
  if (rules.in_check(real, them)) score += 4.0;
  if (rules.attacked_by_revealed(real, them, m.to))
    score -= 0.6 * mover_val;

  if (mover_dark) {
    PieceType fake = rules.fake_type(us, m.from);
    score += 0.25 * rules.spec().value[static_cast<int>(fake)];
  } else if (mover->type == PieceType::P) {
    int fwd = us == Player::BLACK ? 1 : -1;
    if (m.to.row - m.from.row == fwd) score += 0.15;
  } else {
    auto tg = rules.piece_pseudo(real, m.to);
    score += 0.03 * static_cast<double>(tg.size());
  }
  return score;
}

}  // namespace jieqi
