// SPDX-License-Identifier: MIT
#include "movegen.h"

namespace jieqi {

std::vector<Move> MoveGenerator::generate_pseudo(const Board& b, Player side) const {
  std::vector<Move> out;
  for (int r = 0; r < ROWS; ++r) {
    for (int c = 0; c < COLS; ++c) {
      Position from(r, c);
      const Piece* pc = b.get(from);
      if (!pc || pc->owner != side) continue;  // 只能动己方子（暗子也属本方）
      for (Position to : rules_.piece_pseudo(b, from))
        out.emplace_back(from, to);
    }
  }
  return out;
}

std::vector<Move> MoveGenerator::generate_legal(const Board& b, Player side,
                                                const RuleContext* ctx) const {
  std::vector<Move> out;
  for (const Move& m : generate_pseudo(b, side))
    if (rules_.legal(b, m, side, ctx)) out.push_back(m);
  return out;
}

}  // namespace jieqi
