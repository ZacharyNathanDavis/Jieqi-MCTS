// SPDX-License-Identifier: MIT
// Jieqi AI v0.1 - core/movegen.h
#pragma once

#include "rules.h"
#include "types.h"
#include <vector>

namespace jieqi {

class MoveGenerator {
 public:
  explicit MoveGenerator(const Rules& rules) : rules_(rules) {}
  // 伪合法着（满足走子几何，不检验走完后己方将是否安全）。
  std::vector<Move> generate_pseudo(const Board& b, Player side) const;
  // 严格合法着（伪合法 ∧ 走完后己方将安全、无飞将、不违反长将/长捉禁着）。
  // ctx 为空时不做历史裁决（独立棋盘/重放超集，不会误拒任何被记录着法）。
  std::vector<Move> generate_legal(const Board& b, Player side,
                                   const RuleContext* ctx = nullptr) const;
  const Rules& rules() const { return rules_; }

 private:
  const Rules& rules_;
};

}  // namespace jieqi
