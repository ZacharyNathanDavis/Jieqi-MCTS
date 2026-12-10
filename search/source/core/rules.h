// SPDX-License-Identifier: MIT
// Jieqi AI v0.1 - core/rules.h
// 走法几何、将军/飞将判定、合法着过滤。Board 仍是纯容器，规则全部在此。
#pragma once

#include "board.h"
#include "rulespec.h"
#include "adjudication.h"

namespace jieqi {

class Rules {
 public:
  explicit Rules(RuleSpec spec,bool native_abj=false);
  bool native_abj()const{return native_abj_;}
  static Rules load(const std::string& yaml_path);

  const RuleSpec& spec() const { return spec_; }

  PieceType fake_type(Player p, Position q) const {
    return fake_[idx(p)][q.index()];
  }
  Position king_start(Player p) const { return king_start_[idx(p)]; }
  const std::vector<LayoutItem>& layout(Player p) const { return spec_.layout[idx(p)]; }
  // Layout order is immutable after rules are loaded. Search-world
  // construction uses this pre-sorted copy instead of sorting every world.
  const std::vector<LayoutItem>& sorted_layout(Player p) const {
    return sorted_layout_[idx(p)];
  }

  bool in_palace(Player p, Position q) const { return palace_[idx(p)][q.index()]; }
  bool on_own_half(Player p, Position q) const {
    return p == Player::BLACK ? q.row <= spec_.river_row
                             : q.row > spec_.river_row;
  }
  bool crossed_river(Player p, Position q) const { return !on_own_half(p, q); }

  // 某棋子在当前棋盘上的伪合法目标格（含吃子，已排除己方格）。
  // 暗子按位置假子型（受地域限制）；明士/明相解除地域限制。
  std::vector<Position> piece_pseudo(const Board& b, Position from) const;

  // target 是否被 by 方的【明子】攻击（暗子不将军）。
  bool attacked_by_revealed(const Board& b, Player by, Position target) const;
  bool flying_general(const Board& b) const;
  bool in_check(const Board& b, Player p) const;

  // ---- 长将/长捉（天天硬性禁着，依赖历史上下文）----
  // after 局面中，side 方正在将军敌将的明子集合。
  std::vector<PieceId> checking_pieces(const Board& after, Player side) const;
  // 以移动子 moved 为追逐方，检测其是否“捉”一枚敌明子（保守定义）。
  bool detect_chase(const Board& after, Player mover, const PieceId& moved,
                    PieceId& chaser, PieceId& target) const;
  // Public squares of all pieces newly chased by this move under Mistboard rules.
  std::vector<Position> mistboard_chase_targets(const Board& before, const Board& after,
                                               const Move& move, Player us) const;
  // 模拟落子到 after 后，该着是否构成被禁的长将/长捉；mutual_* 表示双方循环（判和而非禁着）。
  bool perpetual_forbidden(const Board& after, Player us, const PieceId& moved,
                           const RuleContext& ctx, bool& mutual_check,
                           bool& mutual_chase) const;

  // 在 before 上模拟 m（含暗子首步揭示、吃子移除），判断 us 将是否安全、无飞将、
  // 且不违反长将/长捉禁着（ctx 为空时不做历史裁决）。
  bool legal(const Board& before, const Move& m, Player us,
             const RuleContext* ctx = nullptr) const;

 private:
  RuleSpec spec_;
  bool native_abj_=false;
  std::array<std::vector<LayoutItem>, 2> sorted_layout_{};
  std::array<std::array<PieceType, N_SQ>, 2> fake_{};
  std::array<std::array<bool, N_SQ>, 2> palace_{};
  std::array<Position, 2> king_start_{};

  void add_target(const Board& b, Player owner, Position to,
                  std::vector<Position>& out) const;
  PieceType public_type(const Piece& pc) const;
  bool piece_attacks(const Board& b, const Piece& pc, Position target) const;
  bool can_capture(const Board& b, const Piece& attacker, Position target) const;
  bool counts_as_chase(const Board& b, const Piece& attacker, const Piece& target) const;
};

}  // namespace jieqi
