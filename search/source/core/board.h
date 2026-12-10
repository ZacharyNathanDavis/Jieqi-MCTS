// SPDX-License-Identifier: MIT
// Jieqi AI v0.1 - core/board.h
// Board 仅是状态容器：不判断“能不能走”，不持有任何规则常量之外的逻辑。
#pragma once

#include "types.h"

namespace jieqi {

class Board {
 public:
  Board() = default;

  const Piece* get(Position p) const {
    return p.valid() && cell_[p.index()].present ? &cell_[p.index()] : nullptr;
  }
  Piece* get(Position p) {
    return p.valid() && cell_[p.index()].present ? &cell_[p.index()] : nullptr;
  }
  bool is_empty(Position p) const { return !p.valid() || !cell_[p.index()].present; }
  bool inside(Position p) const { return p.valid(); }

  void place(const Piece& piece);
  void remove(Position p);
  // 纯移动：把 from 处棋子搬到 to（to 必须为空）；保留 PieceId/身份/revealed。
  void move(Position from, Position to);
  void set_revealed(Position p, bool r);

  // 遍历当前所有在场棋子
  std::vector<const Piece*> pieces() const;
  std::vector<Piece> piece_values() const;
  // 零分配遍历（热路径用：pieces() 每次都会堆分配 vector，
  // 在被调用数万次的启发式先验里是主要开销来源）。
  const std::array<Piece, N_SQ>& cells() const { return cell_; }
  const Piece* king_of(Player p) const;
  int count_present() const;

  void clear();

 private:
  std::array<Piece, N_SQ> cell_{};
};

}  // namespace jieqi
