// SPDX-License-Identifier: MIT
#include "board.h"
#include <stdexcept>

namespace jieqi {

void Board::place(const Piece& piece) {
  if (!piece.pos.valid()) throw std::runtime_error("Board::place invalid pos");
  if (cell_[piece.pos.index()].present)
    throw std::runtime_error("Board::place occupied at " + piece.pos.uci());
  Piece q = piece;
  q.present = true;
  cell_[q.pos.index()] = q;
}

void Board::remove(Position p) {
  if (!p.valid() || !cell_[p.index()].present)
    throw std::runtime_error("Board::remove empty at " + p.uci());
  Piece q;
  q.present = false;
  cell_[p.index()] = q;
}

void Board::move(Position from, Position to) {
  if (!cell_[from.index()].present)
    throw std::runtime_error("Board::move empty from " + from.uci());
  if (cell_[to.index()].present)
    throw std::runtime_error("Board::move target occupied " + to.uci());
  Piece q = cell_[from.index()];
  Piece empty;
  empty.present = false;
  cell_[from.index()] = empty;
  q.pos = to;
  q.present = true;
  cell_[to.index()] = q;
}

void Board::set_revealed(Position p, bool r) {
  Piece* q = get(p);
  if (!q) throw std::runtime_error("Board::set_revealed empty at " + p.uci());
  q->revealed = r;
}

std::vector<const Piece*> Board::pieces() const {
  std::vector<const Piece*> out;
  for (const Piece& q : cell_)
    if (q.present) out.push_back(&q);
  return out;
}

std::vector<Piece> Board::piece_values() const {
  std::vector<Piece> out;
  for (const Piece& q : cell_)
    if (q.present) out.push_back(q);
  return out;
}

const Piece* Board::king_of(Player p) const {
  for (const Piece& q : cell_)
    if (q.present && q.owner == p && q.type == PieceType::K && q.revealed)
      return &q;
  return nullptr;
}

int Board::count_present() const {
  int n = 0;
  for (const Piece& q : cell_)
    if (q.present) ++n;
  return n;
}

void Board::clear() {
  for (Piece& q : cell_) {
    q = Piece();
    q.present = false;
  }
}

}  // namespace jieqi
