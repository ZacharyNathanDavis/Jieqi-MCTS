// SPDX-License-Identifier: MIT
#include "types.h"
#include <stdexcept>

namespace jieqi {

const char* to_cstr(Player p) { return p == Player::RED ? "RED" : "BLACK"; }

const char* to_cstr(PieceType t) {
  switch (t) {
    case PieceType::R: return "R";
    case PieceType::N: return "N";
    case PieceType::C: return "C";
    case PieceType::B: return "B";
    case PieceType::A: return "A";
    case PieceType::K: return "K";
    case PieceType::P: return "P";
    default: return "?";
  }
}
char to_char(PieceType t) {
  if (t == PieceType::NONE) return '.';
  return to_cstr(t)[0];
}
PieceType piece_type_from_char(char c) {
  switch (c) {
    case 'R': case 'r': return PieceType::R;
    case 'N': case 'n': return PieceType::N;
    case 'C': case 'c': return PieceType::C;
    case 'B': case 'b': return PieceType::B;
    case 'A': case 'a': return PieceType::A;
    case 'K': case 'k': return PieceType::K;
    case 'P': case 'p': return PieceType::P;
    default: throw std::runtime_error(std::string("bad piece type char: ") + c);
  }
}

std::string Position::uci() const {
  std::string s;
  s.push_back(static_cast<char>('a' + col));
  s.push_back(static_cast<char>('0' + row));
  return s;
}
Position pos_from_index(int i) { return Position(i / COLS, i % COLS); }

const char* to_cstr(GameResult r) {
  switch (r) {
    case GameResult::RED_WIN: return "RED_WIN";
    case GameResult::BLACK_WIN: return "BLACK_WIN";
    case GameResult::DRAW: return "DRAW";
    default: return "ONGOING";
  }
}

const char* to_cstr(CapturePolicy p) {
  switch (p) {
    case CapturePolicy::CAPTURER_ONLY: return "capturer_only";
    case CapturePolicy::HIDDEN_FROM_ALL: return "hidden_from_all";
    case CapturePolicy::PUBLIC: return "public";
  }
  return "?";
}
CapturePolicy capture_policy_from_str(const std::string& s) {
  if (s == "capturer_only") return CapturePolicy::CAPTURER_ONLY;
  if (s == "hidden_from_all") return CapturePolicy::HIDDEN_FROM_ALL;
  if (s == "public") return CapturePolicy::PUBLIC;
  throw std::runtime_error("unknown capture_visibility.policy: " + s);
}

uint64_t splitmix64(uint64_t& x) {
  uint64_t z = (x += 0x9E3779B97F4A7C15ULL);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}
uint64_t splitmix64_const(uint64_t x) {
  uint64_t z = (x + 0x9E3779B97F4A7C15ULL);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}
uint64_t hash_combine(uint64_t h, uint64_t x) {
  return h ^ (x + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2));
}

}  // namespace jieqi
