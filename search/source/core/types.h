// SPDX-License-Identifier: MIT
// Jieqi AI v0.1 - core/types.h
// 基础枚举与值类型。任何模块都不得在此保存真实暗子身份的全局缓存。
#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>
#include <iosfwd>

namespace jieqi {

constexpr int ROWS = 10;
constexpr int COLS = 9;
constexpr int N_SQ = ROWS * COLS;  // 90

enum class Player : int8_t { RED = 0, BLACK = 1 };
inline Player other(Player p) { return p == Player::RED ? Player::BLACK : Player::RED; }
inline int idx(Player p) { return static_cast<int>(p); }
const char* to_cstr(Player p);

// R 车 N 马 C 炮 B 相(象) A 士(仕) K 将(帅) P 兵(卒)
enum class PieceType : int8_t {
  R = 0, N = 1, C = 2, B = 3, A = 4, K = 5, P = 6, NONE = -1
};
constexpr int PT_COUNT = 7;  // R N C B A K P
inline int pidx(PieceType t) { return static_cast<int>(t); }
const char* to_cstr(PieceType t);   // "R".."P"
char to_char(PieceType t);
PieceType piece_type_from_char(char c);  // throws std::runtime_error on bad
inline char piece_id(PieceType t) { return to_char(t); }

struct Position {
  int8_t row = -1;
  int8_t col = -1;
  Position() = default;
  Position(int r, int c) : row(static_cast<int8_t>(r)), col(static_cast<int8_t>(c)) {}
  int index() const { return static_cast<int>(row) * COLS + static_cast<int>(col); }
  bool valid() const { return row >= 0 && row < ROWS && col >= 0 && col < COLS; }
  bool operator==(const Position& o) const { return row == o.row && col == o.col; }
  bool operator!=(const Position& o) const { return !(*this == o); }
  bool operator<(const Position& o) const { return index() < o.index(); }
  std::string uci() const;  // e.g. "a6" (col letter + row digit)
};
Position pos_from_index(int i);

struct PieceId {
  Player owner = Player::RED;
  PieceType type = PieceType::NONE;
  int instance = -1;
  bool operator==(const PieceId& o) const {
    return owner == o.owner && type == o.type && instance == o.instance;
  }
};

struct Piece {
  PieceId id;
  Player owner = Player::RED;
  PieceType type = PieceType::NONE;  // 真实身份；暗子时属于受限(Truth)信息
  bool revealed = false;
  Position pos;
  bool present = false;
};

// 着法仅描述 from->to；暗子首步揭示/吃子结果由 TrueState 依据真实身份派生。
struct Move {
  Position from;
  Position to;
  Move() = default;
  Move(Position f, Position t) : from(f), to(t) {}
  bool operator==(const Move& o) const { return from == o.from && to == o.to; }
  std::string uci() const { return from.uci() + to.uci(); }
};

enum class GameResult { ONGOING, RED_WIN, BLACK_WIN, DRAW };
const char* to_cstr(GameResult r);

// 暗子被吃时的身份可见性策略（rulespec: capture_visibility.policy）
enum class CapturePolicy : int8_t {
  CAPTURER_ONLY = 0,  // 默认：吃子方可知，原主/第三方不可知
  HIDDEN_FROM_ALL = 1,
  PUBLIC = 2
};
const char* to_cstr(CapturePolicy p);
CapturePolicy capture_policy_from_str(const std::string& s);

// ---------- 确定性随机（固定 seed 可复现） ----------
uint64_t splitmix64(uint64_t& x);
uint64_t splitmix64_const(uint64_t x);  // 纯函数，便于派生独立流
class Rng {
 public:
  explicit Rng(uint64_t seed) : s_(seed) {}
  uint64_t next() { return splitmix64(s_); }
  uint64_t next64() { return next(); }
  // [0, n)
  size_t below(size_t n) { return n ? static_cast<size_t>(next() % n) : 0; }
  template <class T>
  void shuffle(std::vector<T>& v) {
    for (size_t i = v.size(); i > 1; --i) {
      size_t j = below(i);
      using std::swap;
      swap(v[i - 1], v[j]);
    }
  }
  uint64_t seed() const { return s_; }

 private:
  uint64_t s_;
};

// 简单 64 位组合哈希（确定性，跨平台一致）
uint64_t hash_combine(uint64_t h, uint64_t x);

}  // namespace jieqi
