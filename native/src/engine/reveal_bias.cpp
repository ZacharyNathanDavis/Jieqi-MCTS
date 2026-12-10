// SPDX-License-Identifier: MIT
// 揭棋软性偏置实现（移植自 AB-JChess src/reveal.cpp，GPL-3.0）
// 详见 docs/ABJChess设计剖析.md
//
// 重要原则：所有特征只用【公开信息】（棋盘上的明暗状态 + 初始暗子池 − 已公开的子），
// 绝不使用暗子的真实身份 —— 否则等于给引擎开天眼。
#include "reveal_bias.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <vector>

#include "../core/movegen.h"
#include "../core/rules.h"

namespace jieqi {

namespace {

// 与 AB-JChess 同口径的四舍五入除法
std::int64_t round_div(std::int64_t num, std::int64_t den) {
  if (den <= 0) return 0;
  const std::int64_t q = num / den;
  const std::int64_t r = num % den;
  const std::int64_t m = r < 0 ? -r : r;
  return q + ((m * 2 >= den) ? (num < 0 ? -1 : 1) : 0);
}

constexpr int kRookValue = 900;
constexpr int kPawnValue = 100;

}  // namespace

RevealParams RevealParams::parse(const std::string& spec) {
  RevealParams p;
  std::stringstream ss(spec);
  std::string item;
  while (std::getline(ss, item, ',')) {
    const size_t eq = item.find('=');
    if (eq == std::string::npos) continue;
    std::string k = item.substr(0, eq), v = item.substr(eq + 1);
    while (!k.empty() && (k.back() == ' ' || k.back() == '\t')) k.pop_back();
    while (!v.empty() && (v.back() == ' ' || v.back() == '\t')) v.pop_back();
    const int val = std::atoi(v.c_str());
    if (k == "base") p.bonusBase = val;
    else if (k == "phase") p.bonusPhase = val;
    else if (k == "pool") p.bonusPool = val;
    else if (k == "unknown") p.bonusUnknown = val;
    else if (k == "comeback") p.bonusComeback = val;
    else if (k == "qbase") p.quietBase = val;
    else if (k == "qphase") p.quietPhase = val;
    else if (k == "qsafety") p.quietSafety = val;
    else if (k == "qhigh") p.quietHighValue = val;
    else if (k == "qdiv") p.quietDiversity = val;
    else if (k == "qcomeback") p.quietComeback = val;
  }
  return p;
}

// ---- 局势特征 ----
RevealFeatures make_reveal_features(const TrueState& st, Player us, int raw_eval) {
  const Board& b = st.board();
  int global_dark = 0, own_dark = 0;
  for (const Piece* pc : b.pieces()) {
    if (!pc || pc->type == PieceType::NONE) continue;
    if (!pc->revealed) {
      ++global_dark;
      if (pc->owner == us) ++own_dark;
    }
  }

  // 池子：初始暗子池 减去【已公开】的子（明子棋盘 + 已公开的俘虏）。
  // 未公开的俘虏仍留在池中（公开口径下的保守做法）。
  const auto& pool0 = st.spec().dark_pool;
  std::array<int, PT_COUNT> remain = pool0;
  for (const Piece* pc : b.pieces()) {
    if (!pc || pc->type == PieceType::NONE) continue;
    if (pc->revealed) {
      const int i = static_cast<int>(pc->type);
      if (i >= 0 && i < PT_COUNT && remain[i] > 0) --remain[i];
    }
  }
  const auto& cap = st.captured_revealed();
  for (int c = 0; c < 2; ++c)
    for (int i = 0; i < PT_COUNT; ++i)
      remain[i] = std::max(0, remain[i] - cap[c][i]);

  int pool_total = 0;
  std::int64_t pool_value_above_pawn = 0;
  for (int i = 0; i < PT_COUNT; ++i) {
    pool_total += remain[i];
    if (i != static_cast<int>(PieceType::P))
      pool_value_above_pawn += std::int64_t(remain[i]) * (kRookValue - kPawnValue);
  }

  RevealFeatures f;
  f.phase = int(round_div(std::int64_t(global_dark) * 1024, 30));
  const std::int64_t den = std::int64_t(pool_total) * (kRookValue - kPawnValue);
  f.pool = den > 0 ? int(round_div(pool_value_above_pawn * 1024, den)) : 0;
  // unknown 的正确语义 = "对手无法识别的、我的子数" = 我方棋盘上的暗子数。
  // 原式 pool_total - own_dark 在开局恒为 0（15-15），导致该特征恒为常数、
  // 系数形同虚设（实测加 unknown=100 评分变化恰好为 0.00000）。
  const int unknown_count = std::clamp(own_dark, 0, 15);
  f.unknown = int(round_div(std::int64_t(unknown_count) * 1024, 15));
  const int clamped = std::clamp(raw_eval, -800, 800);
  f.comeback = int(round_div(std::int64_t(-clamped) * 1024, 800));
  return f;
}

bool is_quiet_dark_move(const TrueState& st, const Move& m) {
  const Piece* from = st.board().get(m.from);
  const Piece* to = st.board().get(m.to);
  if (!from || from->type == PieceType::NONE || from->revealed) return false;
  if (to && to->type != PieceType::NONE) return false;  // 吃子
  return true;
}

// ---- 安静着法安全性（只算明子的攻守，与 AB-JChess 同口径）----
QuietSafety reveal_quiet_safety(const TrueState& st, Player us, const Move& m) {
  // 走完这一步后的局面
  TrueState after = st;
  if (!after.apply_lite(m)) return QuietSafety::Contested;

  static thread_local MoveGenerator* gen = nullptr;
  static thread_local const Rules* gen_rules = nullptr;
  if (!gen || gen_rules != &st.rules()) {
    gen = new MoveGenerator(st.rules());
    gen_rules = &st.rules();
  }
  const Player opp = (us == Player::RED) ? Player::BLACK : Player::RED;
  const std::vector<Move> enemy_moves =
      gen->generate_legal(after.board(), opp, nullptr);

  bool enemy = false;
  for (const Move& em : enemy_moves)
    if (em.to == m.to) { enemy = true; break; }
  if (!enemy) return QuietSafety::Safe;

  const std::vector<Move> own_moves =
      gen->generate_legal(after.board(), us, nullptr);
  for (const Move& om : own_moves) {
    if (om.to == m.to && !(om.from == m.to)) return QuietSafety::Contested;
  }
  return QuietSafety::Loose;
}

QuietRevealFeatures make_quiet_reveal_features(const TrueState& st, Player us,
                                               QuietSafety safety, int raw_eval) {
  const Board& b = st.board();
  int global_dark = 0;
  for (const Piece* pc : b.pieces())
    if (pc && pc->type != PieceType::NONE && !pc->revealed) ++global_dark;

  // 池子的按类型计数（公开口径，同 make_reveal_features）
  const auto& pool0 = st.spec().dark_pool;
  std::array<int, PT_COUNT> remain = pool0;
  for (const Piece* pc : b.pieces()) {
    if (!pc || pc->type == PieceType::NONE) continue;
    if (pc->revealed) {
      const int i = static_cast<int>(pc->type);
      if (i >= 0 && i < PT_COUNT && remain[i] > 0) --remain[i];
    }
  }
  const auto& cap = st.captured_revealed();
  for (int c = 0; c < 2; ++c)
    for (int i = 0; i < PT_COUNT; ++i) remain[i] = std::max(0, remain[i] - cap[c][i]);

  // 六类：车 / 士 / 炮 / 兵 / 马 / 象（与 AB-JChess 的 poolCounts 顺序一致）
  const int idx[6] = {static_cast<int>(PieceType::R), static_cast<int>(PieceType::A),
                      static_cast<int>(PieceType::C), static_cast<int>(PieceType::P),
                      static_cast<int>(PieceType::N), static_cast<int>(PieceType::B)};
  std::array<int, 6> counts{};
  int pool_total = 0;
  for (int k = 0; k < 6; ++k) {
    counts[k] = (idx[k] >= 0 && idx[k] < PT_COUNT) ? remain[idx[k]] : 0;
    pool_total += counts[k];
  }

  QuietRevealFeatures f;
  f.phase = int(round_div(std::int64_t(2 * global_dark - 30) * 1024, 30));
  f.safety = safety == QuietSafety::Safe ? 1024
             : safety == QuietSafety::Loose ? -1024 : 0;

  if (pool_total > 0) {
    const std::int64_t high = std::int64_t(counts[0]) + counts[2] + counts[4];
    const std::int64_t centered = 5 * high - 2 * pool_total;
    f.highValue = int(round_div(centered * 1024,
                                (centered >= 0 ? 3 : 2) * std::int64_t(pool_total)));
    std::int64_t sq = 0;
    for (int c : counts) sq += std::int64_t(c) * c;
    f.diversity = std::clamp(int(round_div(
                       (std::int64_t(pool_total) * pool_total - 5 * sq) * 256,
                       std::int64_t(pool_total) * pool_total)), -1024, 1024);
  }

  const int raw = int(round_div(
      std::int64_t(-std::clamp(raw_eval, -800, 800)) * 1024, 800));
  const int gate = safety == QuietSafety::Safe ? 1024
                   : safety == QuietSafety::Contested ? 512 : 0;
  f.comeback = int(round_div(std::int64_t(raw) * gate, 1024));
  return f;
}

int reveal_bonus(const RevealParams& p, const RevealFeatures& f) {
  if (!p.bonus_enabled()) return 0;
  const std::int64_t w = std::int64_t(p.bonusPhase) * f.phase +
                         std::int64_t(p.bonusPool) * f.pool +
                         std::int64_t(p.bonusUnknown) * f.unknown +
                         std::int64_t(p.bonusComeback) * f.comeback;
  const std::int64_t r = std::int64_t(p.bonusBase) + round_div(w, 1024);
  return int(std::clamp<std::int64_t>(r, -512, 512));
}

int reveal_quiet_bonus(const RevealParams& p, const QuietRevealFeatures& f) {
  if (!p.quiet_enabled()) return 0;
  const std::int64_t w = std::int64_t(p.quietPhase) * f.phase +
                         std::int64_t(p.quietSafety) * f.safety +
                         std::int64_t(p.quietHighValue) * f.highValue +
                         std::int64_t(p.quietDiversity) * f.diversity +
                         std::int64_t(p.quietComeback) * f.comeback;
  const std::int64_t r = std::int64_t(p.quietBase) + round_div(w, 1024);
  return int(std::clamp<std::int64_t>(r, -192, 192));
}

}  // namespace jieqi
