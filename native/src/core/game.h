// SPDX-License-Identifier: MIT
// Jieqi AI v0.1 - core/game.h
// TrueState 是【唯一】允许保存完整真实棋盘与暗子真身的生产对象。
#pragma once

#include <array>
#include <unordered_map>
#include <vector>
#include "board.h"
#include "movegen.h"
#include "rules.h"
#include "rulespec.h"
#include "types.h"

namespace jieqi {

struct PublicCapture {
  bool occurred = false;
  bool target_dark = false;        // 被吃的是暗子
  bool dark_type_public = false;  // 仅 policy=public 时为 true
  Position at;
  PieceType revealed_type = PieceType::NONE;  // 吃明子：公开型；吃暗子且公开时同填
};

struct PublicRecord {
  int ply = 0;
  Player side = Player::RED;
  Position from, to;
  bool mover_dark = false;
  PieceType revealed_type = PieceType::NONE;  // 暗子首步公开揭示的真身
  PublicCapture cap;
  std::string uci;
};

struct PrivateCapture {
  int ply = 0;
  Position start_square;  // 被吃暗子的初始格（暗子移动前即其所在格）
  PieceType type = PieceType::NONE;
  Player owner = Player::RED;
};

// 一个“具体世界”：每方 15 个暗子初始格上的真实身份指派（含已离场者）。
struct InitialWorld {
  std::array<std::array<PieceType, N_SQ>, 2> t{};
  uint64_t seed = 0;
  PieceType at(Player p, Position q) const { return t[idx(p)][q.index()]; }
  void set(Player p, Position q, PieceType x) { t[idx(p)][q.index()] = x; }
};
InitialWorld make_empty_world(uint64_t seed = 0);  // 所有格置 NONE

class TrueState {
 public:
  TrueState() = default;
  explicit TrueState(const Rules& rules) : rules_(&rules) {}

  // 用 game_seed 做 Fisher-Yates 初始随机化并落子。
  void init_random(uint64_t game_seed);
  // 用给定“具体世界”落子（不洗牌），用于采样重放。
  void init_from_world(const InitialWorld& world);
  // Search-only: copy a fully replayed public-history snapshot to another
  // sampled world with the same public history, rebinding hidden identities,
  // piece IDs, and private capture inventories.
  void recondition_hidden_world(const InitialWorld& world);

  const Rules& rules() const { return *rules_; }
  const RuleSpec& spec() const { return rules_->spec(); }
  CapturePolicy policy() const { return rules_->spec().policy; }

  // Search-only callers may need to condition a copied concrete state on an
  // explicitly sampled reveal outcome before applying the move. The returned
  // board is still owned by this TrueState; no global truth is exposed.
  Board& mutable_board_for_search() { return board_; }

  // External boundary: full geometry, safety and history validation, no mutation on rejection.
  bool apply_checked(const Move& m);
  // Internal fast path: caller must supply a generated legal move.
  bool apply(const Move& m, bool evaluate_terminal = true);
  // 搜索专用轻量走子：只维护棋盘/暗子翻开/行棋方/ply/“王被吃”终局，
  // 不做长将/长捉/重复局面/自然限招等簿记（实测这些簿记占 apply 的绝大部分耗时，
  // 而在 2~4 层浅搜索里几乎用不到）。仅在 MCTS 内部使用；
  // 真实对局与根节点必须用完整 apply()。
  bool apply_lite(const Move& m);
  // 仅在需要时补做一次终局枚举（轻量重放后调用）。
  void reevaluate_terminal();
  // Complete the same terminal priority as apply(..., true), reusing an
  // already generated legal-move set. Mate/stalemate override a deferred draw.
  void finalize_terminal_from_legal(bool has_legal_moves);

  const Board& board() const { return board_; }
  Player side_to_move() const { return cur_; }
  int ply() const { return ply_; }
  GameResult result() const { return result_; }
  uint64_t game_seed() const { return game_seed_; }
  const InitialWorld& truth() const { return truth_; }
  const std::vector<PublicRecord>& history() const { return history_; }
  const std::vector<PrivateCapture>& private_captures(Player v) const {
    return private_captures_[idx(v)];
  }
  const std::vector<PrivateCapture>& truth_dark_captures() const {
    return truth_dark_captures_;
  }
  const std::array<std::array<int, PT_COUNT>, 2>& captured_revealed() const {
    return captured_revealed_;
  }
  uint64_t public_hash() const { return public_hash_; }
  int repetition_count(uint64_t h) const;
  int no_progress() const { return no_progress_; }  // 自然限招空步计数
  const RuleContext& rule_context() const { return ctx_; }
  int check_plies_counted() const { return check_plies_counted_; }

  // 公开局面哈希：明子(位置+身份)+暗子位置(未知块)+轮到方，绝不含暗子真身。
  uint64_t compute_public_hash() const;

 private:
  bool check_draws();  // 重复/无进展/步数上限；命中则置 DRAW 并返回 true
  const Rules* rules_ = nullptr;
  Board board_;
  Player cur_ = Player::RED;
  int ply_ = 0;
  int no_progress_ = 0;       // 自然限招空步计数（天天 120）
  int check_plies_counted_ = 0;  // 其中计入的将军 plies（上限 40）
  RuleContext ctx_;           // 长将/长捉历史上下文
  GameResult result_ = GameResult::ONGOING;
  uint64_t game_seed_ = 0;
  uint64_t public_hash_ = 0;
  InitialWorld truth_{};
  std::vector<PublicRecord> history_;
  std::array<std::vector<PrivateCapture>, 2> private_captures_{};
  std::vector<PrivateCapture> truth_dark_captures_;
  std::array<std::array<int, PT_COUNT>, 2> captured_revealed_{};
  std::unordered_map<uint64_t, int> rep_count_;
  // Mistboard positions since the last capture or reveal, including the
  // position immediately after that move. Every intervening move is reversible.
  std::vector<uint64_t> reversible_positions_;

  void place_from_world(const InitialWorld& world);
  GameResult mistboard_repetition_result() const;
  void evaluate_terminal(const Move& last, Player mover, bool captured);
};

// 便捷：随机走子到终局（Step3 随机棋局）。rng 外部传入保证可复现。
struct RandomGameConfig {
  uint64_t seed = 0x12345678;
  int max_ply = 600;
};
uint64_t random_play(const Rules& rules, TrueState& s, Rng& rng, int max_ply);

}  // namespace jieqi
