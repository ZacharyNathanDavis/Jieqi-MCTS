// SPDX-License-Identifier: MIT
// Jieqi AI v0.1 - core/rulespec.h
// RuleSpec 严格加载器：缺字段 / 未知枚举 / 数值越界即抛异常，不提供默认值。
#pragma once

#include <array>
#include <string>
#include <vector>
#include <cstdint>
#include "types.h"

namespace jieqi {

struct LayoutItem {
  Position pos;
  PieceType fake;
};

struct RuleSpec {
  // meta
  std::string game, version, spec_revision, frozen_date, rule_family, game_name_cn;
  bool frozen = false;
  bool is_mistboard() const { return rule_family == "mistboard_jieqi"; }
  // board
  int rows = 0, cols = 0, river_row = 0;
  std::array<std::array<int, 3>, 2> palace_rows{};
  std::array<int, 3> palace_cols{};
  // pieces
  std::vector<PieceType> type_order;
  std::array<double, PT_COUNT> value{};
  std::array<std::string, PT_COUNT> name_cn{};
  std::array<int, PT_COUNT> full_pool{};
  std::array<int, PT_COUNT> dark_pool{};
  // setup
  bool king_revealed_at_start = false;
  int dark_count_per_side = 0;
  std::string identity_assignment, shuffle_algorithm, shuffle_rng, shuffle_seed_source;
  std::array<std::vector<LayoutItem>, 2> layout{};
  // dark rules
  bool dark_can_move = false;
  std::string dark_first_move_uses, reveal_trigger;
  bool in_place_uncover = false, uncover_consumes_turn = false;
  bool dark_gives_check = false, dark_blocks_sliders = false;
  bool dark_screen = false, dark_capturable = false, can_move_opponent_dark = false;
  // revealed advisor/bishop
  bool r_advisor_palace_relaxed = false;
  bool r_bishop_eye = false, r_bishop_half_relaxed = false, r_bishop_cross_river = false;
  bool fake_advisor_palace = false, fake_bishop_half = false;
  // capture visibility
  CapturePolicy policy = CapturePolicy::CAPTURER_ONLY;
  std::vector<std::string> allowed_policy;
  bool revealed_capture_public = false, mover_reveal_public = false;
  // movement
  bool rook_can_jump = false, knight_leg = false, cannon_screen = false;
  bool bishop_eye = false;
  bool pawn_forward_before = false, pawn_sideways_after = false, pawn_never_back = false;
  // check
  bool check_only_revealed = false, dark_cannot_check = false;
  bool must_respond = false, checkmate_ends = false, stalemate_ends = false;
  std::string stalemate_result;
  bool flying_enabled = false, both_kings_revealed = false, flying_dark_blocks = false;
  std::string flying_result;
  // terminal order
  std::vector<std::pair<int, std::string>> terminal_order;
  // repetition
  bool repetition_enabled = false;
  int repetition_threshold = 0;
  std::string repetition_result;
  std::vector<std::string> rep_include, rep_exclude;
  // draws
  bool no_progress_enabled = false;
  int no_progress_plies = 0;
  std::vector<std::string> no_progress_reset_on;
  bool move_limit_enabled = false;
  int move_limit_plies = 0;
  std::string move_limit_result;
  bool move_limit_last_mate_overrides = false;
  // natural limit（天天 120）
  bool natural_enabled = false;
  int natural_plies = 0, natural_check_plies_cap = 0;
  bool natural_answer_counts = false, natural_quiet_counts = false;
  // 无进攻子力
  bool insufficient_material_enabled = false, bare_kings_draw = false;
  // 长将/长捉
  bool perpetual_enabled = false;
  bool perp_check_enabled = false, perp_chase_enabled = false;
  int perp_check_1 = 6, perp_check_2 = 12, perp_check_3 = 18, perp_piece_max = 6;
  int perp_chase_rounds = 0;
  bool perp_chase_target_revealed = false, perp_chase_target_non_king = false;
  std::vector<PieceType> chase_exempt;
  // rng / anti-cheat
  uint64_t default_seed = 0;
  bool require_deterministic_seed = false;
  bool ac_truth_only = false, ac_obs_no_ref = false, ac_belief_no_hidden = false;
  bool ac_sampler_no_truth = false, ac_no_global = false, ac_iface_sep = false;
};

// 从文件加载；任何严格性失败都抛 std::runtime_error。
RuleSpec load_rulespec_file(const std::string& path);
// 从字符串加载（测试用）。
RuleSpec load_rulespec_string(const std::string& text);

}  // namespace jieqi
