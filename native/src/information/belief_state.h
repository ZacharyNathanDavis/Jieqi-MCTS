// SPDX-License-Identifier: MIT
// Jieqi AI v0.1 - information/belief_state.h
// BeliefState 只保存 viewer 视角的【约束/钉型】，绝不保存暗子真身全集。
#pragma once

#include <array>
#include <map>
#include <string>
#include <vector>
#include "../core/rules.h"
#include "../core/types.h"
#include "observation.h"

namespace jieqi {

enum class PinSource {
  MOVER_REVEAL_PUBLIC,    // 暗子首步揭示（公开）
  DARK_CAPTURE_PUBLIC,    // 吃暗子且策略 public（公开）
  DARK_CAPTURE_PRIVATE    // capturer_only：吃子方私下得知
};

struct Pin {
  Player owner = Player::RED;
  Position start;
  PieceType type = PieceType::NONE;
  PinSource source = PinSource::MOVER_REVEAL_PUBLIC;
  int ply = -1;
};

struct BeliefState {
  Player viewer = Player::RED;
  CapturePolicy policy = CapturePolicy::CAPTURER_ONLY;
  int ply = 0;
  std::array<std::vector<Position>, 2> start_squares{};
  std::array<std::map<int, Pin>, 2> pins;          // key = start.index()
  std::array<std::vector<Position>, 2> unknown;    // 未钉初始格（含棋盘暗格+本视角不知的幽灵格）
  std::array<std::array<int, PT_COUNT>, 2> residual{};  // 剩余多集
};

std::vector<Position> dark_start_squares(const Rules& r, Player p);
bool owner_of_dark_start(const Rules& r, Position q, Player& owner);

// 由观测构建信念（权威实现：对完整公开历史一次性折叠）。
BeliefState build_belief(const Rules& r, const Observation& obs);

// 增量折叠共用原语（BuildBelief 与 UpdateBelief 同一条代码路径）。
void ingest_record(BeliefState& b, const Rules& r, const PublicRecord& rec,
                   PieceType privately_learned);
void finalize_constraints(BeliefState& b, const Rules& r);

// 已钉型数 / 剩余多集总量（单调性用）。
int pinned_count(const BeliefState& b);
int residual_total(const BeliefState& b);

std::string dump_constraints(const BeliefState& b);

}  // namespace jieqi
