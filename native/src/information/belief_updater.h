// SPDX-License-Identifier: MIT
// Jieqi AI v0.1 - information/belief_updater.h
#pragma once

#include "belief_state.h"
#include "../core/rules.h"

namespace jieqi {

// 逐手增量更新信念。与 build_belief 共用 ingest_record/finalize_constraints，
// 因此增量结果必须与“从完整历史重建”逐字段一致。
class BeliefUpdater {
 public:
  BeliefUpdater(const Rules& rules, Player viewer, CapturePolicy policy);

  // 一手之后调用。privately_learned：capturer_only 下本 viewer 吃暗子时传真身，否则 NONE。
  void observe(const PublicRecord& rec, PieceType privately_learned);

  const BeliefState& current() const { return b_; }
  Player viewer() const { return b_.viewer; }

 private:
  const Rules& rules_;
  BeliefState b_;
};

}  // namespace jieqi
