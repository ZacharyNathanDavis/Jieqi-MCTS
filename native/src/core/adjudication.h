// SPDX-License-Identifier: MIT
// Jieqi AI v0.1 - core/adjudication.h
// 长将/长捉等【依赖历史】的裁决上下文。Board 只反映当前局面，
// 连续性（连续将军、连续捉同一子）必须由 TrueState 在逐手 apply 时维护，
// 重放时以完全相同的方式重建，因此不破坏确定性与可采样性。
#pragma once

#include <array>
#include <vector>
#include "types.h"
#include "abj_rule_state.h"

namespace jieqi {

struct RuleContext {
  std::shared_ptr<const AbjRuleState> native_abj;
  // 每方“连续将军”的己方差计数与每手将军子集合（暗子不能将军，故皆为明子）。
  std::array<int, 2> check_streak{0, 0};
  std::array<std::vector<std::vector<PieceId>>, 2> check_moves{};

  // 每方“连续长捉”：同一 chaser 连续攻击同一 target。
  std::array<int, 2> chase_streak{0, 0};
  std::array<bool, 2> chase_active{false, false};
  std::array<PieceId, 2> chase_chaser{};
  std::array<PieceId, 2> chase_target{};

  void clear_check(int k) {
    check_streak[k] = 0;
    check_moves[k].clear();
  }
  void clear_chase(int k) {
    chase_streak[k] = 0;
    chase_active[k] = false;
  }
  // 吃子或暗子首步翻开：清空双方所有连续性（循环被打破）。
  void reset_zeroing() {
    for (int k = 0; k < 2; ++k) {
      clear_check(k);
      clear_chase(k);
    }
  }
};

}  // namespace jieqi
