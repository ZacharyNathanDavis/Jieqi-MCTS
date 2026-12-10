// SPDX-License-Identifier: MIT
// Jieqi AI v0.1 - information/consistency.h
// IsConsistent：判定一个 ConcreteWorld(InitialWorld) 是否属于信息集 Ω(I)。
#pragma once

#include <string>
#include "../core/game.h"
#include "belief_state.h"
#include "observation.h"

namespace jieqi {

enum class ConsistencyLevel {
  PIN_MULTISET,  // 钉型相等 ∧ 每方多集恰为 dark_pool（Ω(I) 的完备刻画）
  FULL_REPLAY    // 额外：从初始世界逐手重放，必须完整重现观测（经验证用）
};

struct ConsistencyReport {
  bool ok = true;
  std::string reason;
  operator bool() const { return ok; }
};

ConsistencyReport check_pins(const Rules& rules, const InitialWorld& world,
                             const BeliefState& belief);

ConsistencyReport is_consistent(const Rules& rules, const InitialWorld& world,
                                const BeliefState& belief,
                                ConsistencyLevel level = ConsistencyLevel::PIN_MULTISET);

// 以观测为准（内部构建信念；FULL_REPLAY 时逐手重放比对）。
ConsistencyReport is_consistent(const Rules& rules, const InitialWorld& world,
                                const Observation& obs,
                                ConsistencyLevel level = ConsistencyLevel::PIN_MULTISET);

}  // namespace jieqi
