// SPDX-License-Identifier: MIT
#pragma once

#include <array>
#include "../core/rulespec.h"
#include "../information/belief_state.h"

namespace jieqi {

inline constexpr int NET2_BOARD_CH = 18;
inline constexpr int NET2_GLOBAL_DIM = 20;
inline constexpr int NET2_BOARD_SIZE = NET2_BOARD_CH * N_SQ;

// Globals: 0..11 observer residual inventories, 12 no-progress clock,
// 13 ply, 14..15 dark counts by owner, 16..17 revealed material, and
// 18..19 expected on-board material by owner. All board aggregates are
// observer-visible and can be reconstructed from ABJ TrainRecords.

struct NetworkInputV2 {
  std::array<float, NET2_BOARD_SIZE> board{};
  std::array<float, NET2_GLOBAL_DIM> global{};
  bool operator==(const NetworkInputV2& other) const {
    return board == other.board && global == other.global;
  }
};

// Builds a strictly observer-only input. The viewer must be the side to move.
NetworkInputV2 build_network_input_v2(const Observation& observation,
                                      const BeliefState& belief,
                                      const RuleSpec& rules);

}  // namespace jieqi
