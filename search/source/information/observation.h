// SPDX-License-Identifier: MIT
// Jieqi AI v0.1 - information/observation.h
// Observation 是某玩家视角【唯一】可见的信息。绝不包含暗子真身。
#pragma once

#include <array>
#include <vector>
#include "../core/game.h"
#include "../core/types.h"

namespace jieqi {

// 格子视角编码：0=空；暗子=1+owner（未知块，无身份）；明子=3+owner*7+type
int cell_view_code(const Piece* p);

// Only public history-derived rule context is retained here. It contains no
// sampled hidden identities and is safe to expose to an observer network.
struct PublicRuleSummary {
  int repetition_count = 1;
  int check_plies_counted = 0;
  std::array<int, 2> check_streak{};
  std::array<int, 2> check_piece_streak{};
  std::array<int, 2> check_distinct_pieces{};
  std::array<int, 2> chase_streak{};
};

struct Observation {
  Player viewer = Player::RED;
  CapturePolicy policy = CapturePolicy::CAPTURER_ONLY;
  int ply = 0;
  Player side_to_move = Player::RED;
  GameResult result = GameResult::ONGOING;
  int no_progress = 0;
  uint64_t public_hash = 0;
  PublicRuleSummary rule_summary{};
  std::array<int, N_SQ> cell{};
  std::vector<PublicRecord> public_history;                 // 已按 policy 脱敏
  std::vector<PrivateCapture> my_private_captures;          // capturer_only 私有账

  bool operator==(const Observation& o) const;
  bool operator!=(const Observation& o) const { return !(*this == o); }
  std::string board_ansi() const;
};

// 生产接口：只从 TrueState 抽取 viewer 合法可见的信息。
Observation build_observation(const TrueState& s, Player viewer);
// Search cache lookup only: identical public board/rule fields, with both
// history ledgers omitted. Use build_observation for network/belief builders.
Observation build_observation_summary(const TrueState& s, Player viewer);
// Exact observer-only serialization, usable as a research policy/cache key.
std::string observation_key(const Observation& o);

// 结构性无泄露自检：cell 中暗子不得携带身份；公开历史不得含非公开的吃暗子型。
// 返回空串表示通过，否则返回违规描述。
std::string assert_no_information_leak(const Observation& o);

}  // namespace jieqi
