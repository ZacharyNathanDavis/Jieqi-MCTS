// SPDX-License-Identifier: MIT
#include "network_input_v2.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace jieqi {
namespace {

float normalized_count(int count, int denom) {
  if (count < 0 || denom <= 0 || count > denom)
    throw std::runtime_error("network v2: invalid normalized count");
  return static_cast<float>(count) / static_cast<float>(denom);
}

}  // namespace

NetworkInputV2 build_network_input_v2(const Observation& o,
                                      const BeliefState& b,
                                      const RuleSpec& rules) {
  if (o.viewer != o.side_to_move || o.viewer != b.viewer || o.policy != b.policy)
    throw std::runtime_error("network v2: observer/belief perspective mismatch");
  const std::string leak = assert_no_information_leak(o);
  if (!leak.empty()) throw std::runtime_error("network v2: " + leak);

  NetworkInputV2 out;
  out.board.fill(0.0f);
  out.global.fill(0.0f);

  for (int sq = 0; sq < N_SQ; ++sq) {
    const int code = o.cell[sq];
    if (code == 0) continue;
    const Position q = pos_from_index(sq);
    const int row = o.viewer == Player::RED ? q.row : (ROWS - 1 - q.row);
    const int view_sq = row * COLS + q.col;
    int channel = -1;
    if (code <= 2) {
      const Player owner = static_cast<Player>(code - 1);
      channel = owner == o.viewer ? 14 : 15;
    } else {
      const int encoded = code - 3;
      const int owner = encoded / PT_COUNT;
      const int type = encoded % PT_COUNT;
      const int owner_rel = owner == idx(o.viewer) ? 0 : 1;
      channel = owner_rel * PT_COUNT + type;
    }
    out.board[channel * N_SQ + view_sq] = 1.0f;
  }

  for (int row = 0; row < ROWS; ++row) {
    const float y = -1.0f + 2.0f * row / static_cast<float>(ROWS - 1);
    for (int col = 0; col < COLS; ++col) {
      const int sq = row * COLS + col;
      out.board[16 * N_SQ + sq] = y;
      out.board[17 * N_SQ + sq] =
          -1.0f + 2.0f * col / static_cast<float>(COLS - 1);
    }
  }

  constexpr int kInventoryTypes[6] = {0, 1, 2, 3, 4, 6};
  const Player players[2] = {o.viewer, other(o.viewer)};
  for (int rel = 0; rel < 2; ++rel) {
    for (int t = 0; t < 6; ++t) {
      const int type = kInventoryTypes[t];
      out.global[rel * 6 + t] = normalized_count(
          b.residual[idx(players[rel])][type], rules.dark_pool[type]);
    }
  }

  // Keep the deployed model's clock/ply feature scales across rule families.
  // Mistboard's 80-ply verdict is enforced by TrueState, independently.
  const int natural_denom = rules.is_mistboard() ? 120 : (rules.natural_enabled ? rules.natural_plies : 0);
  out.global[12] = natural_denom > 0
      ? normalized_count(std::min(o.no_progress, natural_denom), natural_denom)
      : 0.0f;
  const int ply_denom = rules.is_mistboard() ? 400 : (rules.move_limit_enabled ? rules.move_limit_plies : 0);
  out.global[13] = ply_denom > 0
      ? normalized_count(std::min(o.ply, ply_denom), ply_denom)
      : 0.0f;

  int dark_count[2] = {};
  double revealed_material[2] = {};
  for (int code : o.cell) {
    if (code == 0) continue;
    if (code <= 2) {
      const Player owner = static_cast<Player>(code - 1);
      ++dark_count[idx(owner)];
      continue;
    }
    const int encoded = code - 3;
    const int owner = encoded / PT_COUNT;
    const int type = encoded % PT_COUNT;
    const PieceType piece = static_cast<PieceType>(type);
    if (piece != PieceType::K)
      revealed_material[owner] += rules.value[type];
  }

  double material_cap = 0.0;
  for (int type = 0; type < PT_COUNT; ++type)
    if (type != pidx(PieceType::K))
      material_cap += rules.full_pool[type] * rules.value[type];
  if (material_cap <= 0.0)
    throw std::runtime_error("network v2: invalid material cap");

  for (int rel = 0; rel < 2; ++rel) {
    const int owner = idx(players[rel]);
    const auto& residual = b.residual[owner];
    int residual_total = 0;
    double residual_material = 0.0;
    for (int type = 0; type < PT_COUNT; ++type) {
      if (type == pidx(PieceType::K)) continue;
      residual_total += residual[type];
      residual_material += residual[type] * rules.value[type];
    }
    if (dark_count[owner] > 0 && residual_total == 0)
      throw std::runtime_error("network v2: dark pieces without residual inventory");
    const double expected_dark_material = residual_total > 0
        ? dark_count[owner] * residual_material / residual_total
        : 0.0;
    out.global[14 + rel] = normalized_count(
        dark_count[owner], rules.dark_count_per_side);
    out.global[16 + rel] = static_cast<float>(
        revealed_material[owner] / material_cap);
    out.global[18 + rel] = static_cast<float>(
        (revealed_material[owner] + expected_dark_material) / material_cap);
  }

  for (float value : out.global)
    if (!std::isfinite(value) || value < 0.0f || value > 1.0f)
      throw std::runtime_error("network v2: global feature out of range");
  return out;
}

}  // namespace jieqi
