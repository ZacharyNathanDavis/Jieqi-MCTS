// SPDX-License-Identifier: MIT
#pragma once
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>
#include "../core/types.h"
#include "policy_geometry_v2.h"

namespace jieqi {

inline int network_v2_action(const Move& move, Player viewer) {
  auto square = [viewer](Position p) {
    if (!p.valid()) throw std::invalid_argument("network v2: invalid action square");
    return (viewer == Player::RED ? p.row : 9 - p.row) * 9 + p.col;
  };
  return square(move.from) * 90 + square(move.to);
}

// Normalize ONLY exact legal actions. A large illegal logit cannot affect priors.
template<bool Compact>
inline std::vector<double> network_v2_legal_policy_impl(
    const std::vector<float>& logits, const std::vector<Move>& legal, Player viewer,
    double temperature = 1.0, double uniform_mix = 0.0,
    const std::array<int16_t,90>* source_offsets = nullptr) {
  if ((source_offsets ? (logits.empty() || logits.size()>2550) : logits.size() != (Compact ? 2550 : 8100)) || legal.empty())
    throw std::invalid_argument("network v2: policy shape/empty legal set");
  if (!std::isfinite(temperature) || temperature <= 0.0 ||
      !std::isfinite(uniform_mix) || uniform_mix < 0.0 || uniform_mix > 1.0)
    throw std::invalid_argument("network v2: invalid policy calibration");
  std::vector<double> probabilities;
  double maximum = -INFINITY;
  for (const auto& move : legal) {
    int action = network_v2_action(move, viewer);
    if constexpr (Compact) {
      const int source = action/90;
      action = kPolicyFullToGeometry[action];
      if (action < 0) throw std::runtime_error("network v2: legal move absent from compact geometry");
      if (source_offsets) {
        const int offset=(*source_offsets)[source];
        if (offset<0) throw std::runtime_error("network v2: legal move starts outside observer pieces");
        action=offset+action-kPolicyGeometrySourceOffsets[source];
        if (static_cast<size_t>(action)>=logits.size())
          throw std::runtime_error("network v2: observer policy index outside stored values");
      }
    }
    double value = logits[action] / temperature;
    if (!std::isfinite(value)) throw std::runtime_error("network v2: nonfinite legal logit");
    probabilities.push_back(value);
    maximum = std::max(maximum, value);
  }
  double total = 0.0;
  for (double& p : probabilities) total += (p = std::exp(p - maximum));
  const double uniform = uniform_mix / probabilities.size();
  for (double& p : probabilities)
    p = (1.0 - uniform_mix) * (p / total) + uniform;
  return probabilities;
}

inline std::vector<double> network_v2_legal_policy(
    const std::vector<float>& logits, const std::vector<Move>& legal, Player viewer,
    double temperature = 1.0, double uniform_mix = 0.0) {
  return network_v2_legal_policy_impl<false>(logits,legal,viewer,temperature,uniform_mix);
}

inline std::vector<float> network_v2_pack_policy(const std::vector<float>& logits) {
  if (logits.size() != 8100) throw std::invalid_argument("network v2: full policy shape required");
  std::vector<float> compact;
  compact.reserve(kPolicyGeometryToFull.size());
  for (uint16_t action : kPolicyGeometryToFull) compact.push_back(logits[action]);
  return compact;
}

inline std::vector<double> network_v2_compact_legal_policy(
    const std::vector<float>& logits, const std::vector<Move>& legal, Player viewer,
    double temperature = 1.0, double uniform_mix = 0.0) {
  return network_v2_legal_policy_impl<true>(logits,legal,viewer,temperature,uniform_mix);
}

struct ObserverPackedPolicy {
  std::vector<float> logits;
  std::array<int16_t,90> source_offsets;
};

// Only current observer-owned squares can start a legal action. All geometric
// destinations remain, including blocked/check-illegal ones; no legal generator
// or sampled hidden identity is used. The input is the same original observer
// tensor supplied to the NN, in the same relative orientation as action IDs.
inline ObserverPackedPolicy network_v2_pack_observer_policy(
    const std::vector<float>& logits, const float* observer_board, bool compact_source=false) {
  if (logits.size()!=(compact_source ? 2550 : 8100) || !observer_board)
    throw std::invalid_argument("network v2: observer policy requires matching logits and board");
  ObserverPackedPolicy result;
  result.source_offsets.fill(-1);
  size_t count=0;
  for (size_t source=0;source<90;++source) {
    bool own=observer_board[14*90+source]!=0.0f;
    for (size_t plane=0;plane<7 && !own;++plane) own=observer_board[plane*90+source]!=0.0f;
    if (own) {
      result.source_offsets[source]=static_cast<int16_t>(count);
      count+=kPolicyGeometrySourceOffsets[source+1]-kPolicyGeometrySourceOffsets[source];
    }
  }
  result.logits.reserve(count);
  for (size_t source=0;source<90;++source) if (result.source_offsets[source]>=0)
    for (size_t i=kPolicyGeometrySourceOffsets[source];i<kPolicyGeometrySourceOffsets[source+1];++i)
      result.logits.push_back(logits[compact_source ? i : kPolicyGeometryToFull[i]]);
  return result;
}

inline std::vector<double> network_v2_observer_legal_policy(
    const std::vector<float>& logits, const std::array<int16_t,90>& source_offsets,
    const std::vector<Move>& legal, Player viewer, double temperature=1.0, double uniform_mix=0.0) {
  return network_v2_legal_policy_impl<true>(logits,legal,viewer,temperature,uniform_mix,&source_offsets);
}

}  // namespace jieqi
