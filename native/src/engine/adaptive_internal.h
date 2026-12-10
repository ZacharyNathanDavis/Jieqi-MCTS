// SPDX-License-Identifier: MIT
#pragma once
#include <algorithm>
#include <cmath>

namespace jieqi {
// Experimental scheduling only. No action is pruned, no value/proof is changed.
// Dark count is a conservative proxy, NOT an estimate of posterior uncertainty.
struct InternalPlan {
  bool expand = true;
  bool tactical_only = false;
};

inline InternalPlan adaptive_internal_plan(int mode, int remaining, int children,
    int visits, int dark, bool checked, int depth, int descents_since_expand,
    bool root) {
  if (remaining == 0) return {false, false};
  if (mode == 0 || root || depth >= 6) return {true, false};
  const int legal = remaining + children;
  const bool quiet_depth = mode == 2 && dark <= 6;
  // Checks/evasions get an early but bounded descent; quiet sparse positions
  // get a wider initial scan. Increasing visits restores full coverage.
  const double coefficient = checked ? 1.25 : (quiet_depth ? 2.0 : 1.5);
  const int floor = checked ? 2 : 4;
  const int width = std::min(legal, std::max(floor,
      int(std::ceil(coefficient * std::sqrt(double(std::max(1, visits)))))));
  const int allowance = quiet_depth ? 2 : 1;
  if (children < width || descents_since_expand >= allowance)
    return {true, false};
  // In dark/mixed positions a seen check or capture may bypass breadth.
  // At an in-check node every legal continuation is an evasion.
  return {false, !checked && !quiet_depth};
}
} // namespace jieqi
