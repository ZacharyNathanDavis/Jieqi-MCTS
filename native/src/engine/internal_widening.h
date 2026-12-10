#pragma once
#include <algorithm>
#include <cmath>
namespace jieqi {
inline int internal_width_limit(int visits, int legal, double coefficient) {
  if (coefficient <= 0) return legal;
  return std::min(legal, std::max(2, int(std::ceil(coefficient * std::sqrt(double(std::max(1, visits)))))));
}
inline bool internal_expand_now(int remaining, int children, int visits,
                                double coefficient, bool root) {
  if (remaining == 0) return false;
  return root || coefficient <= 0 || children < internal_width_limit(visits, remaining + children, coefficient);
}
inline bool internal_child_eligible(bool terminal, bool ready, bool guard) {
  return !terminal && (!guard || ready);
}
}
