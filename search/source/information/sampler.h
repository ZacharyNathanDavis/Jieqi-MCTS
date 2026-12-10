// SPDX-License-Identifier: MIT
// Jieqi AI v0.1 - information/sampler.h
// ConstrainedSampler：在 Ω(I) 内对未知槽做均匀 Fisher-Yates 指派。
// 【禁止作弊】本模块只读取 BeliefState，绝不接触 TrueState / 暗子真身。
#pragma once

#include <array>
#include <cstdint>
#include <vector>
#include "../core/rules.h"
#include "../core/types.h"
#include "belief_state.h"

namespace jieqi {

// 每个未知槽对各棋子类型的权重（对齐 BeliefState.unknown 的槽顺序）。
using SlotProbs = std::array<float, PT_COUNT>;

// 给定信念与 RNG，采样一个具体世界（钉型固定，未知槽均匀指派剩余多集）。
InitialWorld sample_world(const BeliefState& belief, Rng& rng);

// ---- PL+IS（Plackett-Luce 提议 + 重要性权重）----
// 固定顺序 Plackett-Luce 加权无放回；P[k][i] 对齐 belief.unknown[k][i]。
// 每步归一化分母 Z_k = Σ(剩余可取类型的 P)，IS 权重 ω = ∏ Z_k，
// log_is = Σ log Z_k（采样时顺手累加，零额外成本）。
// 某槽权重和 <=0（网络给坏值）时该槽回退均匀。
InitialWorld sample_world_weighted_is(
    const BeliefState& belief,
    const std::array<std::vector<SlotProbs>, 2>& P,
    Rng& rng, double& log_is);

struct WeightedWorld {
  InitialWorld world;
  double log_is;
};
WeightedWorld sample_weighted_is(
    const BeliefState& belief,
    const std::array<std::vector<SlotProbs>, 2>& P, Rng& rng);

// Fixed-budget conditional strata at ONE unknown initial slot. Weights are
// exact probability mass / allocated samples, not learned proposals or IS.
struct RevealSample {
  InitialWorld world;
  double weight = 0.0;
  PieceType reveal_type = PieceType::NONE;
};
struct RevealBatch {
  std::vector<RevealSample> samples;
  bool stratified = false;  // false when K cannot cover every possible type
  int possible_types = 0;
};

class ConstrainedSampler {
 public:
  ConstrainedSampler(const Rules& rules, BeliefState belief, uint64_t key);

  // 第 index 个采样（确定性：由构造 key + index 派生 RNG）。
  InitialWorld sample(uint64_t index) const;

  // 同一决策点内的平衡排列采样。每个 world 仍是均匀后验样本，
  // 但共用一份随机化后的多集并使用循环偏移，降低 K 个世界的边际重复。
  InitialWorld sample_balanced(uint64_t index, uint64_t total) const;

  RevealBatch sample_reveal(Player owner, Position start, int total) const;

  // Keep sample(0..pilot-1) with mass pilot/total, then independently sample
  // conditional strata. The focal may be selected using the pilot only.
  RevealBatch sample_reveal_after_pilot(Player owner, Position start,
                                        int total, int pilot) const;

  // Conditional strata coupled to sample(i): change at most two unknown
  // same-side assignments by swapping with a uniformly selected donor.
  RevealBatch sample_reveal_coupled(Player owner, Position start, int total) const;

  const BeliefState& belief() const { return belief_; }
  uint64_t key() const { return key_; }

 private:
  const Rules& rules_;
  BeliefState belief_;
  uint64_t key_;
};

}  // namespace jieqi
