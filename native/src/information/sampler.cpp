// SPDX-License-Identifier: MIT
#include "sampler.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace jieqi {

InitialWorld sample_world(const BeliefState& b, Rng& rng) {
  InitialWorld w = make_empty_world(0);
  for (int k = 0; k < 2; ++k) {
    Player p = k == 0 ? Player::RED : Player::BLACK;
    // 钉型固定
    for (const auto& kv : b.pins[k])
      w.set(p, kv.second.start, kv.second.type);
    // 剩余多集
    std::vector<PieceType> pool;
    for (int t = 0; t < PT_COUNT; ++t)
      for (int n = 0; n < b.residual[k][t]; ++n)
        pool.push_back(static_cast<PieceType>(t));
    // 未知槽（belief.unknown 已按格号排序）
    std::vector<Position> slots = b.unknown[k];
    if (pool.size() != slots.size())
      throw std::runtime_error("sampler: residual/slot count mismatch");
    rng.shuffle(pool);
    for (size_t i = 0; i < slots.size(); ++i) w.set(p, slots[i], pool[i]);
  }
  return w;
}

InitialWorld sample_world_weighted_is(
    const BeliefState& b,
    const std::array<std::vector<SlotProbs>, 2>& P,
    Rng& rng, double& log_is) {
  InitialWorld w = make_empty_world(0);
  log_is = 0.0;
  for (int k = 0; k < 2; ++k) {
    Player p = k == 0 ? Player::RED : Player::BLACK;
    for (const auto& kv : b.pins[k])
      w.set(p, kv.second.start, kv.second.type);
    std::array<int, PT_COUNT> rem{};
    for (int t = 0; t < PT_COUNT; ++t) rem[t] = b.residual[k][t];
    const std::vector<Position>& slots = b.unknown[k];
    const std::vector<SlotProbs>& pk = P[k];
    if (pk.size() != slots.size())
      throw std::runtime_error("weighted sampler: P/slot count mismatch");
    for (size_t i = 0; i < slots.size(); ++i) {
      float tot = 0.0f;
      for (int t = 0; t < PT_COUNT; ++t)
        if (rem[t] > 0) tot += pk[i][t];
      int pick = -1;
      if (tot > 0.0f) {
        log_is += std::log((double)tot);
        double u = (double)(rng.next() >> 11) / (double)(1ULL << 53);
        float r = (float)(u * (double)tot), acc = 0.0f;
        for (int t = 0; t < PT_COUNT; ++t) {
          if (rem[t] <= 0) continue;
          acc += pk[i][t];
          if (acc >= r) { pick = t; break; }
        }
      }
      if (pick < 0) {
        std::vector<int> ok;
        for (int t = 0; t < PT_COUNT; ++t)
          if (rem[t] > 0) ok.push_back(t);
        pick = ok[rng.below((int)ok.size())];  // 坏值回退均匀
      }
      w.set(p, slots[i], static_cast<PieceType>(pick));
      rem[pick]--;
    }
  }
  return w;
}

WeightedWorld sample_weighted_is(
    const BeliefState& b,
    const std::array<std::vector<SlotProbs>, 2>& P, Rng& rng) {
  double log_is;
  InitialWorld w = sample_world_weighted_is(b, P, rng, log_is);
  return {std::move(w), log_is};
}

ConstrainedSampler::ConstrainedSampler(const Rules& rules, BeliefState belief,
                                       uint64_t key)
    : rules_(rules), belief_(std::move(belief)), key_(key) {}

InitialWorld ConstrainedSampler::sample(uint64_t index) const {
  uint64_t salt = idx(belief_.viewer) == 0 ? 0x52454453ULL : 0x424C4153ULL;
  Rng rng(splitmix64_const(key_ ^ salt ^ (index * 0x9E3779B97F4A7C15ULL +
                                          0x165667B19E3779F9ULL)));
  return sample_world(belief_, rng);
}

InitialWorld ConstrainedSampler::sample_balanced(uint64_t index,
                                                  uint64_t total) const {
  if (total <= 1) return sample(0);
  InitialWorld w = make_empty_world(0);
  for (int k = 0; k < 2; ++k) {
    Player p = k == 0 ? Player::RED : Player::BLACK;
    for (const auto& kv : belief_.pins[k])
      w.set(p, kv.second.start, kv.second.type);

    std::vector<PieceType> pool;
    for (int t = 0; t < PT_COUNT; ++t)
      for (int n = 0; n < belief_.residual[k][t]; ++n)
        pool.push_back(static_cast<PieceType>(t));
    const std::vector<Position>& slots = belief_.unknown[k];
    if (pool.size() != slots.size())
      throw std::runtime_error("balanced sampler: residual/slot count mismatch");

    // The random permutation is shared only within this K-world batch. Since
    // it is uniformly shuffled, every fixed cyclic shift remains a uniform
    // posterior world; the shifts reduce repeated marginal assignments.
    Rng rng(splitmix64_const(key_ ^ (idx(belief_.viewer) == 0
                                        ? 0x52454453ULL : 0x424C4153ULL) ^
                             (uint64_t)(k + 1) * 0xD1B54A32D192ED03ULL));
    rng.shuffle(pool);
    const uint64_t n = pool.size();
    if (n == 0) continue;
    const uint64_t offset = (index * n) / total;
    for (size_t i = 0; i < slots.size(); ++i)
      w.set(p, slots[i], pool[(i + offset) % n]);
  }
  return w;
}

RevealBatch ConstrainedSampler::sample_reveal_coupled(
    Player owner, Position start, int total) const {
  RevealBatch out = sample_reveal(owner, start, total);
  if (!out.stratified) return out;
  const int k = idx(owner);
  for (int wi = 0; wi < total; ++wi) {
    InitialWorld base = sample(wi);
    PieceType desired = out.samples[wi].reveal_type;
    if (base.t[k][start.index()] != desired) {
      std::vector<Position> donors;
      for (Position p : belief_.unknown[k])
        if (base.t[k][p.index()] == desired) donors.push_back(p);
      if (donors.empty()) throw std::runtime_error("coupled reveal: missing donor");
      Rng rng(splitmix64_const(key_ ^ 0x434F55504C4544ULL ^
          uint64_t(start.index() + 1) * 0xD1B54A32D192ED03ULL ^
          uint64_t(k + 1) * 0x94D049BB133111EBULL ^
          uint64_t(wi + 1) * 0x9E3779B97F4A7C15ULL));
      Position donor = donors[rng.below(donors.size())];
      std::swap(base.t[k][start.index()], base.t[k][donor.index()]);
    }
    out.samples[wi].world = std::move(base);
  }
  return out;
}

RevealBatch ConstrainedSampler::sample_reveal_after_pilot(
    Player owner, Position start, int total, int pilot) const {
  if (pilot < 1 || pilot >= total)
    throw std::invalid_argument("adaptive reveal: require 0 < pilot < K");
  ConstrainedSampler tail(rules_, belief_,
      splitmix64_const(key_ ^ 0x4144415054495645ULL));
  RevealBatch out = tail.sample_reveal(owner, start, total - pilot);
  const double fraction = double(total - pilot) / total;
  for (auto& q : out.samples) q.weight *= fraction;
  std::vector<RevealSample> combined;
  combined.reserve(total);
  for (int i = 0; i < pilot; ++i) {
    InitialWorld w = sample(i);
    PieceType type = w.t[idx(owner)][start.index()];
    combined.push_back({std::move(w), 1.0 / total, type});
  }
  for (auto& q : out.samples) combined.push_back(std::move(q));
  out.samples = std::move(combined);
  return out;
}

RevealBatch ConstrainedSampler::sample_reveal(Player owner, Position start,
                                              int total) const {
  if (total <= 0) throw std::invalid_argument("reveal sampler: K must be positive");
  const int k = idx(owner);
  const auto& slots = belief_.unknown[k];
  auto it = std::find(slots.begin(), slots.end(), start);
  if (it == slots.end())
    throw std::invalid_argument("reveal sampler: focal slot is not unknown");
  const int n = static_cast<int>(slots.size());  // includes unknown captured ghosts
  int pool_total = 0;
  RevealBatch out;
  std::array<int, PT_COUNT> allocations{};
  for (int t = 0; t < PT_COUNT; ++t) {
    pool_total += belief_.residual[k][t];
    if (belief_.residual[k][t] > 0) {
      ++out.possible_types;
      allocations[t] = 1;
    }
  }
  if (pool_total != n || n == 0)
    throw std::runtime_error("reveal sampler: residual/slot count mismatch");
  out.samples.reserve(total);
  if (total < out.possible_types) {
    // Do not silently drop a type with positive probability.
    for (int i = 0; i < total; ++i) {
      InitialWorld w = sample(i);
      PieceType type = w.t[k][start.index()];
      out.samples.push_back({std::move(w), 1.0 / total, type});
    }
    return out;
  }
  for (int i = out.possible_types; i < total; ++i) {
    int best = -1;
    double deficit = -1e30;
    for (int t = 0; t < PT_COUNT; ++t) {
      if (allocations[t] == 0) continue;
      double d = double(total) * belief_.residual[k][t] / n - allocations[t];
      if (d > deficit) { deficit = d; best = t; }
    }
    ++allocations[best];
  }
  int index = 0;
  for (int t = 0; t < PT_COUNT; ++t) {
    if (allocations[t] == 0) continue;
    // This is a LOCAL conditioning constraint, not an observed public reveal.
    BeliefState conditional = belief_;
    auto& unknown = conditional.unknown[k];
    unknown.erase(std::find(unknown.begin(), unknown.end(), start));
    --conditional.residual[k][t];
    conditional.pins[k][start.index()] =
        Pin{owner, start, static_cast<PieceType>(t),
            PinSource::MOVER_REVEAL_PUBLIC, -1};
    const double weight = double(belief_.residual[k][t]) / n / allocations[t];
    for (int j = 0; j < allocations[t]; ++j, ++index) {
      Rng rng(splitmix64_const(key_ ^ 0x52455645414CULL ^
                              uint64_t(start.index() + 1) * 0xD1B54A32D192ED03ULL ^
                              uint64_t(k + 1) * 0x94D049BB133111EBULL ^
                              uint64_t(index + 1) * 0x9E3779B97F4A7C15ULL));
      out.samples.push_back({sample_world(conditional, rng), weight,
                             static_cast<PieceType>(t)});
    }
  }
  // Avoid always allocating the final partial search batch to the same type.
  Rng perm(splitmix64_const(key_ ^ 0x535452415441ULL));
  perm.shuffle(out.samples);
  out.stratified = true;
  return out;
}

}  // namespace jieqi
