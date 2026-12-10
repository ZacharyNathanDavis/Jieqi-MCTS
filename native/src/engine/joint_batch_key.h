// SPDX-License-Identifier: MIT
#pragma once
#include <string>
#include <string_view>
#include <cstring>
#include <unordered_map>
#include <vector>
#include "network_input_v2.h"

namespace jieqi {
// Neural-function identity only. Graph identity and legal actions are separate.
// Full bytes are compared after hashing; no struct padding or rounded floats.
inline std::string joint_input_key(const NetworkInputV2& input) {
  std::string key;
  key.reserve(sizeof(float) * (NET2_BOARD_SIZE + NET2_GLOBAL_DIM));
  key.append(reinterpret_cast<const char*>(input.board.data()),
             sizeof(float) * input.board.size());
  key.append(reinterpret_cast<const char*>(input.global.data()),
             sizeof(float) * input.global.size());
  return key;
}

struct JointInputHash {
  size_t operator()(const NetworkInputV2& input) const {
    const std::hash<std::string_view> hash;
    const size_t a = hash({reinterpret_cast<const char*>(input.board.data()),
                           sizeof(float) * input.board.size()});
    const size_t b = hash({reinterpret_cast<const char*>(input.global.data()),
                           sizeof(float) * input.global.size()});
    return a ^ (b + size_t(0x9e3779b9u) + (a << 6) + (a >> 2));
  }
};
inline bool same_joint_input(const NetworkInputV2& a, const NetworkInputV2& b) {
  return std::memcmp(a.board.data(), b.board.data(), sizeof(float) * a.board.size()) == 0 &&
         std::memcmp(a.global.data(), b.global.data(), sizeof(float) * a.global.size()) == 0;
}
struct JointBatchGroups {
  std::vector<size_t> unique_indices;
  std::vector<size_t> owner;
};
template<class Hash = JointInputHash>
JointBatchGroups group_joint_inputs(const std::vector<NetworkInputV2>& inputs, Hash hash = {}) {
  JointBatchGroups groups;
  groups.owner.reserve(inputs.size());
  groups.unique_indices.reserve(inputs.size());
  std::unordered_map<size_t, std::vector<size_t>> buckets;
  buckets.reserve(inputs.size());
  for (size_t i = 0; i < inputs.size(); ++i) {
    auto& candidates = buckets[hash(inputs[i])];
    size_t owner = groups.unique_indices.size();
    for (size_t candidate : candidates) {
      if (same_joint_input(inputs[i], inputs[groups.unique_indices[candidate]])) {
        owner = candidate;
        break;
      }
    }
    if (owner == groups.unique_indices.size()) {
      groups.unique_indices.push_back(i);
      candidates.push_back(owner);
    }
    groups.owner.push_back(owner);
  }
  return groups;
}
}  // namespace jieqi
