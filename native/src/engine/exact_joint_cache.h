#pragma once

#include <cstdint>
#include <list>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>
#include "joint_batch_key.h"

namespace jieqi {

struct JointCacheStats {
  uint64_t calls = 0, requested = 0, hits = 0;
  uint64_t inferred_rows = 0, skipped_calls = 0, evictions = 0;
};

// One cache belongs to one immutable evaluator. Full input bytes and output
// layout determine identity. It stores only raw NN predictions, with no graph
// statistics, legal mask, rule outcome or sampled-world information.
template<class Prediction, class Hash = std::hash<std::string>>
class ExactJointCache {
 public:
  enum class Mode { FullCalls = 1, PartialRows = 2 };

  void configure(size_t capacity, Mode mode) {
    clear();
    capacity_ = capacity;
    mode_ = mode;
  }
  void clear() {
    order_.clear();
    entries_.clear();
    stats_ = {};
  }
  bool enabled() const { return capacity_ > 0; }
  size_t size() const { return entries_.size(); }
  const JointCacheStats& stats() const { return stats_; }

  template<class Infer>
  std::vector<Prediction> predict(const std::vector<NetworkInputV2>& inputs,
                                  bool compact, Infer&& infer) {
    if (!capacity_ || inputs.empty()) return infer(inputs);
    ++stats_.calls;
    stats_.requested += inputs.size();
    std::vector<std::string> keys;
    keys.reserve(inputs.size());
    std::vector<const Prediction*> cached(inputs.size(), nullptr);
    std::vector<size_t> destinations;
    for (size_t i = 0; i < inputs.size(); ++i) {
      keys.push_back(joint_input_key(inputs[i]));
      keys.back().push_back(compact ? 1 : 0);
      auto found = entries_.find(keys.back());
      if (found == entries_.end()) {
        destinations.push_back(i);
        continue;
      }
      ++stats_.hits;
      order_.splice(order_.begin(), order_, found->second.position);
      cached[i] = &found->second.prediction;
    }
    if (destinations.empty()) {
      ++stats_.skipped_calls;
      std::vector<Prediction> outputs;
      outputs.reserve(inputs.size());
      for (const Prediction* prediction : cached) outputs.push_back(*prediction);
      return outputs;
    }
    if (mode_ == Mode::FullCalls) {
      auto fresh = infer(inputs);
      if (fresh.size() != inputs.size()) throw std::runtime_error("joint cache output count");
      stats_.inferred_rows += inputs.size();
      for (size_t i = 0; i < inputs.size(); ++i) insert(keys[i], fresh[i]);
      return fresh;
    }
    std::vector<Prediction> outputs(inputs.size());
    for (size_t i = 0; i < cached.size(); ++i)
      if (cached[i]) outputs[i] = *cached[i];
    std::vector<NetworkInputV2> missing;
    missing.reserve(destinations.size());
    for (size_t i : destinations) missing.push_back(inputs[i]);
    auto fresh = infer(missing);
    if (fresh.size() != missing.size()) throw std::runtime_error("joint cache output count");
    stats_.inferred_rows += missing.size();
    // Cache publication follows complete successful inference and validation.
    // Duplicate misses retain separate destinations and chance-path backups.
    for (size_t i = 0; i < missing.size(); ++i) {
      const size_t destination = destinations[i];
      insert(keys[destination], fresh[i]);
      outputs[destination] = std::move(fresh[i]);
    }
    return outputs;
  }

 private:
  struct Entry {
    Prediction prediction;
    typename std::list<const std::string*>::iterator position;
  };
  void insert(const std::string& key, const Prediction& prediction) {
    if (entries_.find(key) != entries_.end()) return;
    auto inserted = entries_.emplace(key, Entry{prediction, {}});
    try {
      order_.push_front(&inserted.first->first);
    } catch (...) {
      entries_.erase(inserted.first);
      throw;
    }
    inserted.first->second.position = order_.begin();
    if (entries_.size() > capacity_) {
      const std::string* oldest = order_.back();
      entries_.erase(*oldest);
      order_.pop_back();
      ++stats_.evictions;
    }
  }
  size_t capacity_ = 0;
  Mode mode_ = Mode::FullCalls;
  JointCacheStats stats_;
  std::list<const std::string*> order_;
  std::unordered_map<std::string, Entry, Hash> entries_;
};

}  // namespace jieqi
