// SPDX-License-Identifier: MIT
#pragma once
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <list>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace jieqi {

struct ValueCacheStats {
  uint64_t requested = 0, hits = 0, duplicates = 0, unique_inputs = 0;
  uint64_t evictions = 0;
};

// Cache ONLY the neural function of an exact input. It never stores search
// values, terminal results, histories, world weights or private observations.
// An evaluator owns one cache for its immutable model; not shared across threads.
template<class Input, class Hash = std::hash<std::string>>
class ExactValueCache {
 public:
  explicit ExactValueCache(size_t capacity = 0) : capacity_(capacity) {}
  ExactValueCache(const ExactValueCache&) = delete;
  ExactValueCache& operator=(const ExactValueCache&) = delete;

  void set_capacity(size_t capacity) {
    clear();
    capacity_ = capacity;
  }
  void clear() { order_.clear(); values_.clear(); }
  size_t size() const { return values_.size(); }
  size_t capacity() const { return capacity_; }
  const ValueCacheStats& stats() const { return stats_; }

  template<class Predict>
  std::vector<float> predict(const std::vector<Input>& inputs, Predict&& infer) {
    stats_.requested += inputs.size();
    if (inputs.empty()) return {};
    if (!capacity_) {
      auto out = infer(inputs);
      validate(out, inputs.size());
      stats_.unique_inputs += inputs.size();
      return out;
    }
    std::vector<float> out(inputs.size());
    std::vector<Input> missing;
    std::vector<std::string> keys;
    std::vector<std::pair<size_t, size_t>> destinations;
    std::unordered_map<std::string, size_t, Hash> pending;
    missing.reserve(inputs.size());
    destinations.reserve(inputs.size());
    for (size_t i = 0; i < inputs.size(); ++i) {
      const auto& x = inputs[i];
      // Full bytes are compared even when hash values collide. A sign bit or
      // one-bit input difference cannot cause a false cache hit.
      std::string key = exact_key(x);
      auto found = values_.find(key);
      if (found != values_.end()) {
        order_.splice(order_.begin(), order_, found->second.position);
        out[i] = found->second.value;
        ++stats_.hits;
        continue;
      }
      auto inserted = pending.emplace(key, missing.size());
      if (inserted.second) {
        missing.push_back(x);
        keys.push_back(std::move(key));
      } else ++stats_.duplicates;
      destinations.emplace_back(i, inserted.first->second);
    }
    if (!missing.empty()) {
      auto inferred = infer(missing);
      validate(inferred, missing.size());
      stats_.unique_inputs += missing.size();
      for (const auto& d : destinations) out[d.first] = inferred[d.second];
      for (size_t i = 0; i < keys.size(); ++i) {
        auto inserted = values_.emplace(std::move(keys[i]), Entry{inferred[i], {}});
        auto it = inserted.first;
        order_.push_front(&it->first);
        it->second.position = order_.begin();
        if (values_.size() > capacity_) {
          const std::string* oldest = order_.back();
          values_.erase(*oldest);
          order_.pop_back();
          ++stats_.evictions;
        }
      }
    }
    return out;
  }

 private:
  static std::string exact_key(const Input& x) {
    // Normal board tensors contain exact +0.0/1.0 bits. Lossless packing
    // avoids hashing/copying 5400 bytes per node. Other floats (including
    // negative zero) use a tagged full-byte key, with no rounding.
    std::string packed(1 + (x.size() + 7) / 8, '\0');
    packed[0] = 'B';
    for (size_t i = 0; i < x.size(); ++i) {
      uint32_t bits;
      static_assert(sizeof(*x.data()) == sizeof(bits), "float32 inputs required");
      std::memcpy(&bits, x.data() + i, sizeof(bits));
      if (bits == 0x3f800000u)
        packed[1 + i / 8] = char(static_cast<unsigned char>(packed[1 + i / 8]) | (1u << (i % 8)));
      else if (bits != 0) {
        std::string raw("R");
        raw.append(reinterpret_cast<const char*>(x.data()), x.size() * sizeof(*x.data()));
        return raw;
      }
    }
    return packed;
  }
  static void validate(const std::vector<float>& out, size_t expected) {
    if (out.size() != expected) throw std::runtime_error("value output size mismatch");
    for (float value : out)
      if (!std::isfinite(value)) throw std::runtime_error("nonfinite value output");
  }
  struct Entry {
    float value;
    typename std::list<const std::string*>::iterator position;
  };
  size_t capacity_;
  std::list<const std::string*> order_;
  std::unordered_map<std::string, Entry, Hash> values_;
  ValueCacheStats stats_;
};

}  // namespace jieqi
