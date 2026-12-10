#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <deque>
#include <optional>
#include <stdexcept>
#include <vector>

namespace jieqi::recent_root {
struct Action { int64_t n=0; double q=0; };
struct Snapshot { uint64_t normal_n=0; std::vector<Action> actions; };
struct Proposal { size_t candidate=0, incumbent=0; double gap=0; uint64_t evidence_start=0; };
inline size_t leader(const Snapshot& s) {
  size_t best=0;
  for(size_t i=1;i<s.actions.size();++i)
    if(s.actions[i].n>s.actions[best].n ||
      (s.actions[i].n==s.actions[best].n && s.actions[i].q>s.actions[best].q))best=i;
  return best;
}
class Detector {
 public:
  std::deque<Snapshot> blocks;
  uint64_t snapshots=0;
  bool observe(const Snapshot& s) {
    if(!blocks.empty() && s.normal_n<blocks.back().normal_n)throw std::logic_error("recent root count decreased");
    if(!blocks.empty() && s.normal_n-blocks.back().normal_n<512)return false;
    blocks.push_back(s);if(blocks.size()>3)blocks.pop_front();++snapshots;return true;
  }
  std::optional<Proposal> propose(const Snapshot& final) const {
    if(blocks.size()<3 || final.actions.empty())return {};
    for(const auto& b:blocks)if(b.actions.size()!=final.actions.size())throw std::logic_error("recent root action set changed");
    size_t candidate=0;
    const size_t old=leader(final);
    for(int block=0;block<2;++block) {
      const auto& a=blocks[block];const auto& b=blocks[block+1];
      const auto total=b.normal_n-a.normal_n;if(total<512)return {};
      int64_t best=-1,sum=0;size_t winner=0;
      for(size_t i=0;i<b.actions.size();++i) {
        const auto delta=b.actions[i].n-a.actions[i].n;
        if(delta<0)throw std::logic_error("recent root action count decreased");
        sum+=delta;if(delta>best){best=delta;winner=i;}
      }
      if(sum!=total)throw std::logic_error("recent root ordinary count mismatch");
      if(block && candidate!=winner)return {};candidate=winner;
      const auto old_delta=b.actions[old].n-a.actions[old].n;
      if(best*100<int64_t(total)*90 || old_delta*100>int64_t(total)*5)return {};
    }
    if(candidate==old || final.actions[candidate].n<128)return {};
    for(const auto& b:blocks)
      if(b.actions[candidate].n<=0 || b.actions[old].n<=0 ||
        b.actions[candidate].q-b.actions[old].q<.01)return {};
    const double gap=final.actions[candidate].q-final.actions[old].q;
    if(gap<.01)return {};
    return Proposal{candidate,old,gap,blocks.front().normal_n};
  }
};
struct Verification {
  int issued=0;
  std::array<int,2> completed{};
  int checkpoints=0,last_checked=0;
  bool rejected=false;
  // The original recursive-Q after each completed32 verification simulations.
  void check(double gap,bool exact_refutation=false) {
    const int n=completed[0]+completed[1];
    if(n-last_checked<32)return;
    last_checked=n;++checkpoints;
    if(!std::isfinite(gap) || gap<.01 || exact_refutation)rejected=true;
  }
  bool passed() const {
    return completed[0]>=32 && completed[1]>=32 && completed[0]==completed[1] &&
      checkpoints>=2 && !rejected;
  }
};
} // namespace jieqi::recent_root
