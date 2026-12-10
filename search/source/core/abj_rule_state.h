// Opaque immutable rule state; no CNN, sampled identity, or search-Q interface.
#pragma once
#include <memory>
#include <string>
#include <vector>
namespace jieqi {
struct AbjRuleJudgment {bool judged=false;int value=32002;};
class AbjRuleState {
  struct Impl;
  std::shared_ptr<const Impl> impl_;
  explicit AbjRuleState(std::shared_ptr<const Impl> p):impl_(std::move(p)){}
 public:
  static std::shared_ptr<const AbjRuleState> from_history(const std::string& fen,const std::vector<std::string>& history={});
  // The suffix contains only the newly public mover reveal. Public unknown
  // captures leave ghost entries in the pool, exactly as ABJ history replay.
  std::shared_ptr<const AbjRuleState> fork(const std::string& token)const;
  bool allowed(const std::string& coordinate)const;
  std::vector<std::string> legal_moves()const;
  AbjRuleJudgment search_judgment(int search_depth)const;
  std::string fen()const;
  int counter()const;
  int action()const;
  int count()const;
  static size_t storage_bytes();
};
}
