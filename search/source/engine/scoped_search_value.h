// A root-dependent search utility is never a terminal certificate or rule bound.
#pragma once
#include <atomic>
#include <cstdint>
#include <stdexcept>
namespace jieqi {
inline uint64_t fresh_search_scope(){
  static std::atomic<uint64_t> next{1};
  const auto id=next.fetch_add(1);if(!id)throw std::runtime_error("search scope exhausted");return id;
}
class ScopedSearchValue {
  bool active_=false;
  float value_=0;
  uint64_t scope_=0;
  int depth_=0, native_=32002;
 public:
  static ScopedSearchValue from_abj(bool judged,int native,uint64_t scope,int depth){
    ScopedSearchValue out;
    if(!judged || native==32002)return out;
    if(!scope || depth<1 || depth>=246)throw std::invalid_argument("invalid search utility scope/depth");
    if(native>32000 || native< -32000 || (native!=0 && (native<31754 && native> -31754)))
      throw std::runtime_error("unexpected nonterminal ABJ rule score");
    out.active_=true;out.value_=native==0?0.f:native>0?1.f:-1.f;
    out.scope_=scope;out.depth_=depth;out.native_=native;return out;
  }
  bool active()const{return active_;}
  float value(uint64_t scope)const{
    if(!active_ || scope!=scope_)throw std::runtime_error("stale/unscoped search utility");return value_;
  }
  uint64_t scope()const{return scope_;}
  int depth()const{return depth_;}
  int native_value()const{return native_;}
};
}
