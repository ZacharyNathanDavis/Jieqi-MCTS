// Exact per-determinization rule bounds. No neural scores establish a proof.
#pragma once
#include <algorithm>
#include <stdexcept>
#include <vector>
#include "../core/game.h"
namespace jieqi {
struct RuleBound {
  int lower=-1,upper=1,distance=-1,witness=-1;
};
inline RuleBound negate_bound(RuleBound b){
  return {-b.upper,-b.lower,b.distance<0?-1:b.distance+1,b.witness};
}
inline RuleBound combine_bounds(const std::vector<RuleBound>& children,bool complete){
  RuleBound out;out.upper=complete?-1:1;
  for(size_t i=0;i<children.size();++i){
    auto b=negate_bound(children[i]);
    if(b.lower>out.lower){out.lower=b.lower;out.witness=int(i);}
    if(complete)out.upper=std::max(out.upper,b.upper);
  }
  if(out.lower>out.upper)throw std::runtime_error("invalid exact rule interval");
  if(out.lower==out.upper){
    int distance=out.lower==-1?0:1000000;
    bool known=true;
    for(size_t i=0;i<children.size();++i){
      auto b=negate_bound(children[i]);
      if(b.lower!=out.lower || b.upper!=out.upper)continue;
      if(b.distance<0){if(out.lower==-1)known=false;continue;}
      if((out.lower==-1 && b.distance>=distance) || (out.lower!=-1 && b.distance<distance)){
        distance=b.distance;out.witness=int(i);
      }
    }
    if(known && distance<1000000)out.distance=distance;
  }
  return out;
}
inline RuleBound terminal_bound(const TrueState& s){
  if(s.result()==GameResult::ONGOING)return {};
  int value=s.result()==GameResult::DRAW?0:
    ((s.result()==GameResult::RED_WIN)==(s.side_to_move()==Player::RED)?1:-1);
  return {value,value,0,-1};
}
// A capped independent terminal-only verifier. Unknown branches stay [-1,+1].
inline RuleBound verify_rule_horizon(const Rules& rules,const TrueState& s,int depth,int& remaining,int& nodes){
  if(remaining<=0)return {};
  --remaining;++nodes;
  if(s.result()!=GameResult::ONGOING)return terminal_bound(s);
  if(depth<=0)return {};
  MoveGenerator gen(rules);
  auto moves=gen.generate_legal(s.board(),s.side_to_move(),&s.rule_context());
  if(moves.empty())return {-1,-1,0,-1};
  std::vector<RuleBound> children;
  for(const auto& m:moves){
    if(remaining<=0)return combine_bounds(children,false);
    TrueState child=s;
    if(!child.apply(m))throw std::runtime_error("rule verifier generated illegal move");
    children.push_back(verify_rule_horizon(rules,child,depth-1,remaining,nodes));
    if(children.back().upper==-1)return combine_bounds(children,false);
  }
  return combine_bounds(children,true);
}
}
