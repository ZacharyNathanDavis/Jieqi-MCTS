// Experimental observer-only one-ply guidance with an explicit uniform mode.
// Never uses root-world child Q to update the shared action distribution.
#pragma once
#include <algorithm>
#include <cmath>
#include <functional>
#include <numeric>
#include "../information/sampler.h"
#include "tensor_builder.h"
#include "rule_bounds.h"
namespace jieqi {
struct ActorPolicyResult {
  Move move;
  int evals=0,worlds=0;
  bool fallback=false; // Explicit uniform/unscored mode, NOT a chosen first move.
  std::vector<Move> moves;
  std::vector<double> values,probabilities;
};
inline uint64_t actor_policy_seed(const std::string& key){
  uint64_t h=14695981039346656037ULL;for(unsigned char c:key){h^=c;h*=1099511628211ULL;}return h;
}
inline uint64_t actor_tie_mix(uint64_t x){
  x+=0x9e3779b97f4a7c15ULL;x=(x^(x>>30))*0xbf58476d1ce4e5b9ULL;
  x=(x^(x>>27))*0x94d049bb133111ebULL;return x^(x>>31);
}
inline void actor_distribution(ActorPolicyResult& out){
  const int n=int(out.moves.size());
  if(!n)throw std::runtime_error("empty actor policy");
  out.probabilities.assign(n,1./n);
  if(!out.fallback){
    // Fixed experimental prior: soft values, with a 25% uniform floor.
    // This is guidance from one-ply CNN values, not a confidence certificate.
    double best=*std::max_element(out.values.begin(),out.values.end()),sum=0;
    for(double q:out.values)sum+=std::exp(2*(q-best));
    for(int a=0;a<n;++a)out.probabilities[a]=.25/n+.75*std::exp(2*(out.values[a]-best))/sum;
  }
  out.move=out.moves[std::max_element(out.probabilities.begin(),out.probabilities.end())-out.probabilities.begin()];
}
inline ActorPolicyResult actor_observation_policy(const Rules& rules,const Observation& obs,int worlds,
    int remaining,const std::function<std::vector<float>(const std::vector<ValueInput>&)>& evaluate,
    std::vector<Move> public_legal={}){
  if(obs.viewer!=obs.side_to_move || worlds<1 || remaining<0)throw std::runtime_error("actor policy contract");
  ActorPolicyResult out;
  std::sort(public_legal.begin(),public_legal.end(),[](const Move& a,const Move& b){return a.uci()<b.uci();});
  // Legal hints contain only legal move coordinates. Their observation invariance
  // is tested independently; no Q, proof, visits or private identity is accepted.
  if(!public_legal.empty() && remaining<int(public_legal.size())){
    out.moves=std::move(public_legal);out.values.assign(out.moves.size(),0);
    out.fallback=true;actor_distribution(out);return out;
  }
  auto belief=build_belief(rules,obs);
  ConstrainedSampler sampler(rules,belief,actor_policy_seed(observation_key(obs)));
  MoveGenerator gen(rules);
  std::vector<TrueState> states;
  int count=worlds;
  for(int w=0;w<count;++w){
    TrueState s(rules);s.init_from_world(sampler.sample(w));
    for(const auto& r:obs.public_history)if(!s.apply(Move(r.from,r.to),false))throw std::runtime_error("actor history replay");
    s.reevaluate_terminal();
    auto legal=gen.generate_legal(s.board(),obs.side_to_move,&s.rule_context());
    std::sort(legal.begin(),legal.end(),[](const Move& a,const Move& b){return a.uci()<b.uci();});
    if(w==0){
      if(!public_legal.empty() && legal!=public_legal)throw std::runtime_error("actor legal hint differs");
      if(legal.empty())throw std::runtime_error("empty actor policy");
      out.moves=legal;out.values.assign(legal.size(),0);
      // Every evaluated world covers ALL actions. Never compare scored actions
      // with unscored zeros, or silently score only a prefix of the legal list.
      count=std::min(worlds,remaining/int(legal.size()));
      if(count==0){out.fallback=true;actor_distribution(out);return out;}
    }else if(legal!=out.moves)throw std::runtime_error("actor legal set differs across compatible worlds");
    states.push_back(std::move(s));
  }
  out.worlds=count;
  std::vector<ValueInput> x;std::vector<int> actions;
  for(auto& s:states)for(size_t a=0;a<out.moves.size();++a){
    TrueState child=s;if(!child.apply(out.moves[a]))throw std::runtime_error("actor move apply");
    if(child.result()!=GameResult::ONGOING)out.values[a]-=terminal_bound(child).lower/double(count);
    else{x.push_back(build_value_input(child,child.side_to_move()));actions.push_back(int(a));}
  }
  if(!x.empty()){
    auto v=evaluate(x);if(v.size()!=x.size())throw std::runtime_error("actor eval shape");
    out.evals=int(v.size());
    for(size_t i=0;i<v.size();++i){if(!std::isfinite(v[i]))throw std::runtime_error("actor nonfinite value");out.values[actions[i]]-=v[i]/count;}
  }
  actor_distribution(out);return out;
}
struct ActorSharedPolicy {
  ActorPolicyResult result;
  std::vector<int> visits;
  std::vector<uint64_t> tie;
  int total=0;
  ActorSharedPolicy(ActorPolicyResult p,const std::string& key):result(std::move(p)),visits(result.moves.size(),0){
    uint64_t seed=actor_policy_seed(key);
    for(size_t a=0;a<result.moves.size();++a)tie.push_back(actor_policy_seed(key+result.moves[a].uci())^seed);
  }
  Move next(){
    // Weighted fair queuing of a shared distribution. State contains no world Q
    // or world-specific solved mask. A blocked selection is deferred, not replaced
    // by the best action in that private world. Initial ties use observation hash.
    // Rescramble ties each draw. A repeated fixed action order aliases with
    // the K-world round-robin (e.g. gcd(44,12)=4), starving actions per world.
    int best=0;double deficit=-1e100;uint64_t salt=actor_tie_mix(uint64_t(total));
    for(size_t a=0;a<visits.size();++a){
      double d=result.probabilities[a]*(total+1)-visits[a];
      if(d>deficit+1e-12 || (std::abs(d-deficit)<=1e-12 && actor_tie_mix(tie[a]^salt)<actor_tie_mix(tie[best]^salt))){best=int(a);deficit=d;}
    }
    ++visits[best];++total;return result.moves[best];
  }
};
}
