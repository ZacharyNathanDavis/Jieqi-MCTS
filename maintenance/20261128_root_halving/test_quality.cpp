#include "search_quality.h"
#include <map>
#include <iostream>
#include <stdexcept>

using namespace jieqi::search_quality;
struct Node;
struct Outcome {int N=0;Node* child=nullptr;};
struct Edge {int N=0;bool quality_chance=false;std::map<int,Outcome> outcomes;};
struct Node {int side=0;double network_U=0;bool has_network_U=true;
  uint64_t quality_source_key=1;std::optional<double> terminal_U;
  std::map<int,Edge> edges;};
void require(bool ok,const char* text){if(!ok)throw std::runtime_error(text);}
void close(double a,double b,const char* text){require(std::abs(a-b)<1e-9,text);}
double val(const Node* n){
  if(n->terminal_U)return *n->terminal_U;
  double sum=n->has_network_U?n->network_U:0,count=n->has_network_U?1:0;
  for(const auto& edge:n->edges){double s=0,k=0;for(const auto& item:edge.second.outcomes){
    auto o=item.second;s+=o.N*(o.child->side==n->side?1:-1)*val(o.child);k+=o.N;}
    if(k){sum+=edge.second.N*s/k;count+=edge.second.N;}}
  return count?sum/count:0;
}
Edge link(Node& n,int count=1){Edge e;e.N=count;e.outcomes[0]={count,&n};return e;}
int main(){try{
  Node a;a.network_U=.4;auto root=link(a,10000);
  auto single=audit_edge<Node>(root,0,val);
  close(single.mean,.4,"single mean");close(single.effective_sources,1,"raw N must not inflate ESS");
  require(single.radius(2)>1,"constant repeated estimate needs nonzero uncertainty");
  Node b;b.side=1;b.network_U=-.8;b.quality_source_key=2;
  root.outcomes[0]={1,&a};root.outcomes[1]={3,&b};root.N=4;root.quality_chance=true;
  auto mixed=audit_edge<Node>(root,0,val);
  close(mixed.mean,.7,"local chance frequency and signs");
  close(mixed.second,.52,"second moment sign invariant");
  close(mixed.effective_sources,1.6,"weighted ESS");require(mixed.chance_se>0,"chance sampling uncertainty");
  a.quality_source_key=b.quality_source_key=5;
  close(audit_edge<Node>(root,0,val).effective_sources,1,"same NN input must coalesce across outcomes");
  b.terminal_U=-1.;a.terminal_U=1.;
  auto proven=audit_edge<Node>(root,0,val);
  close(proven.terminal_mass,1,"terminal source mass");close(proven.nn_mass,0,"terminal not NN");
  close(proven.mean,1,"both signs winning");require(proven.chance_se>0,"unseen outcome prior survives exact observed outcomes");
  root.quality_chance=false;root.outcomes.erase(1);root.outcomes[0]={100,&a};root.N=100;
  auto terminal=audit_edge<Node>(root,0,val);close(terminal.radius(2),0,"deterministic exact terminal no NN penalty");
  Node shared;shared.network_U=.2;shared.quality_source_key=44;
  Node left;left.network_U=.6;left.quality_source_key=22;left.edges[0]=link(shared,2);
  Node right;right.network_U=-.2;right.quality_source_key=33;right.edges[0]=link(shared,4);
  root.outcomes.clear();root.outcomes[0]={2,&left};root.outcomes[1]={3,&right};root.N=5;
  auto diamond=audit_edge<Node>(root,0,val);
  close(diamond.mean,.4*val(&left)+.6*val(&right),"diamond attribution equals recursive Q");
  require(diamond.unique_sources==3 && diamond.effective_sources<=3,"diamond merges shared source weights");
  auto repeated=audit_edge<Node>(root,0,val);close(repeated.mean,diamond.mean,"idempotence mean");
  close(repeated.effective_sources,diamond.effective_sources,"idempotence supports");
  auto bounded=audit_edge<Node>(root,0,val,1);require(bounded.unresolved_mass>0,"bounded audit leaves uncertainty");
  Node cycle;cycle.edges[0]=link(cycle);root=link(cycle);
  auto cycle_result=audit_edge<Node>(root,0,[](const Node*){return .25;});
  require(cycle_result.unresolved_mass>0 && cycle_result.nodes==1,"cycle must terminate, not manufacture proof");
  std::vector<Action> actions={{0,1000,.1,.6,.2,20,20,20,5,true},
                              {1,200,.5,.1,.15,20,20,20,5,true},
                              {2,2,-.4,.3,1.0,1,1,1,0,true}};
  auto choices=verification_candidates(actions);require(choices.size()==3 && choices[0]==0,"leader and both challenge types");
  auto uncertainty_actions=actions;
  uncertainty_actions.push_back({3,1,-.7,.0001,1.9,1,1,1,0,true});
  auto uncertain=verification_candidates(uncertainty_actions,true);
  require(uncertain.size()==3 && uncertain[0]==0 && uncertain[1]==1 && uncertain[2]==3,
          "uncertainty challenger can have low prior and low current Q");
  require(verification_candidates({}).empty(),"empty candidate set");
  require(verification_candidates({actions[0]}).size()==1,"one legal candidate");
  FinalGuard guard;require(!guard.observe(1202,actions,8,true),"single checkpoint not sufficient");
  require(!guard.observe(1202,actions,8,true),"repeated reads not new support");
  actions[1].new_evaluations=21;
  require(guard.observe(1302,actions,8,true)==1,"reliable challenger need not catch up in N");
  actions[1].effective_sources=1;require(!guard.observe(1402,actions,8,true),"pure catch-up not new evidence");
  actions[1].effective_sources=20;actions[1].verified=0;
  require(!guard.observe(1502,actions,8,true),"verification required");
  actions[1].verified=5;actions[1].q=-.2;
  require(!guard.observe(1602,actions,8,true),"Q reversal resets eligibility");
  actions[1].q=.5;actions[1].new_evaluations=30;
  require(!guard.observe(1702,actions,8,true),"new eligibility needs fresh confirmations");
  require(!guard.observe(1802,actions,8,true),"checkpoints without new actual input cannot certify");
  actions[1].new_evaluations=31;
  require(guard.observe(1902,actions,8,true)==1,"new actual input makes stable challenger eligible");
  actions[1].visits=1;
  require(!guard.observe(2002,actions,8,true),"relative visit floor rejects sparse high Q");
  actions[1].visits=200;actions[0].coherent=false;
  require(!guard.observe(2102,actions,8,true),"incoherent leader blocks final comparison");
  std::cout<<"PASS quality: perspective/moments/local chance/weighted sources/diamond/idempotence/bounded/cycle/candidates/final guards\n";
  return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
