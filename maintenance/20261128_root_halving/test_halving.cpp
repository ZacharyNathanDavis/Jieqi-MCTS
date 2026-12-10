#include "root_halving.h"
#include <iostream>
#include <map>
#include <set>
using namespace jieqi::root_halving;
void require(bool ok,const char* why){if(!ok)throw std::runtime_error(why);}
int main(){
  std::vector<Action> actions;for(int i=0;i<45;++i)actions.push_back({i,i==0?.4:.6/44});
  for(int budget:{1,2,3,7,8,15,31,32,33,65,257,4096}) {
    Schedule s;s.reset(actions,budget,8,123);
    require(s.initial().front()==0,"prior leader missing");
    require(std::set<int>(s.initial().begin(),s.initial().end()).size()==s.initial().size(),"replacement");
    std::map<int,int> counts;int total=0;
    while(!s.done()) {
      std::map<int,int> phase_counts;
      while(s.issued()<s.phase_end()){int key=s.next();++counts[key];++phase_counts[key];++total;}
      int low=budget,high=0;for(int key:s.active()){low=std::min(low,phase_counts[key]);high=std::max(high,phase_counts[key]);}
      require(high-low<=1,"unbalanced phase");
      bool refused=false;try{s.advance(total-1,[](int k){return double(k);},[](int){return 1.;});}catch(const std::logic_error&){refused=true;}
      require(refused,"advanced before feedback");
      s.advance(total,[](int k){return double(k);},[](int){return 1.;});
    }
    require(total==budget,"budget mismatch");
    require(s.winner()==*std::max_element(s.initial().begin(),s.initial().end()),"known best arm lost");
  }
  Schedule x,y;x.reset(actions,4096,8,912);std::reverse(actions.begin(),actions.end());y.reset(actions,4096,8,912);
  require(x.initial()==y.initial(),"candidate ordering depends on legal vector order");
  std::set<int> coverage;
  for(uint64_t seed=0;seed<1000;++seed){Schedule z;z.reset(actions,4096,8,seed);coverage.insert(z.initial().begin(),z.initial().end());}
  require(coverage.size()==45,"low-prior actions never eligible");
  Schedule chance;chance.reset({{1,.5},{2,.5}},32,8,1);
  while(chance.issued()<chance.phase_end())chance.next();
  // Known expected utilities: 90% win/10% loss = .8; certain .5 is worse.
  chance.advance(32,[](int k){return k==1?.9- .1:.5;},[](int){return .5;});
  require(chance.winner()==1,"chance expectation lost");
  std::cout<<"PASS halving exact budgets, phase barriers, known arms, sampling and expectation\n";
}
