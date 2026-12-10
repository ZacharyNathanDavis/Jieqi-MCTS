#pragma once
#include <algorithm>
#include <cmath>
#include <vector>
#include <stdexcept>
namespace jieqi {
struct RootCell { double q=0;int visits=0;bool solved=false; };
// One decision per world per wave. Weights integrate worlds; visits allocate work.
// Breadth is mandatory every fourth wave. Heuristic priorities are not CIs.
inline int global_root_action(const std::vector<std::vector<RootCell>>& cells,
    const std::vector<double>& weights,int world,int wave){
  if(cells.empty() || cells.size()!=weights.size() || world<0 || world>=int(cells.size()))
    throw std::runtime_error("root scheduler shape");
  const int actions=int(cells.front().size());
  std::vector<double> means(actions,0);double mass=0;
  for(size_t w=0;w<cells.size();++w){
    if(int(cells[w].size())!=actions || weights[w]<=0)throw std::runtime_error("root scheduler weights");
    mass+=weights[w];for(int a=0;a<actions;++a)means[a]+=weights[w]*cells[w][a].q;
  }
  for(auto& m:means)m/=mass;
  int best=-1;double priority=-1e100;
  for(int a=0;a<actions;++a){
    const auto& c=cells[world][a];if(c.solved)continue;
    double p;
    if(wave%4==0)p=-double(c.visits); // exhaustive breadth floor
    else {
      double gap=*std::max_element(means.begin(),means.end())-means[a];
      double contrast=0;
      const int lead=int(std::max_element(means.begin(),means.end())-means.begin());
      for(size_t w=0;w<cells.size();++w){
        double d=(cells[w][a].q-cells[w][lead].q)-(means[a]-means[lead]);
        contrast+=weights[w]*d*d/mass;
      }
      p=(1.+std::sqrt(contrast))/((1.+c.visits)*(0.1+gap));
    }
    if(p>priority){priority=p;best=a;}
  }
  return best;
}
}
