
#pragma once
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>
namespace jieqi {
inline std::vector<double> root_policy_probabilities(
    const std::vector<std::vector<float>>& out, const std::vector<int>& actions,
    const std::vector<bool>& dark, int worlds, bool split, double mixture) {
  if(out.size()!=4 || out[1].size()!=size_t(worlds)*8100 ||
     out[2].size()!=size_t(worlds)*8100 || out[3].size()!=size_t(worlds)*2 ||
     actions.size()!=dark.size() || actions.empty()) throw std::runtime_error("root policy output shape");
  std::vector<double> p(actions.size(),0.0);
  for(int w=0;w<worlds;++w) {
    double gate[2]={1,1};
    if(split) {
      bool available[2]={false,false};for(bool d:dark)available[d]=true;
      double mx=-1e300;for(int b=0;b<2;++b)if(available[b])mx=std::max(mx,double(out[3][w*2+b]));
      double den=0;for(int b=0;b<2;++b){gate[b]=available[b]?std::exp(out[3][w*2+b]-mx):0;den+=gate[b];}
      for(double& x:gate)x/=den;
    }
    for(int branch=0;branch<(split?2:1);++branch) {
      double mx=-1e300,den=0;bool any=false;
      const auto& logits=out[split?branch+1:1];
      for(size_t i=0;i<actions.size();++i)if(!split||int(dark[i])==branch){
        double v=logits[w*8100+actions[i]];if(!std::isfinite(v))throw std::runtime_error("nonfinite policy score");
        mx=std::max(mx,v);any=true;
      }
      if(!any)continue;
      for(size_t i=0;i<actions.size();++i)if(!split||int(dark[i])==branch)den+=std::exp(logits[w*8100+actions[i]]-mx);
      for(size_t i=0;i<actions.size();++i)if(!split||int(dark[i])==branch)
        p[i]+=(split?gate[branch]:1)*std::exp(logits[w*8100+actions[i]]-mx)/den/worlds;
    }
  }
  double sum=0;for(double& x:p){x=mixture*x+(1-mixture)/p.size();sum+=x;}
  if(!std::isfinite(sum)||std::abs(sum-1)>1e-6)throw std::runtime_error("root probability normalization");
  return p;
}
}
