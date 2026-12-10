#pragma once
#include <stdexcept>
namespace jieqi {
enum class Proof { Unknown=2, Loss=-1, Draw=0, Win=1 };
inline bool solved(Proof p) { return p!=Proof::Unknown; }
// No neural value, confidence threshold, visits or sampled-world pooling here.
template<class Node> Proof derive_proof(const Node& n) {
  if(n.terminal)return n.proof; // supplied only by rules
  bool complete=n.untried_ready && n.untried.empty() && !n.children.empty();
  bool draw=false;
  for(const auto& c:n.children){
    if(c->proof==Proof::Loss)return Proof::Win;
    if(c->proof==Proof::Unknown)complete=false;
    if(c->proof==Proof::Draw)draw=true;
  }
  if(!complete)return Proof::Unknown;
  return draw?Proof::Draw:Proof::Loss;
}
template<class Node> void update_proof(Node* n) {
  Proof next=derive_proof(*n);
  if(solved(n->proof) && next!=n->proof)
    throw std::runtime_error("nonmonotone rule proof");
  n->proof=next;
}
}
