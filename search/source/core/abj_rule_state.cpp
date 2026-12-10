// Isolated build overlay for pinned ABJ/Stockfish GPL-3.0-or-later rules.
#include "abj_rule_state.h"
#include <algorithm>
#include <deque>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include "abj_native/position.h"
#include "abj_native/bitboard.h"
#include "abj_native/movegen.h"
#include "abj_native/uci.h"
namespace {
using namespace Stockfish;
#include "history_parser.inc"
void initialize(){static std::once_flag once;std::call_once(once,[]{Bitboards::init();Position::init();});}
Stockfish::Move coordinate_move(const std::string& s){
  if(s.size()!=4 || s[0]<'a'||s[0]>'i'||s[2]<'a'||s[2]>'i'||s[1]<'0'||s[1]>'9'||s[3]<'0'||s[3]>'9')return Stockfish::Move::none();
  return Stockfish::Move(Stockfish::Square((s[1]-'0')*9+s[0]-'a'),Stockfish::Square((s[3]-'0')*9+s[2]-'a'));
}
}
namespace jieqi {
struct AbjRuleState::Impl {
  Stockfish::Position position;
  std::deque<Stockfish::StateInfo> states;
};
std::shared_ptr<const AbjRuleState> AbjRuleState::from_history(const std::string& fen,const std::vector<std::string>& history){
  initialize();auto p=std::make_shared<Impl>();p->states.emplace_back();
  p->position.set(fen,&p->states.back());
  for(const auto& token:history){auto m=parse_history_move(p->position,token);apply_history_move(p->position,p->states,m);}
  return std::shared_ptr<const AbjRuleState>(new AbjRuleState(std::move(p)));
}
std::shared_ptr<const AbjRuleState> AbjRuleState::fork(const std::string& token)const{
  if(counter()>=80)throw std::runtime_error("cannot fork past ABJ natural limit");
  auto p=std::make_shared<Impl>();p->position.copy_for_chasing_from(impl_->position);
  auto m=parse_history_move(p->position,token);
  if(p->position.forbidden_by_skyrule_jieqi(m.move))throw std::invalid_argument("ABJ forbidden branch move");
  apply_history_move(p->position,p->states,m);
  return std::shared_ptr<const AbjRuleState>(new AbjRuleState(std::move(p)));
}
bool AbjRuleState::allowed(const std::string& coordinate)const{
  const auto m=coordinate_move(coordinate);const auto& pos=impl_->position;
  return m.is_ok() && pos.pseudo_legal(m) && pos.legal(m) && !pos.forbidden_by_skyrule_jieqi(m);
}
std::vector<std::string> AbjRuleState::legal_moves()const{
  std::vector<std::string> out;
  for(const auto m:Stockfish::MoveList<Stockfish::LEGAL>(impl_->position))
    if(!impl_->position.forbidden_by_skyrule_jieqi(m))out.push_back(Stockfish::UCIEngine::move(m));
  std::sort(out.begin(),out.end());return out;
}
AbjRuleJudgment AbjRuleState::search_judgment(int depth)const{
  if(depth<0 || depth>=Stockfish::MAX_PLY)throw std::invalid_argument("ABJ search depth out of range");
  // Upstream query has a mutable signature. Copy explicitly instead of casting
  // away immutability on a state shared by different search branches.
  Stockfish::Position query;query.copy_for_chasing_from(impl_->position);
  Stockfish::Value value=Stockfish::VALUE_NONE;
  const bool judged=query.rule_judge(value,depth,Stockfish::CHASING_RULE_SKYRULE_JIEQI);
  return {judged,int(value)};
}
std::string AbjRuleState::fen()const{return impl_->position.fen();}
int AbjRuleState::counter()const{return impl_->position.rule40_count();}
int AbjRuleState::action()const{return int(impl_->position.state()->skyruleAction);}
int AbjRuleState::count()const{return impl_->position.state()->skyruleCount;}
size_t AbjRuleState::storage_bytes(){return sizeof(Impl);}
}
