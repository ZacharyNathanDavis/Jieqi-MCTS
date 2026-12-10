// GPL-3.0-or-later. Native observation replay and bounded sample selection.
// No access to self-play deal identities. Only two supplied observer ledgers.
#pragma once
#include "vendor/json.hpp"
#include "sha256.h"
#include <array>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <vector>
#include <memory>
#include <chrono>

namespace compact {
using J=nlohmann::json;
inline void require(bool b,const char* text){if(!b)throw std::runtime_error(text);}
#pragma pack(push,1)
struct Event{uint32_t kind,size;uint64_t id,parent,key,nodes;int32_t a,b,c,d,e,f;};
#pragma pack(pop)
static_assert(sizeof(Event)==64);
inline std::string hex(const void* data,size_t n){const auto* p=(const uint8_t*)data;std::string s;s.reserve(2*n);const char* h="0123456789abcdef";for(size_t i=0;i<n;++i){s+=h[p[i]>>4];s+=h[p[i]&15];}return s;}
template<class T>inline T at(const void* p,size_t offset){T v;std::memcpy(&v,(const uint8_t*)p+offset,sizeof v);return v;}
struct State{
 std::array<int,90> board{};std::array<int,12> urn{};int side=0,no_capture=0,ply=0;
 bool operator==(const State&)const=default;
 J json()const{return J{{"board",board},{"urn",J::array({std::vector<int>(urn.begin(),urn.begin()+6),std::vector<int>(urn.begin()+6,urn.end())})},{"side",side},{"no_capture",no_capture},{"ply",ply}};}
 static State from(const J& j){State s;s.board=j.at("board").get<std::array<int,90>>();for(int a=0;a<2;++a)for(int k=0;k<6;++k)s.urn[a*6+k]=j.at("urn")[a][k];s.side=j.at("side");s.no_capture=j.at("no_capture");s.ply=j.at("ply");return s;}
 static State fen(const std::string& text){
  std::istringstream in(text);std::string board,stm,urn;int clock,number;require(bool(in>>board>>stm>>urn>>clock>>number),"Invalid root FEN");State s;int r=9,f=0;
  for(char c:board){if(c=='/'){require(f==9,"FEN rank width");--r;f=0;}else if(c>='1'&&c<='9')f+=c-'0';else{std::string types=" KRN BACP";int t=0;switch(std::toupper(c)){case 'K':t=1;break;case 'R':t=2;break;case 'N':t=3;break;case 'B':t=4;break;case 'A':t=5;break;case 'C':t=6;break;case 'P':t=7;break;case 'X':t=8;break;}require(t&&r>=0&&f<9,"FEN piece");s.board[r*9+f++]=t|(std::islower(c)?16:0);}}
  require(r==0&&f==9,"FEN dimensions");s.side=stm=="b";s.no_capture=clock;s.ply=(number-1)*2+s.side;
  if(urn!="-")for(size_t i=0;i<urn.size();){char c=urn[i++];size_t start=i;while(i<urn.size()&&std::isdigit(urn[i]))++i;auto slot=std::string("RNBACP").find(std::toupper(c));require(slot<6&&i>start,"FEN inventory");s.urn[(std::islower(c)?6:0)+slot]=std::stoi(urn.substr(start,i-start));}
  return s;
 }
};
template<class V>inline std::string tuple_repr(const V& values){std::string s="(";for(size_t i=0;i<values.size();++i){if(i)s+=", ";s+=std::to_string(values[i]);}if(values.size()==1)s+=",";return s+")";}
struct Group{State state;std::vector<uint32_t> path;int mode;std::vector<uint64_t> ids;bool root=false;std::string digest;
 std::string repr()const{return "("+tuple_repr(state.board)+", "+tuple_repr(state.urn)+", "+std::to_string(state.side)+", "+std::to_string(state.no_capture)+", "+std::to_string(state.ply)+", "+tuple_repr(path)+", "+std::to_string(mode)+")";}
 J key()const{return J::array({state.board,state.urn,state.side,state.no_capture,state.ply,path,mode});}
};
struct Frame{
 uint64_t id=0,parent=0,start_nodes=0,nodes=0,key=0;int mode=0,alpha=0,beta=0,depth=0,ply=0,edge=0,qply=0,flags=0,side=0,progress=0,
  score=0,bound=0,site=0,actual_depth=0,incoming_reveal=0,group=-1;size_t moves_length=0;bool hypothesis=false,verified=false,aborted=true,admitted=false;
 std::vector<uint64_t> children;std::vector<std::array<int,6>> evals;J chance=J::array();
};
struct Saved{State state;std::array<State,2> views;std::array<bool,2> valid;int progress;uint32_t move;bool null;uint64_t key;bool key_known;};
class Reducer{
 State state,original;std::array<State,2> views;std::array<bool,2> valid{false,false};std::vector<Saved> moves;
 std::vector<uint64_t> stack;std::vector<Frame> frames{1};std::vector<Group> groups;
 std::unordered_map<std::string,int> group_index;
 std::map<std::string,int> counts,rejections,sites;
 J root_history=nullptr,sky=nullptr,params=J::object(),footer=nullptr,extras=J::array(),root_legal=nullptr;
 bool root_seen=false,restricted=false,finished=false,key_known=false;int null_depth=0,progress=0,root_progress=0,max_internal=64;
 uint64_t known_key=0,event_count=0,node_budget=0;std::string root_fen;
 std::array<State,2> input_views;bool input_supplied=false;
 std::array<double,91> kind_seconds{};
 int group_for(int mode){
  std::string key;key.reserve(120+moves.size()*4);for(int x:state.board)key.push_back(char(x));for(int x:state.urn)key.push_back(char(x));
  auto add=[&](auto x){key.append((const char*)&x,sizeof x);};add(state.side);add(state.no_capture);add(state.ply);for(auto& m:moves)add(m.move);add(mode);
  auto found=group_index.find(key);if(found!=group_index.end())return found->second;
  Group g;g.state=state;g.mode=mode;for(auto& m:moves)g.path.push_back(m.move);int id=int(groups.size());groups.push_back(std::move(g));group_index.emplace(std::move(key),id);return id;
 }
 static bool eligible(const Frame& f){return f.bound==3&&std::abs(f.score)<8000;}
 const Frame& chosen(const Group& g)const{uint64_t best=0;for(auto id:g.ids)if(eligible(frames[id])&&(!best||std::pair(frames[id].actual_depth,id)>std::pair(frames[best].actual_depth,best)))best=id;return frames[best?best:g.ids.back()];}
 J frame_json(const Frame& f)const{
  J s=nullptr;if(f.admitted)s=groups[f.group].state.json();
  return J{{"id",f.id},{"parent",f.parent},{"mode",f.mode},{"alpha",f.alpha},{"beta",f.beta},{"depth",f.depth},{"ply",f.ply},
  {"edge",f.edge},{"qply",f.qply},{"flags",f.flags},{"side",f.side},{"start_nodes",f.start_nodes},{"key",f.key},{"state",s},
  {"moves_length",f.moves_length},{"hypothesis",f.hypothesis},{"no_progress",f.progress},{"children",f.children},{"evals",f.evals},
  {"site",f.site},{"observer_verified",f.verified},{"incoming_reveal",f.incoming_reveal},{"score",f.score},{"bound",f.bound},
  {"aborted",f.aborted},{"actual_depth",f.actual_depth},{"nodes",f.nodes}};
 }
public:
 explicit Reducer(int no_progress=0,const J& real_views=nullptr,int cap=64):progress(no_progress),root_progress(no_progress),max_internal(cap){
  require(no_progress>=0&&cap>=0,"Invalid compact context");if(!real_views.is_null()){require(real_views.size()==2,"Need both real actor ledgers");for(int i=0;i<2;++i)input_views[i]=State::from(real_views[i]);input_supplied=true;}}
 void consume(const Event& e,const void* payload){
#ifdef COMPACT_PROFILE
  struct Timer{double& seconds;std::chrono::steady_clock::time_point start=std::chrono::steady_clock::now();~Timer(){seconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();}} timer{kind_seconds[e.kind<=90?e.kind:0]};
#endif
  require(!finished,"Trailing event after complete root");++event_count;const int v[]={e.a,e.b,e.c,e.d,e.e,e.f};int k=e.kind;
  static const std::map<int,std::string> names={{1,"root"},{2,"history"},{3,"parameters"},{4,"sky_history"},{10,"enter"},{11,"exit"},{12,"return_point"},{20,"move"},{21,"undo"},{22,"null"},{23,"null_undo"},{30,"evaluation"},{31,"tt_probe"},{32,"tt_store"},{33,"iteration"},{34,"move_order"},{35,"skip"},{36,"candidate"},{40,"chance"},{41,"chance_value"},{50,"root_extra"},{51,"root_features"},{52,"root_hidden"},{53,"rule_result"},{54,"root_legal"},{90,"search_end"}};
  auto name=names.find(k);require(name!=names.end(),"Unknown trace event");++counts[name->second];require(e.size<16*1024*1024,"Invalid event size");
  if(k!=31&&k!=32){require(!key_known||known_key==e.key,"Key changed without move/undo");known_key=e.key;key_known=true;}
  if(k==1){
   require(!root_seen,"Repeated root");root_seen=true;root_fen=std::string((const char*)payload,e.size);state=original=State::fen(root_fen);
   require(state.side==v[0]&&state.no_capture==v[1]&&state.ply==v[2],"Root metadata mismatch");
   if(input_supplied){views=input_views;valid={true,true};require(views[state.side]==state,"Acting root ledger mismatch");}
   else{views={state,state};valid[state.side]=true;}
  }else if(k==2){
   require(root_history.is_null()&&e.size>=4,"Root history");uint32_t n=at<uint32_t>(payload,0);require(e.size==4+8*n+v[2]+2*v[1],"History length");
   J keys=J::array(),checks=J::array(),ms=J::array();for(uint32_t i=0;i<n;++i)keys.push_back(at<uint64_t>(payload,4+8*i));for(int i=0;i<v[2];++i)checks.push_back(at<uint8_t>(payload,4+8*n+i));for(int i=0;i<v[1];++i)ms.push_back(at<uint16_t>(payload,4+8*n+v[2]+2*i));
   require(n==checks.size()&&ms.size()+1==n&&keys.back().get<uint64_t>()==e.key,"Invalid root history");
   root_history=J{{"keys",keys},{"checks",checks},{"moves",ms},{"chase_rule",v[3]},{"natural_limit",v[4]},{"last_irreversible",v[0]}};
  }else if(k==3&&v[5]==0){std::istringstream in(std::string((const char*)payload,e.size));std::string s;while(std::getline(in,s)){auto p=s.find('=');require(p!=std::string::npos,"Parameter syntax");params[s.substr(0,p)]=s.substr(p+1);}node_budget=(uint64_t(uint32_t(v[2]))<<32)|uint32_t(v[1]);restricted=v[4]!=0;
  }else if(k==4){require(e.size==180+30*v[0]+90*v[1],"Sky history length");sky=J{{"entries",v[0]},{"boards",v[1]},{"check_limit",v[2]},{"chase_limit",v[3]},{"payload_hex",hex(payload,e.size)}};
  }else if(k==10){
   require(root_seen&&!root_history.is_null()&&e.id==frames.size()&&e.size==24,"Invalid call identity");require(e.parent==(stack.empty()?0:stack.back()),"Invalid call parent");
   int stm=at<int>(payload,0);require(stm==state.side&&at<int>(payload,4)==state.no_capture&&at<int>(payload,8)==state.ply,"Replay call mismatch");
   Frame f;f.id=e.id;f.parent=e.parent;f.mode=v[0];f.alpha=v[1];f.beta=v[2];f.depth=v[3];f.ply=v[4];f.edge=v[5];f.qply=at<int>(payload,16);f.flags=at<int>(payload,20);f.side=stm;f.start_nodes=e.nodes;f.key=e.key;f.moves_length=moves.size();f.progress=progress;
   f.hypothesis=restricted||null_depth||(e.parent&&(frames[e.parent].hypothesis||(frames[e.parent].mode==1&&f.mode==1&&frames[e.parent].ply==f.ply)));
   f.verified=valid[stm]&&views[stm]==state;
   if(!valid[stm])++rejections["unknown_private_capture_or_unsupplied_root_view"];else if(!(views[stm]==state))++rejections["different_actual_actor_inventory"];if(f.hypothesis)++rejections["hypothetical_game_context"];
   f.admitted=f.verified&&!f.hypothesis&&(f.mode==1||f.mode==2);if(f.admitted)f.group=group_for(f.mode);
   f.incoming_reveal=moves.empty()?0:(moves.back().move>>14)&15;
   if(e.parent)frames[e.parent].children.push_back(e.id);frames.push_back(std::move(f));stack.push_back(e.id);
  }else if(k==11){
   require(!stack.empty()&&stack.back()==e.id,"Unbalanced call exit");auto& f=frames[e.id];require(moves.size()==f.moves_length&&state.side==f.side,"Unrestored branch");
   require(e.nodes>=f.start_nodes&&v[1]==(v[3]?0:v[0]<=f.alpha?1:v[0]>=f.beta?2:3),"Invalid nodes/bound");
   f.score=v[0];f.bound=v[1];f.site=v[2];f.aborted=v[3]!=0;f.actual_depth=v[4];f.nodes=e.nodes-f.start_nodes;stack.pop_back();
   if(!f.aborted&&f.admitted){groups[f.group].ids.push_back(e.id);if(!f.parent)groups[f.group].root=true;}
  }else if(k==12){require(!stack.empty()&&stack.back()==e.id,"Return outside active call");++sites[std::to_string(v[0])];
  }else if(k==20||k==22){
   require(root_seen&&v[2]==state.no_capture&&v[3]==state.ply&&v[4]==state.side,"Move clocks");
   moves.push_back(Saved{state,views,valid,progress,k==20?uint32_t(v[0]):0x3fffu,k==22,known_key,key_known});
   if(k==22){++null_depth;++state.no_capture;++progress;}else{
    uint32_t m=v[0];int a=m&127,b=(m>>7)&127,reveal=(m>>14)&15;require(a<90&&b<90&&a!=b,"Move coordinates");int piece=state.board[a],victim=state.board[b],actor=state.side;
    require(piece&&(piece>>4)==actor&&victim==v[1]&&piece==v[5],"Move source/victim");
    if((piece&15)==8){require(reveal>=2&&reveal<=7&&state.urn[actor*6+reveal-2]>0,"Reveal inventory");--state.urn[actor*6+reveal-2];piece=reveal|actor*16;}else require(reveal==0,"Faceup reveal");
    state.board[a]=0;state.board[b]=piece;state.no_capture=victim?0:state.no_capture+1;progress=(victim||reveal)?0:progress+1;
    for(int i=0;i<2;++i){views[i].board[a]=0;views[i].board[b]=piece;if(reveal){auto& n=views[i].urn[actor*6+reveal-2];if(n<=0)valid[i]=false;else --n;}if(victim&&(victim&15)==8&&i==actor)valid[i]=false;views[i].no_capture=victim?0:views[i].no_capture+1;}
   }
   for(auto& view:views){view.side^=1;++view.ply;if(k==22)++view.no_capture;}state.side^=1;++state.ply;key_known=false;
  }else if(k==21||k==23){
   require(!moves.empty(),"Undo without move");auto old=std::move(moves.back());moves.pop_back();require(old.null==(k==23),"Wrong undo kind");if(k==21)require(old.move==uint32_t(v[0])&&old.state.board[(v[0]>>7)&127]==v[1],"Undo mismatch");if(k==23)--null_depth;state=old.state;views=old.views;valid=old.valid;progress=old.progress;known_key=old.key;key_known=old.key_known;
  }else if(k==30){if(!stack.empty())frames[stack.back()].evals.push_back({v[0],v[1],v[2],v[3],v[4],v[5]});
  }else if(k==40||k==41){
   if(k==40)require(v[2]>0&&v[3]>=v[2],"Chance probability");require(e.id<frames.size(),"Chance call missing");auto& f=frames[e.id];
   if(f.parent&&frames[f.parent].admitted){J expected=nullptr,coeff=nullptr;if(e.size==8)expected=at<double>(payload,0);if(e.size==40){coeff=J::array();for(int i=0;i<5;++i)coeff.push_back(at<double>(payload,i*8));}f.chance.push_back(J{{"kind",k},{"values",std::array<int,6>{v[0],v[1],v[2],v[3],v[4],v[5]}},{"expected_score",expected},{"coefficients",coeff}});}
  }else if(k==50||k==51||k==52){extras.push_back(J{{"kind",k},{"values",std::array<int,6>{v[0],v[1],v[2],v[3],v[4],v[5]}},{"payload_hex",hex(payload,e.size)}});
  }else if(k==54){require(e.size==4*v[0],"Root legal payload");root_legal=J::array();std::set<uint32_t> unique;for(int i=0;i<v[0];++i){auto m=at<uint32_t>(payload,i*4);require(unique.insert(m).second,"Repeated root legal move");root_legal.push_back(m);}
  }else if(k==90){
   require(stack.empty()&&moves.empty()&&state==original,"Incomplete root restoration");require(uint64_t(uint32_t(v[5]))==event_count-1,"Footer event count");require(e.size%4==0,"PV payload");J pv=J::array();for(size_t i=0;i<e.size;i+=4)pv.push_back(at<uint32_t>(payload,i));footer=J{{"best",v[0]},{"score",v[1]},{"completed_depth",v[2]},{"elapsed_ms",v[3]},{"stop_flag",bool(v[4])},{"nodes",e.nodes},{"pv",pv}};finished=true;
  }
 }
 J output(){
  require(finished&&!root_history.is_null(),"Missing complete footer/history");
  std::vector<int> roots,internal;for(int i=0;i<int(groups.size());++i)if(!groups[i].ids.empty()){if(groups[i].root)roots.push_back(i);else{groups[i].digest=sha256(groups[i].repr());internal.push_back(i);}}
  auto response=[&](int i){const auto& f=chosen(groups[i]);return f.mode==1&&f.side!=original.side&&f.depth>=1;};
  std::stable_sort(internal.begin(),internal.end(),[&](int a,int b){bool ar=response(a),br=response(b);return ar!=br?ar>br:groups[a].digest<groups[b].digest;});
  if(internal.size()>size_t(max_internal))internal.resize(max_internal);roots.insert(roots.end(),internal.begin(),internal.end());
  std::set<uint64_t> needed;J group_json=J::array();
  for(int g:roots){group_json.push_back(J{{"key",groups[g].key()},{"ids",groups[g].ids}});for(auto id:groups[g].ids)needed.insert(id);
   const auto& f=chosen(groups[g]);if(!eligible(f))continue;
   for(auto cid:f.children){needed.insert(cid);for(auto rid:frames[cid].children){needed.insert(rid);for(auto child:frames[rid].children)needed.insert(child);}}
   // qsearch history for this same exact context, used only as provenance.
   if(f.mode==1)for(auto& q:groups)if(q.mode==2&&q.state==groups[g].state&&q.path==groups[g].path){for(auto id:q.ids)needed.insert(id);group_json.push_back(J{{"key",q.key()},{"ids",q.ids},{"provenance_only",true}});break;}
  }
  J selected=J::object(),chance=J::object();for(auto id:needed){selected[std::to_string(id)]=frame_json(frames[id]);if(!frames[id].chance.empty())chance[std::to_string(id)]=frames[id].chance;}
  return J{{"schema","abj_native_reduction_v1"},{"root_fen",root_fen},{"root_history",root_history},{"root_sky_history",sky},
   {"parameters",params},{"search_end",footer},{"root_extras",extras},{"root_legal",root_legal},{"groups",group_json},{"frames",selected},{"chance_by_call",chance},
   {"events",event_count},{"event_counts",counts},{"calls",frames.size()-1},{"node_budget",node_budget},{"return_sites",sites},{"observer_rejected_calls",rejections},
   {"original",original.json()},{"actual_root_views",input_supplied?J::array({input_views[0].json(),input_views[1].json()}):J(nullptr)},{"root_no_progress",root_progress},
   {"kind_seconds",kind_seconds},{"internal_training_row_cap",max_internal},{"complete_trace",true},{"all_branches_restored",true}};
 }
};
}
