// ABJ2 training trace adapter. GPL-3.0-or-later, matching the derived engine.
// Observation data only: no self-play deal is reachable from this interface.
#pragma once
#include "position.h"
#include <cstdio>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>
#include <algorithm>
#include <filesystem>
#include <cstring>
#include <limits>

namespace jq::trace {
enum Kind : uint32_t { ROOT=1, HISTORY=2, PARAMETERS=3, SKY_HISTORY=4, ENTER=10, EXIT=11, RETURN_POINT=12,
 MOVE=20, UNDO=21, NULL_MOVE=22, NULL_UNDO=23, EVALUATION=30, TT_PROBE=31, TT_STORE=32,
 ITERATION=33, MOVE_ORDER=34, SKIP=35, CANDIDATE=36, CHANCE=40, CHANCE_VALUE=41,
 ROOT_EXTRA=50, ROOT_FEATURES=51, ROOT_HIDDEN=52, RULE_RESULT=53, ROOT_LEGAL=54, SEARCH_END=90 };
enum Mode : int { SEARCH=1, QSEARCH=2, CHILD=3 };
// Binary header is little-endian, fixed 64 bytes; optional payload follows.
#pragma pack(push,1)
struct Event {
 uint32_t kind, size;
 uint64_t id, parent, key, nodes;
 int32_t a,b,c,d,e,f;
};
#pragma pack(pop)
static_assert(sizeof(Event)==64);
class Writer;
inline thread_local Writer* current=nullptr;
class Writer {
 FILE* file=nullptr; std::string pending,final;
 std::vector<char> buffer;
 uint64_t written=0,maximum=0;
public:
 uint64_t serial=0,active=0,event_count=0;
 int observer=0;
 Writer(const std::string& path,const Position& p,uint64_t maxBytes):buffer(path.empty()?0:1<<20),maximum(maxBytes),observer(p.stm) {
  if(path.empty())return;
  if(current)throw std::runtime_error("nested trace writer");
  final=path;pending=path+".partial";
  if(std::filesystem::exists(std::filesystem::u8path(final))||std::filesystem::exists(std::filesystem::u8path(pending)))throw std::runtime_error("trace path already exists");
  if(!std::filesystem::u8path(final).parent_path().empty())std::filesystem::create_directories(std::filesystem::u8path(final).parent_path());
  file=std::fopen(pending.c_str(),"wb");if(!file)throw std::runtime_error("cannot create trace");
  std::setvbuf(file,buffer.data(),_IOFBF,buffer.size());
  const char magic[8]={'J','Q','T','R','C','0','0','1'};
  if(std::fwrite(magic,1,8,file)!=8)throw std::runtime_error("trace header write failed");written=8;
  try {
  current=this;
  std::string fen=p.fen(); emit(ROOT,0,0,p.key,0,p.stm,p.noCapture,p.gamePly,p.darkCount[0],p.darkCount[1],1,fen.data(),fen.size());
  // History preserves native rule context. It is never inferred from TT key.
  std::vector<uint8_t> hist;
  auto append=[&](const void* data,size_t size){auto q=static_cast<const uint8_t*>(data);hist.insert(hist.end(),q,q+size);};
  uint32_t n=p.keyHist.size();append(&n,4);
  for(auto k:p.keyHist)append(&k,8);
  for(auto c:p.checkHist)append(&c,1);
  for(auto m:p.moveHist){uint16_t x=m;append(&x,2);}
  emit(HISTORY,0,0,p.key,0,p.lastIrrev,p.moveHist.size(),p.checkHist.size(),g_chaseRule,NO_CAPTURE_LIMIT,0,hist.data(),hist.size());
  std::vector<uint8_t> sky;
  auto add=[&](const void* data,size_t size){auto q=static_cast<const uint8_t*>(data);sky.insert(sky.end(),q,q+size);};
  for(auto id:p.pieceIds)add(&id,2);
  for(const auto& e:p.skyHist){
   uint64_t lo=uint64_t(e.unionCheck),hi=uint64_t(e.unionCheck>>64);add(&lo,8);add(&hi,8);
   add(&e.count,2);add(&e.run,2);add(&e.action,1);add(&e.countKnown,1);add(&e.from,1);add(&e.to,1);add(&e.actor,1);add(&e.hasBoard,1);add(&e.board,4);
  }
  for(const auto& b:p.skyBoards)add(b.b,NUM_SQ);
  emit(SKY_HISTORY,0,0,p.key,0,p.skyHist.size(),p.skyBoards.size(),SKY_CHECK_LIM,SKY_CHASE_LIM,30,NUM_SQ,sky.data(),sky.size());
  }catch(...){current=nullptr;std::fclose(file);file=nullptr;throw;}
 }
 bool enabled()const{return file!=nullptr;}
 void emit(uint32_t kind,uint64_t id,uint64_t parent,uint64_t key,uint64_t nodes,
           int a=0,int b=0,int c=0,int d=0,int e=0,int f=0,const void* payload=nullptr,size_t bytes=0){
  if(!file)return;
  if(bytes>std::numeric_limits<uint32_t>::max())throw std::runtime_error("trace record too large");
  if(maximum&&written+sizeof(Event)+bytes>maximum)throw std::runtime_error("trace byte cap exceeded; partial file rejected");
  Event ev{kind,uint32_t(bytes),id,parent,key,nodes,a,b,c,d,e,f};
  if(std::fwrite(&ev,1,sizeof ev,file)!=sizeof ev||(bytes&&std::fwrite(payload,1,bytes,file)!=bytes))
   throw std::runtime_error("trace write failed; partial file rejected");
  written+=sizeof(ev)+bytes;++event_count;
 }
 void finish(const Position& p,int best,int score,int depth,uint64_t nodes,int elapsed,int stopped,const std::vector<Move>& pv){
  if(!file)return;
  emit(SEARCH_END,0,0,p.key,nodes,best,score,depth,elapsed,stopped,int(event_count),pv.data(),pv.size()*sizeof(Move));
  current=nullptr;
  bool ok=std::fflush(file)==0;int rc=std::fclose(file);file=nullptr;
  if(!ok||rc)throw std::runtime_error("trace close failed; partial file rejected");
  std::filesystem::rename(std::filesystem::u8path(pending),std::filesystem::u8path(final));
 }
 ~Writer(){if(current==this)current=nullptr;if(file)std::fclose(file);}
};
inline void event(Kind k,const Position& p,int a=0,int b=0,int c=0,int d=0,int e=0,int f=0,
                  const void* payload=nullptr,size_t size=0){
 if(current)current->emit(k,current->active,0,p.key,0,a,b,c,d,e,f,payload,size);
}
class Scope {
 Writer* w; const Position& p; uint64_t previous=0;
 int alpha,beta,mode,depth,ply,site=0;bool finished=false;
public:
 uint64_t id=0;
 Scope(const Position& position,int m,int a,int b,int dep,int pl,int aux,int flags,uint64_t nodes,int edge=0):
  w(current),p(position),alpha(a),beta(b),mode(m),depth(dep),ply(pl){
  if(!w)return;previous=w->active;id=++w->serial;w->active=id;
  int32_t state[6]={p.stm,p.noCapture,p.gamePly,p.checkHist.empty()?0:p.checkHist.back(),aux,flags};
  w->emit(ENTER,id,previous,p.key,nodes,m,a,b,dep,pl,edge,state,sizeof state);
 }
 template<class T>T mark(T v,int line){
  site=line;
  if(w)w->emit(RETURN_POINT,id,previous,p.key,0,line,int(v),mode,0,0,0);
  return v;
 }
 int finish(int v,bool stopped,uint64_t nodes,int effectiveDepth){
  finished=true;if(w){
   // Bounds are nominal selective-search status, never a game-theoretic proof.
   int bound=stopped?0:v<=alpha?1:v>=beta?2:3;
   w->emit(EXIT,id,previous,p.key,nodes,v,bound,site,stopped?1:0,effectiveDepth,mode);
   w->active=previous;
  }return v;
 }
 ~Scope(){if(w&&!finished)w->active=previous;}
};
inline void before_move(const Position& p,Move m){
 event(MOVE,p,m,p.board[to_sq(m)],p.noCapture,p.gamePly,p.stm,p.board[from_sq(m)]);
}
inline void before_undo(const Position& p,Move m,const StateInfo& s){
 event(UNDO,p,m,s.captured,s.noCapture,s.gamePly,p.stm,0);
}
inline void tt(Kind kind,const Position& p,uint64_t key,int hit,int depth,int bound,int value,int eval,int move,int generation){
 int32_t extra[2]={move,generation};
 if(current)current->emit(kind,current->active,0,key,0,hit,depth,bound,value,eval,0,extra,sizeof extra);
}
} // namespace jq::trace
