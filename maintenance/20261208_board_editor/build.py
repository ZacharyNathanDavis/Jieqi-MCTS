"""Independent editor load: custom public root, matching pool sampler and replay."""
import json,hashlib,subprocess,os
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];PREV=ROOT/'maintenance/20261208_playable_ui';PARENT=ROOT/'maintenance/20261127_feedback_reuse'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def replace(s,a,b):assert s.count(a)==1,(a[:95],s.count(a));return s.replace(a,b)
def main():
    build=HERE/'build';build.mkdir(exist_ok=True)
    for n in ('is_mcts.cpp','impl.inc','recent_root.h','analysis_stream.inc'):(HERE/n).write_bytes((PREV/n).read_bytes())
    game=(PARENT/'source/core/game.cpp').read_text(encoding='utf-8')
    game=replace(game,'#include "game.h"','#include "game.h"\n#include "setup_context.h"')
    game=replace(game,'  cur_ = Player::RED;','  cur_ = ui_setup::context.active ? ui_setup::context.side : Player::RED;')
    game=replace(game,'    for (const LayoutItem& it : rules_->sorted_layout(p)) {','''    if(ui_setup::context.active) {
      for(int sq=0;sq<N_SQ;++sq){const char c=ui_setup::context.cells[sq];
        if(c=='.'||ui_setup::owner(c)!=k)continue;
        Piece pc;pc.owner=p;pc.pos=pos_from_index(sq);pc.present=true;
        pc.revealed=c!='X'&&c!='x';pc.type=ui_setup::type_at(world,p,pc.pos);
        if(pc.type==PieceType::NONE||(!pc.revealed&&pc.type==PieceType::K))throw std::runtime_error("setup missing sampled identity");
        pc.id=PieceId{p,pc.type,instance[k][pidx(pc.type)]++};board_.place(pc);
      }
      continue;
    }
    for (const LayoutItem& it : rules_->sorted_layout(p)) {''')
    game=replace(game,'void TrueState::init_random(uint64_t game_seed) {','''void TrueState::init_random(uint64_t game_seed) {
  if(ui_setup::context.active){
    game_seed_=game_seed;InitialWorld w=make_empty_world(game_seed);
    for(int k=0;k<2;++k){auto side=k?Player::BLACK:Player::RED;std::vector<PieceType> pool;
      for(int t=0;t<PT_COUNT;++t)for(int n=0;n<ui_setup::context.pool[k][t];++n)pool.push_back(static_cast<PieceType>(t));
      Rng rng(splitmix64_const(game_seed ^ (k?0x424C4102ULL:0x52454401ULL)));rng.shuffle(pool);
      const auto& dark=ui_setup::context.darks[k];if(pool.size()!=dark.size())throw std::runtime_error("setup pool count");
      for(size_t i=0;i<pool.size();++i)w.set(side,dark[i],pool[i]);
    }
    place_from_world(w);return;
  }''')
    game=replace(game,'void TrueState::recondition_hidden_world(const InitialWorld& world) {','''void TrueState::recondition_hidden_world(const InitialWorld& world) {
  if(ui_setup::context.active){
    const auto records=history_;init_from_world(world);
    for(const auto& expected:records){
      if(cur_!=expected.side||!rules_->legal(board_,Move(expected.from,expected.to),cur_)||
         !apply(Move(expected.from,expected.to),false))throw std::runtime_error("setup sampled replay illegal");
      const auto& got=history_.back();
      if(got.mover_dark!=expected.mover_dark||got.revealed_type!=expected.revealed_type||
         got.cap.occurred!=expected.cap.occurred||got.cap.target_dark!=expected.cap.target_dark||
         got.cap.dark_type_public!=expected.cap.dark_type_public||got.cap.revealed_type!=expected.cap.revealed_type)
        throw std::runtime_error("setup sampled replay disagrees with public evidence");
    }
    reevaluate_terminal();return;
  }''')
    (HERE/'game.cpp').write_text(game,encoding='utf-8')
    belief=(PARENT/'source/information/belief_state.cpp').read_text(encoding='utf-8')
    belief=replace(belief,'#include "belief_state.h"','#include "belief_state.h"\n#include "setup_context.h"')
    belief=replace(belief,'    b.start_squares[k] = dark_start_squares(r, p);','    b.start_squares[k] = ui_setup::context.active ? ui_setup::context.darks[k] : dark_start_squares(r, p);')
    belief=replace(belief,'    for (int t = 0; t < PT_COUNT; ++t) b.residual[k][t] = r.spec().dark_pool[t];','    for (int t = 0; t < PT_COUNT; ++t) b.residual[k][t] = ui_setup::context.active ? ui_setup::context.pool[k][t] : r.spec().dark_pool[t];')
    (HERE/'belief_state.cpp').write_text(belief,encoding='utf-8')
    u=(PREV/'jieqi_uci.cpp').read_text(encoding='utf-8')
    u=replace(u,'using namespace jieqi;','using namespace jieqi;\n#include "setup_context.h"\n#include "setup_command.inc"')
    u=replace(u,'    } else if(tok=="jqanalysis") {','''    } else if(tok=="jqsetup") {
      std::string cells,side,red,black,seedtext,extra;iss>>cells;
      if(cells=="off") {ui_setup::context={};if(is_search)is_search->clear_graph_context();std::printf("setup off\\n");}
      else if(!(iss>>side>>red>>black>>seedtext)||(iss>>extra))std::printf("setup error arguments\\n");
      else {
        char* end=nullptr;errno=0;uint64_t seed=std::strtoull(seedtext.c_str(),&end,10);std::string error;
        if(seedtext.empty()||seedtext.front()=='-'||!end||*end||errno==ERANGE)std::printf("setup error seed\\n");
        else if(ui_load_setup(rules,cells,side,red,black,seed,st,error)) {
          game_seed=seed;search_seed_override=false;if(is_search)is_search->clear_graph_context();std::printf("setup ok\\n");
        }else std::printf("setup error %s\\n",error.c_str());
      }
    } else if(tok=="jqanalysis") {''')
    (HERE/'jieqi_uci.cpp').write_text(u,encoding='utf-8')
    cmd=(PREV/'build.cmd').read_text(encoding='utf-8').replace(str(PREV/'is_mcts.cpp'),str(HERE/'is_mcts.cpp')).replace(str(PREV/'jieqi_uci.cpp'),str(HERE/'jieqi_uci.cpp')).replace(str(PREV/'build'),str(build))
    flags=next(l.split(' /c ')[0] for l in cmd.splitlines() if ' /c "' in l)
    extra=''
    for source,obj in [('game.cpp','core_game.obj'),('belief_state.cpp','information_belief_state.obj')]:
      extra+=flags+' /c "'+str(HERE/source)+'" /Fo:"'+str(build/obj)+'" || exit /b 1\n'
      cmd=cmd.replace(str(PARENT/'build'/obj),str(build/obj))
    lines=cmd.splitlines();lines.insert(2,extra);cmd='\n'.join(lines)+'\n'
    (HERE/'build.cmd').write_text(cmd,encoding='utf-8')
    with (HERE/'build.log').open('w',encoding='utf-8') as f:subprocess.run(['cmd','/c',str(HERE/'build.cmd')],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)
    for dll in (ROOT/'search/third_party/onnxruntime/lib').glob('onnxruntime*.dll'):
      if not (build/dll.name).exists():os.link(dll,build/dll.name)
    identity=dict(exe_sha256=sha(build/'jieqi_root_policy.exe'),parent_exe_sha256=sha(PREV/'build/jieqi_root_policy.exe'),
      source_sha256={n:sha(HERE/n) for n in ['is_mcts.cpp','game.cpp','belief_state.cpp','setup_context.h','setup_command.inc','jieqi_uci.cpp']},production_changed=False)
    (HERE/'identity.json').write_text(json.dumps(identity,indent=2),encoding='utf-8');print('EDITOR_ENGINE_BUILD_PASS',flush=True)
if __name__=='__main__':main()
