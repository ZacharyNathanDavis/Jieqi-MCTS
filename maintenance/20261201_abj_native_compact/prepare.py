"""Create an isolated, fully reproducible ABJ2 search-trace build."""
from pathlib import Path
import json,hashlib,shutil,re,subprocess,difflib,sys,os
from concurrent.futures import ThreadPoolExecutor,as_completed
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
ORIGINAL=ROOT/'search/third_party/abj_20261127/producer_source'
SRC=HERE/'source';BUILD=HERE/'build'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def change(s,a,b,count=1):
 assert s.count(a)==count,(a[:130],s.count(a),count)
 return s.replace(a,b)

def tokens(s):
 # C++ comments/quoted literals are atomic, preventing accidental source rewrites.
 return list(re.finditer(r'//[^\n]*|/\*[\s\S]*?\*/|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|\breturn\b|[{};]',s))

def body_end(s,start):
 level=0
 for t in tokens(s[start:]):
  if t[0]=='{':level+=1
  elif t[0]=='}':
   level-=1
   if level==0:return start+t.end()-1
 raise ValueError('unbalanced function')

def method_end(s,name,start):
 following={'child':'Value Worker::qsearch','qsearch':'Value Worker::search','search':'void Worker::report'}[name]
 return s.index('\n}\n\n'+following,start)+1

def wrap(s,name,mode,depth,aux,flags):
 start=s.index('{',s.index('Value Worker::'+name+'('));end=method_end(s,name,start)
 body=s[start+1:end];sites=[];edits=[]
 ts=tokens(body)
 for i,t in enumerate(ts):
  if t[0]!='return':continue
  # All original return expressions in these methods are simple expressions;
  # their first tokenized semicolon terminates the statement (no embedded lambdas).
  sem=next(z for z in ts[i+1:] if z[0]==';')
  expr=body[t.end():sem.start()].strip()
  assert 'return' not in expr and '{' not in expr,(name,expr)
  line=s[:start+1+t.start()].count('\n')+1
  context=body[max(0,t.start()-240):sem.end()]
  sites.append(dict(function=name,line=line,expression=expr,context=context))
  edits.append((t.start(),sem.end(),f'return trace_scope.mark(({expr}), {line});'))
 for a,b,text in reversed(edits):body=body[:a]+text+body[b:]
 # One original stateless helper returns a Value; capture the trace scope.
 body=body.replace('auto sat = [](Value v)','auto sat = [&](Value v)')
 prefix=f'\n    trace::Scope trace_scope(pos,trace::{mode},alpha,beta,{depth},ply,{aux},{flags},nodes.load(std::memory_order_relaxed),'+('m' if name=='child' else '0')+');\n    const Value traced_value = [&]() -> Value {'
 suffix=f'\n    }}();\n    return Value(trace_scope.finish(traced_value,G.stop.load(),nodes.load(std::memory_order_relaxed),{depth}));\n'
 return s[:start+1]+prefix+body+suffix+s[end:],sites

def prepare():
 teacher=json.loads((ROOT/'ABJ_TEACHER.json').read_text(encoding='utf-8'))
 protected={str(p):sha(ROOT/p) for p in ['BASELINE.json','PRODUCTION.json','SP1_SEARCH.json','ABJ_TEACHER.json',
  'search/source/engine/is_mcts.cpp',teacher['analysis_executable'],teacher['producer_executable'],teacher['weights']]}
 if not (HERE/'identity.json').exists():save(HERE/'identity.json',dict(teacher=teacher,protected_sha256=protected,original_sources={p.name:sha(p) for p in ORIGINAL.iterdir() if p.is_file()}))
 else:assert json.loads((HERE/'identity.json').read_text(encoding='utf-8'))['protected_sha256']==protected
 SRC.mkdir(exist_ok=True);BUILD.mkdir(exist_ok=True)
 for p in ORIGINAL.iterdir():
  if p.is_file():shutil.copyfile(p,SRC/p.name)
 shutil.copyfile(HERE/'trace.h',SRC/'trace.h')
 s=(SRC/'search.h').read_text(encoding='utf-8')
 s=change(s,'struct Limits {','struct Limits {\n    std::string tracePath;\n    uint64_t traceMaxBytes = 0;\n    int traceExtras = 0;')
 (SRC/'search.h').write_text(s,encoding='utf-8',newline='\n')
 s=(SRC/'search.cpp').read_text(encoding='utf-8');s='#include "trace.h"\n'+s
 # Record exact method return sites, including inner chance-component returns.
 sites=[]
 for name,mode,d,aux,flags in [('qsearch','QSEARCH','0','qply','0'),('search','SEARCH','depth','0','int(pvNode)|int(cutNode)*2'),('child','CHILD','depth','qply','int(pvNode)|int(cutNode)*2')]:
  s,ss=wrap(s,name,mode,d,aux,flags);sites+=ss
 # Evals are only those actually executed; no new per-node NN evaluation.
 a=s.index('    Value eval_at(');b=s.index('\n    void clear()',a)
 ev=s[a:b];opening=ev.index('{');closing=ev.rfind('}')
 ev=ev[:opening+1]+'\n        const Value traced_eval=[&]() -> Value {'+ev[opening+1:closing]+'\n        }();\n        trace::event(trace::EVALUATION,pos,traced_eval,ply,inSmallProbe?1:0);\n        return traced_eval;\n'+ev[closing:]
 s=s[:a]+ev+s[b:]
 # Raw and corrected static values also cover TT eval reuse.
 s=s.replace('standPat = corrected(rawStand);','standPat = corrected(rawStand);\n        trace::event(trace::EVALUATION,pos,rawStand,ply,2,standPat);')
 s=s.replace('eval = corrected(rawEval);','eval = corrected(rawEval);\n        trace::event(trace::EVALUATION,pos,rawEval,ply,2,eval);')
 # Order, skipped moves, chosen move updates, iterative deepening and retries.
 s=s.replace('const int hist = quiet ? quiet_stat(us, m, pidx16(p.board[from_sq(m)]), ply) : 0;',
  'const int hist = quiet ? quiet_stat(us, m, pidx16(p.board[from_sq(m)]), ply) : 0;\n        const int trace_order[6]={int(killers[ply][0]),int(killers[ply][1]),int(counter),int(ttMove),int(excluded[ply]),int(staticEv[ply])};\n        trace::event(trace::MOVE_ORDER,p,m,scores[i],legalCount,hist,int(capture)|int(dark)*2|int(givesCheck)*4,depth,trace_order,sizeof trace_order);')
 s=s.replace('        Value v;\n        if (legalCount == 1)', '        trace::event(trace::CANDIDATE,p,m,alpha,beta,newDepth,0,0);\n        Value v;\n        if (legalCount == 1)')
 s=s.replace('            if (r > 0) STAT(lmr);','            trace::event(trace::CANDIDATE,p,m,alpha,alpha+1,newDepth-r,1,r);\n            if (r > 0) STAT(lmr);')
 s=s.replace('        if (dark) STAT(darkSearched);','        trace::event(trace::CANDIDATE,p,m,alpha,beta,newDepth,2,v);\n        if (dark) STAT(darkSearched);')
 s=s.replace('if (v > bestValue) {','if (v > bestValue) {\n            trace::event(trace::CANDIDATE,p,m,alpha,beta,0,3,v);')
 s=s.replace('        rootDepth = d;','        trace::event(trace::ITERATION,pos,d,0,0,0,0,0);\n        rootDepth = d;')
 s=s.replace('            v = search(alpha, beta, d, 0, true, false);','            trace::event(trace::ITERATION,pos,d,1,alpha,beta,delta,0);\n            v = search(alpha, beta, d, 0, true, false);')
 s=s.replace('        bestScore = v;','        bestScore = v;\n        trace::event(trace::ITERATION,pos,d,2,bestMove,v,0,0);')
 # Every actual skip/continue gets a source identifier, including child modes.
 for name in ['qsearch','search']:
  a=s.index('{',s.index('Value Worker::'+name+'('));b=method_end(s,name,a);part=s[a:b]
  # Existing braced continue sites and single-line conditions need an expression
  # preserving the exact conditional scope. Replace the statement with a block.
  part=part.replace('continue;', '{ trace::event(trace::SKIP,pos,__LINE__,depth_placeholder,m); continue; }')
  part=part.replace('depth_placeholder','0' if name=='qsearch' else 'depth')
  s=s[:a]+part+s[b:]
 # Chance branch support, mode and conditional parameters; actual children are
 # already fully recorded through nested calls and move/undo events.
 s=s.replace('    // Bounded chance expansion:', '    for(int ti=0;ti<n;++ti) trace::event(trace::CHANCE,p,base_move(m),slots[ti],cnt[ti],p.urnTotal[us],depth,chanceLayers);\n    // Bounded chance expansion:')
 s=s.replace('        double dl = 0.0, e0[NUM_SLOTS] = {};','        trace::event(trace::CHANCE_VALUE,p,base_move(m),pd,rhoPct,top,int(pvProbe)|int(staticProbe)*2|int(mixCall)*4,cvI);\n        double dl = 0.0, e0[NUM_SLOTS] = {};')
 s=s.replace('                if (G.stop) return trace_scope.mark', '                trace::event(trace::CHANCE_VALUE,p,base_move(m),slots[i],pdi,1,0,0,&e0[i],sizeof(double));\n                if (G.stop) return trace_scope.mark',1)
 s=s.replace('            e0[j] = std::clamp(v2e(vj), eMin, eMax);','            e0[j] = std::clamp(v2e(vj), eMin, eMax);\n            trace::event(trace::CHANCE_VALUE,p,base_move(m),slots[j],depth,2,vj,0,&e0[j],sizeof(double));')
 s=s.replace('        const double a = (v2e(alpha) - off) / c, b = (v2e(beta) - off) / c;',
  '        const double trace_coeff[5]={c,off,pr,dl,e0[cvI]};\n        trace::event(trace::CHANCE_VALUE,p,base_move(m),slots[cvI],depth,3,rhoPct,top,trace_coeff,sizeof trace_coeff);\n        const double a = (v2e(alpha) - off) / c, b = (v2e(beta) - off) / c;')
 s=s.replace('        const Value r = mapped(v);','        const Value r = mapped(v);\n        trace::event(trace::CHANCE_VALUE,p,base_move(m),slots[cvI],depth,4,v,r);')
 s=s.replace('    STATN(outcomes, k);','    STATN(outcomes, k);\n    for(int ti=0;ti<k;++ti)trace::event(trace::CHANCE_VALUE,p,base_move(m),oSlot[ti],oDepth[ti],5,oCnt[ti],p.urnTotal[us]);')
 # qsearch tried moves and values are useful even though its action set is
 # capture/evasion-only. The reducer keeps that restriction explicit.
 s=s.replace('        const Value v = child(m, alpha, beta, 0, ply, false, false, qply);',
  '        trace::event(trace::CANDIDATE,p,m,alpha,beta,0,0,0);\n        const Value v = child(m, alpha, beta, 0, ply, false, false, qply);\n        trace::event(trace::CANDIDATE,p,m,alpha,beta,0,2,v);')
 # Root file is created inside the actual synchronous worker thread.
 needle='    Shared& G = impl_->G;\n    auto& workers = impl_->workers;'
 replacement='''    Shared& G = impl_->G;
    auto& workers = impl_->workers;
    if(!limits.tracePath.empty() && workers.size()!=1)throw std::runtime_error("full trace requires one search thread; parallel independent games are supported");
    trace::Writer trace_writer(limits.tracePath,root,limits.traceMaxBytes);
    if(trace_writer.enabled()){
        std::string settings=std::string("TraceSourceIdentity=")+ABJ_TRACE_SOURCE_ID+"\\n";
        for(const auto& item:params())settings+=std::string(item.name)+"="+std::to_string(*item.value)+"\\n";
        trace_writer.emit(trace::PARAMETERS,0,0,root.key,0,limits.depth,int(limits.nodes),int(limits.nodes>>32),limits.movetime,limits.searchMoves.size(),0,settings.data(),settings.size());
        if(!limits.searchMoves.empty())trace_writer.emit(trace::PARAMETERS,0,0,root.key,0,0,0,0,0,0,1,limits.searchMoves.data(),limits.searchMoves.size()*sizeof(Move));
    }'''
 s=change(s,needle,replacement)
 s=change(s,'    const int nLegal = root.gen_legal(legal);','    const int nLegal = root.gen_legal(legal);\n    trace::event(trace::ROOT_LEGAL,root,nLegal,0,0,0,0,0,legal,nLegal*sizeof(Move));')
 s=change(s,'    if (nLegal == 0) return res;','    if (nLegal == 0) { trace_writer.finish(root,res.best,res.score,res.depth,0,0,0,res.pv); return res; }')
 # Root-only extra signals are opt-in and run after ordinary search. They never
 # consume the search node budget or alter its histories/TT.
 a='    return res;\n}\n\nint Searcher::hashfull()'
 b='''    if(trace_writer.enabled() && limits.traceExtras){
        Position copy=root;
        nnue::Accumulator acc; nnue::refresh(copy,acc);
        int psqt=0,positional=0;
        const int runtime=hnn::runtime_value(acc.hnn,copy.stm,&psqt,&positional);
        trace::event(trace::ROOT_EXTRA,copy,1,psqt,positional,runtime,hnn::evaluate(acc.hnn,copy.stm),hnn::width());
        Move ms[MAX_MOVES];const int count=copy.gen_legal(ms);
        for(int i=0;i<count;++i){
            if(g_chaseRule==CHASE_RULE_SKYRULE && copy.skyrule_forbids_legal_move(ms[i]))continue;
            trace::event(trace::ROOT_EXTRA,copy,2,ms[i],search::see_value(copy,ms[i]),copy.is_capture(ms[i]),copy.is_dark_move(ms[i]),0);
        }
        for(int sq=0;sq<NUM_SQ;++sq)if(copy.board[sq] && type_of(copy.board[sq])==DARK && color_of(copy.board[sq])==copy.stm){
            int loss=0;int status=search::threat_reveal(copy,sq,&loss);
            trace::event(trace::ROOT_EXTRA,copy,3,sq,status,loss,0,0);
        }
        uint32_t tuples[2048];const int nt=thr::gen_all(copy.board,tuples);
        trace::event(trace::ROOT_FEATURES,copy,nt,0,0,0,0,0,tuples,nt*sizeof(uint32_t));
        if(limits.traceExtras>1){
            std::vector<int16_t> values;for(int side=0;side<2;++side)values.insert(values.end(),acc.hnn.v[side],acc.hnn.v[side]+hnn::width());
            trace::event(trace::ROOT_HIDDEN,copy,hnn::width(),2,0,0,0,0,values.data(),values.size()*sizeof(int16_t));
        }
    }
    trace_writer.finish(root,res.best,res.score,res.depth,res.nodes,res.timeMs,G.stop,res.pv);
    return res;
}

int Searcher::hashfull()'''
 s=change(s,a,b)
 s='#include "trace_build_id.h"\n'+s
 (SRC/'search.cpp').write_text(s,encoding='utf-8',newline='\n');save(HERE/'return_sites.json',sites)
 # Position changes give the complete branch path without per-node board dumps.
 s=(SRC/'position.cpp').read_text(encoding='utf-8');s='#include "trace.h"\n'+s
 for signature,hook in [('void Position::do_move(Move m, StateInfo& st) {','trace::before_move(*this,m);'),
                       ('void Position::undo_move(Move m, const StateInfo& st) {','trace::before_undo(*this,m,st);'),
                       ('void Position::do_null(StateInfo& st) {','trace::event(trace::NULL_MOVE,*this,0,0,noCapture,gamePly,stm);'),
                       ('void Position::undo_null(const StateInfo& st) {','trace::event(trace::NULL_UNDO,*this,0,0,st.noCapture,st.gamePly,stm);')]:
  s=change(s,signature,signature+'\n    '+hook)
 # Rule returns carry explicit native repetition reasons. No new check is run.
 begin=s.index('{',s.index('int Position::repetition_status() const'));end=s.index('\n}\n\nbool Position::has_major',begin)+1
 body=s[begin+1:end]
 s=s[:begin+1]+'\n    const int traced_rule=[&]() -> int {'+body+'\n    }();\n    trace::event(trace::RULE_RESULT,*this,1,traced_rule,noCapture,gamePly,g_chaseRule);\n    return traced_rule;\n'+s[end:]
 (SRC/'position.cpp').write_text(s,encoding='utf-8',newline='\n')
 # TT instrumented without adding members or changing replacement decisions.
 s=(SRC/'tt.h').read_text(encoding='utf-8');s='#include "trace.h"\n'+s
 s=s.replace('                out = e;','                out = e;\n                if(trace::current)trace::current->emit(trace::TT_PROBE,trace::current->active,0,key,0,1,e.depth,e.genBound&3,e.value,e.eval,e.move,&e.genBound,1);')
 s=s.replace('        found = false;','        if(trace::current)trace::current->emit(trace::TT_PROBE,trace::current->active,0,key,0,0);\n        found = false;')
 s=s.replace('            write(*slot, e);','            write(*slot, e);\n            if(trace::current)trace::current->emit(trace::TT_STORE,trace::current->active,0,key,0,1,e.depth,e.genBound&3,e.value,e.eval,e.move,&e.genBound,1);')
 (SRC/'tt.h').write_text(s,encoding='utf-8',newline='\n')
 s=(SRC/'uci.cpp').read_text(encoding='utf-8');s='#include <iomanip>\n'+s
 s=change(s,'            else if (tok == "searchmoves") {','            else if (tok == "trace") is >> std::quoted(lim.tracePath);\n            else if (tok == "traceextras") is >> lim.traceExtras;\n            else if (tok == "tracemaxbytes") is >> lim.traceMaxBytes;\n            else if (tok == "searchmoves") {') if 'Limits lim;' in s else s
 # Actual variable name is verified below, never silently skip integration.
 if 'tok == "trace"' not in s:
  assert False,'inspect UCI limits name'
 s=s.replace('std::quoted(lim.tracePath)','std::quoted(lim.tracePath, char(34), char(0))')
 (SRC/'uci.cpp').write_text(s,encoding='utf-8',newline='\n')
 modify_selfplay()
 identity=hashlib.sha256(''.join(p.name+sha(p) for p in sorted(SRC.iterdir()) if p.is_file() and p.name!='trace_build_id.h').encode()).hexdigest()
 (SRC/'trace_build_id.h').write_text('#pragma once\n#define ABJ_TRACE_SOURCE_ID "'+identity+'"\n',encoding='utf-8')
 save(HERE/'source_identity.json',dict(source_identity=identity))
 patch=''
 for p in SRC.iterdir():
  if p.is_file() and (ORIGINAL/p.name).exists() and sha(p)!=sha(ORIGINAL/p.name):
   patch+=''.join(difflib.unified_diff((ORIGINAL/p.name).read_text(encoding='utf-8').splitlines(True),p.read_text(encoding='utf-8').splitlines(True),fromfile='original/'+p.name,tofile='source/'+p.name))
 (HERE/'export.patch').write_text(patch,encoding='utf-8')
 print('PREPARED independent sources',len(sites),'return sites',flush=True)


def modify_selfplay():
 s=(SRC/'selfplay.cpp').read_text(encoding='utf-8')
 s=s.replace('#include "search.h"','#include "search.h"\n#include <filesystem>\n#include <iomanip>')
 s=change(s,'    int policyTopK = 0;','    int policyTopK = 0;\n    std::string traceDir;\n    int traceExtras = 1;\n    uint64_t traceMaxBytes = 0;')
 s=change(s,'        else if (key == "policytopk") is >> cfg.policyTopK;',
  '        else if (key == "policytopk") is >> cfg.policyTopK;\n        else if (key == "tracedir") is >> std::quoted(cfg.traceDir);\n        else if (key == "traceextras") is >> cfg.traceExtras;\n        else if (key == "tracemaxbytes") is >> cfg.traceMaxBytes;')
 s=change(s,'    int result = 0;','''    int result = 0;
    std::string termination="unknown";
    std::ostringstream observed;
    FILE* events=nullptr;
    if(!cfg.traceDir.empty()){
        std::filesystem::create_directories(std::filesystem::u8path(cfg.traceDir));
        std::string name=cfg.traceDir+"/game_"+std::to_string(gameSeed)+".jsonl.partial";
        if(std::filesystem::exists(std::filesystem::u8path(name))||std::filesystem::exists(std::filesystem::u8path(name.substr(0,name.size()-8))))throw std::runtime_error("game trace already exists");
        events=std::fopen(name.c_str(),"wb");if(!events)throw std::runtime_error("cannot create game events");
        std::fprintf(events,"{\\"type\\":\\"game_start\\",\\"schema\\":\\"abj_fulltrace_game_v1\\",\\"seed\\":\\"%llu\\",\\"random_plies\\":%d,\\"max_ply\\":%d,\\"chase_rule\\":%d,\\"natural_limit\\":%d}\\n",(unsigned long long)gameSeed,randomPlies,cfg.maxPly,g_chaseRule,NO_CAPTURE_LIMIT);
    }''')
 s=s.replace('if (n == 0) { result = side == RED ? -1 : 1; break; }','if (n == 0) { result = side == RED ? -1 : 1; termination="no_legal_move"; break; }')
 for status in [1,2,3]:
  a={1:'if (rs == 1) { result = 0; break; }',2:'if (rs == 2) { result = side == RED ? 1 : -1; break; }',3:'if (rs == 3) { result = side == RED ? -1 : 1; break; }'}[status]
  s=change(s,a,a.replace('break;',f'termination="native_repetition_{status}"; break;'))
 s=change(s,'if (v.noCapture >= NO_CAPTURE_LIMIT || ply >= cfg.maxPly) { result = 0; break; }',
 'if (v.noCapture >= NO_CAPTURE_LIMIT || ply >= cfg.maxPly) { result = 0; termination=v.noCapture>=NO_CAPTURE_LIMIT?"native_no_capture":"max_ply_truncation"; break; }')
 s=change(s,'        Move m;','''        std::string traceName;
        SearchResult savedSearch;
        const std::string rootFen=v.fen();
        Move m;''')
 s=change(s,'            const SearchResult r = S[side]->go(v, lim, quiet);','''            if(!cfg.traceDir.empty()){
                traceName="g"+std::to_string(gameSeed)+"_p"+std::to_string(ply)+".jqt";
                lim.tracePath=cfg.traceDir+"/"+traceName;lim.traceExtras=cfg.traceExtras;lim.traceMaxBytes=cfg.traceMaxBytes;
            }
            const SearchResult r = S[side]->go(v, lim, quiet);
            savedSearch=r;''')
 s=change(s,'        std::string err;','''        if(events){
            // Root inventory is the acting player's true observation. Only the
            // capturer's private event receives a captured dark identity.
            std::fprintf(events,"{\\"type\\":\\"ply\\",\\"ply\\":%d,\\"side\\":%d,\\"fen\\":\\"%s\\",\\"move\\":%u,\\"reveal\\":%d,\\"captured_identity_for_capturer\\":%d,\\"random\\":%s,\\"trace\\":\\"%s\\",\\"score\\":%d,\\"depth\\":%d,\\"nodes\\":%llu}\\n",ply,int(side),rootFen.c_str(),unsigned(base_move(m)),int(reveal),int(capId),ply<randomPlies?"true":"false",traceName.c_str(),int(savedSearch.score),savedSearch.depth,(unsigned long long)savedSearch.nodes);
        }
        std::string err;''')
 s=change(s,'            result = 0;\n            break;','            result = 0;\n            termination="apply_error";\n            break;')
 s=change(s,'    for (std::size_t i = first; i < recs.size(); ++i)', '''    if(events){
        std::fprintf(events,"{\\"type\\":\\"game_end\\",\\"result_red\\":%d,\\"reason\\":\\"%s\\",\\"valid_terminal\\":%s,\\"records\\":%llu,\\"final_red_fen\\":\\"%s\\",\\"final_black_fen\\":\\"%s\\"}\\n",result,termination.c_str(),(termination=="apply_error"||termination=="max_ply_truncation")?"false":"true",(unsigned long long)(recs.size()-first),view[RED].fen().c_str(),view[BLACK].fen().c_str());
        if(std::fclose(events))throw std::runtime_error("game event write failure");
        std::string name=cfg.traceDir+"/game_"+std::to_string(gameSeed)+".jsonl";
        std::filesystem::rename(std::filesystem::u8path(name+".partial"),std::filesystem::u8path(name));
    }
    for (std::size_t i = first; i < recs.size(); ++i)''')
 s=s.replace('std::quoted(cfg.traceDir)','std::quoted(cfg.traceDir, char(34), char(0))')
 (SRC/'selfplay.cpp').write_text(s,encoding='utf-8',newline='\n')


def build():
 compiler=shutil.which('g++');assert compiler
 files='tables position eval nnue_small hnnue threats search uci selfplay bitboard position_ref main'.split()
 flags=['-std=c++20','-O3','-DNDEBUG','-march=native','-pthread','-ffp-contract=off','-I',str(SRC)]
 if os.name=='nt':flags+=['-include',str(SRC/'wincompat.h')]
 commands=[]
 def one(name):
  command=[compiler,*flags,'-c',str(SRC/(name+'.cpp')),'-o',str(BUILD/(name+'.o'))]
  r=subprocess.run(command,capture_output=True,text=True,encoding='utf-8',errors='replace',creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
  return name,command,r
 with (HERE/'build.log').open('w',encoding='utf-8') as log,ThreadPoolExecutor(max_workers=4) as pool:
  for f in as_completed([pool.submit(one,n) for n in files]):
   n,c,r=f.result();commands.append(c);log.write(r.stdout+r.stderr);log.flush()
   if r.returncode:raise RuntimeError('compile '+n+': '+r.stderr[-3000:])
   print('BUILT',n,flush=True)
  exe=BUILD/('abj-trace.exe' if os.name=='nt' else 'abj-trace')
  command=[compiler,'-pthread',*(['-static'] if os.name=='nt' else []),*[str(BUILD/(n+'.o')) for n in files],'-o',str(exe)]
  r=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0));assert r.returncode==0
  commands.append(command)
 save(HERE/'build_commands.json',commands)
 save(HERE/'build.json',dict(executable=str(exe),executable_sha256=sha(exe),source_identity=json.loads((HERE/'source_identity.json').read_text())['source_identity'],sources={p.name:sha(p) for p in SRC.iterdir() if p.is_file()},training=False))
 print('LINKED',exe,flush=True)

if __name__=='__main__':
 prepare();build()
