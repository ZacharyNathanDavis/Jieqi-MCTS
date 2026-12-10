"""Patch only isolated event sink/selfplay IO; preserve search arithmetic."""
from pathlib import Path
import hashlib,json,shutil
HERE=Path(__file__).resolve().parent

def edit(s,a,b):
 if s.count(a)!=1:raise ValueError('Unexpected source anchor '+a[:100])
 return s.replace(a,b)

def main():
 source=HERE/'source'
 for name in ['reducer.h','sha256.h']:shutil.copyfile(HERE/name,source/name)
 (source/'vendor').mkdir(exist_ok=True);shutil.copyfile(HERE/'vendor/json.hpp',source/'vendor/json.hpp')
 path=source/'trace.h';s=path.read_text(encoding='utf-8')
 s=edit(s,'#include "position.h"','#include "position.h"\n#include "reducer.h"\n#include <fstream>\n#include <memory>')
 s=edit(s,'class Writer;','''// Per-game past information only, set before the root search. No deal access.
inline thread_local compact::J actual_views=nullptr;
inline thread_local int actual_progress=0;
inline thread_local bool retain_audit=false;
inline compact::State observed_state(const Position& p){compact::State s;for(int i=0;i<90;++i)s.board[i]=p.board[i];for(int a=0;a<2;++a)for(int k=0;k<6;++k)s.urn[a*6+k]=p.urn[a][k];s.side=p.stm;s.no_capture=p.noCapture;s.ply=p.gamePly;return s;}
inline void supply_actual_context(const Position& red,const Position& black,int progress,bool audit){actual_views=compact::J::array({observed_state(red).json(),observed_state(black).json()});actual_progress=progress;retain_audit=audit;}
class Writer;''')
 s=edit(s,' FILE* file=nullptr; std::string pending,final;',' FILE* file=nullptr; std::string pending,final,compactFinal;\n std::unique_ptr<compact::Reducer> reducer;')
 s=edit(s,'  final=path;pending=path+".partial";','''  const bool isCompact=path.size()>=4&&path.substr(path.size()-4)==".jqc";
  if(isCompact){
   if(actual_views.is_null())throw std::runtime_error("compact root requires actual observer ledgers");
   compactFinal=path;reducer=std::make_unique<compact::Reducer>(actual_progress,actual_views,64);
  }
  final=isCompact?path+".audit.jqt":path;pending=final+".partial";
  if(isCompact&&(std::filesystem::exists(std::filesystem::u8path(compactFinal))||std::filesystem::exists(std::filesystem::u8path(compactFinal+".partial"))))throw std::runtime_error("compact path already exists");''')
 s=edit(s,'  file=std::fopen(pending.c_str(),"wb");if(!file)throw std::runtime_error("cannot create trace");\n  std::setvbuf(file,buffer.data(),_IOFBF,buffer.size());', '  if(!isCompact||retain_audit){file=std::fopen(pending.c_str(),"wb");if(!file)throw std::runtime_error("cannot create trace");std::setvbuf(file,buffer.data(),_IOFBF,buffer.size());}')
 s=edit(s,'  if(std::fwrite(magic,1,8,file)!=8)', '  if(file&&std::fwrite(magic,1,8,file)!=8)')
 s=edit(s,'  }catch(...){current=nullptr;std::fclose(file);file=nullptr;throw;}', '  }catch(...){current=nullptr;if(file)std::fclose(file);file=nullptr;throw;}')
 s=edit(s,' bool enabled()const{return file!=nullptr;}', ' bool enabled()const{return file!=nullptr||bool(reducer);}')
 s=edit(s,'  if(!file)return;\n  if(bytes>', '  if(!enabled())return;\n  if(bytes>')
 s=edit(s,'  if(std::fwrite(&ev,1,sizeof ev,file)!=sizeof ev||(bytes&&std::fwrite(payload,1,bytes,file)!=bytes))', '  if(reducer)reducer->consume(*reinterpret_cast<const compact::Event*>(&ev),payload);\n  if(file&&(std::fwrite(&ev,1,sizeof ev,file)!=sizeof ev||(bytes&&std::fwrite(payload,1,bytes,file)!=bytes)))')
 s=edit(s,'  if(!file)return;\n  emit(SEARCH_END', '  if(!enabled())return;\n  emit(SEARCH_END')
 s=edit(s,'  bool ok=std::fflush(file)==0;int rc=std::fclose(file);file=nullptr;\n  if(!ok||rc)throw std::runtime_error("trace close failed; partial file rejected");\n  std::filesystem::rename(std::filesystem::u8path(pending),std::filesystem::u8path(final));', '''  if(file){bool ok=std::fflush(file)==0;int rc=std::fclose(file);file=nullptr;
   if(!ok||rc)throw std::runtime_error("trace close failed; partial file rejected");
   std::filesystem::rename(std::filesystem::u8path(pending),std::filesystem::u8path(final));}
  if(reducer){
   auto reduced=reducer->output();reduced["audit_trace_retained"]=retain_audit;
   std::string tmp=compactFinal+".partial";std::ofstream out(std::filesystem::u8path(tmp),std::ios::binary);out<<reduced.dump();out.close();
   if(!out)throw std::runtime_error("compact output failed; partial rejected");
   std::filesystem::rename(std::filesystem::u8path(tmp),std::filesystem::u8path(compactFinal));
  }''')
 path.write_text(s,encoding='utf-8',newline='\n')
 path=source/'selfplay.cpp';s=path.read_text(encoding='utf-8')
 s=edit(s,'#include "search.h"','#include "search.h"\n#include "trace.h"')
 s=edit(s,'    int traceExtras = 1;', '    int traceExtras = 1;\n    bool compact = false;\n    int auditPercent = 5;')
 s=edit(s,'    std::string termination="unknown";', '    std::string termination="unknown";\n    int noProgress=0;')
 s=edit(s,'traceName="g"+std::to_string(gameSeed)+"_p"+std::to_string(ply)+".jqt";', 'traceName="g"+std::to_string(gameSeed)+"_p"+std::to_string(ply)+(cfg.compact?".jqc":".jqt");\n                if(cfg.compact){const auto h=compact::sha256("abj-audit-v1:"+std::to_string(gameSeed)+":"+std::to_string(ply));int rem=0;for(char c:h)rem=(rem*16+(c<=\'9\'?c-\'0\':c-\'a\'+10))%100;trace::supply_actual_context(view[RED],view[BLACK],noProgress,rem<cfg.auditPercent);}')
 s=edit(s,'        std::string err;\n        if (!view[side].apply_observed', '        noProgress=(victim||reveal)?0:noProgress+1;\n        if(events&&std::fflush(events))throw std::runtime_error("game prefix flush failed");\n        std::string err;\n        if (!view[side].apply_observed')
 s=edit(s,'        else if (key == "traceextras") is >> cfg.traceExtras;', '        else if (key == "traceextras") is >> cfg.traceExtras;\n        else if (key == "compact") {int value;is>>value;cfg.compact=value!=0;}\n        else if (key == "auditpercent") is >> cfg.auditPercent;')
 s=edit(s,'    std::atomic<bool> affinityFailed{false};', '    if(cfg.auditPercent<0||cfg.auditPercent>100)throw std::runtime_error("invalid audit percent");\n    std::atomic<bool> affinityFailed{false};')
 path.write_text(s,encoding='utf-8',newline='\n')
 # Derive a new identity for this independent sink; preserve the original
 # source id solely for reading old fixtures, never mislabel the new binary.
 hashes={str(p.relative_to(source)).replace('\\','/'):hashlib.sha256(p.read_bytes()).hexdigest() for p in source.rglob('*') if p.is_file() and p.name!='trace_build_id.h'}
 identity=hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()
 (source/'trace_build_id.h').write_text('#pragma once\n#define ABJ_TRACE_SOURCE_ID "'+identity+'"\n',encoding='ascii')
 (HERE/'source_identity.json').write_text(json.dumps(dict(source_identity=identity),indent=2)+'\n',encoding='utf-8')
 print('Integrated native compact sink',identity)
if __name__=='__main__':main()
