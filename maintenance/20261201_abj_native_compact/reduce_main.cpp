#include "reducer.h"
#include <fstream>
#include <iostream>
#include <chrono>
#if defined(_WIN32)
#include <fcntl.h>
#include <io.h>
#endif
int main(int argc,char** argv){
 try{
  auto start=std::chrono::steady_clock::now();std::ios::sync_with_stdio(false);std::cin.tie(nullptr);
  if(argc!=3)throw std::runtime_error("usage: reduce_trace context.json output.json < root.jqt");
#if defined(_WIN32)
  _setmode(_fileno(stdin),_O_BINARY);
#endif
  std::ifstream f(argv[1]);compact::J j;f>>j;compact::Reducer reducer(j.at("root_no_progress"),j.at("root_views"),j.value("max_internal",64));
  char magic[8];std::cin.read(magic,8);compact::require(std::cin.gcount()==8&&std::string(magic,8)=="JQTRC001","Trace magic");
  compact::Event e;std::vector<char> data;
  while(std::cin.read((char*)&e,sizeof e)){
   compact::require(e.size<16*1024*1024,"Payload too large");data.resize(e.size);if(e.size){std::cin.read(data.data(),e.size);compact::require(bool(std::cin),"Truncated payload");}reducer.consume(e,data.data());
  }
  compact::require(std::cin.eof()&&std::cin.gcount()==0,"Truncated event");
  auto replay=std::chrono::steady_clock::now();auto output=reducer.output();auto reduced=std::chrono::steady_clock::now();std::ofstream out(argv[2],std::ios::binary);out<<output.dump();if(!out)throw std::runtime_error("Cannot write compact reduction");
  std::cerr<<"replay_seconds="<<std::chrono::duration<double>(replay-start).count()<<" reduction_seconds="<<std::chrono::duration<double>(reduced-replay).count()<<"\n";
 }catch(const std::exception& e){std::cerr<<"compact_error="<<e.what()<<"\n";return 1;}
}
