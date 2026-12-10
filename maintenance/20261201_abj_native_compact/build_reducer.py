"""Compile standalone native reducer, independent of engine source."""
from pathlib import Path
import json,shutil,subprocess,os,hashlib
HERE=Path(__file__).resolve().parent
def main():
 exe=HERE/'build'/('reduce_trace.exe' if os.name=='nt' else 'reduce_trace');command=[shutil.which('g++'),'-std=c++20','-O3','-DNDEBUG','-DCOMPACT_PROFILE','-ffp-contract=off',*(['-static'] if os.name=='nt' else []),str(HERE/'reduce_main.cpp'),'-o',str(exe)]
 result=subprocess.run(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace')
 (HERE/'build/reducer_build.log').write_text(result.stdout,encoding='utf-8')
 if result.returncode:raise RuntimeError(result.stdout[-5000:])
 inputs={n:hashlib.sha256((HERE/n).read_bytes()).hexdigest() for n in ['reduce_main.cpp','reducer.h','sha256.h','vendor/json.hpp']}
 (HERE/'build/reducer_identity.json').write_text(json.dumps(dict(executable_sha256=hashlib.sha256(exe.read_bytes()).hexdigest(),sources=inputs,command=command),indent=2)+'\n',encoding='utf-8')
 print('BUILT',exe)
if __name__=='__main__':main()
