"""Build the self-contained native target using the current Python ORT runtime."""
import argparse,hashlib,json,os,shutil,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser();p.add_argument('--jobs',type=int,default=4);a=p.parse_args()
    if not 1<=a.jobs<=4:p.error('jobs must be 1..4')
    import onnxruntime
    cmake=shutil.which('cmake')
    if not cmake and os.name=='nt':
        candidates=list(Path(os.environ.get('ProgramFiles','C:/Program Files')).glob('Microsoft Visual Studio/2022/*/Common7/IDE/CommonExtensions/Microsoft/CMake/CMake/bin/cmake.exe'))
        cmake=str(candidates[0]) if candidates else None
    if not cmake:raise RuntimeError('Install CMake >=3.20 and a C++20 compiler (Windows: Visual Studio C++ Build Tools; Linux: g++).')
    build=ROOT/'build/native'
    subprocess.run([cmake,'-S',str(ROOT),'-B',str(build),f'-DPython3_EXECUTABLE={sys.executable}','-DCMAKE_BUILD_TYPE=Release'],check=True)
    subprocess.run([cmake,'--build',str(build),'--config','Release','--parallel',str(a.jobs)],check=True)
    name='jieqi_engine.exe' if os.name=='nt' else 'jieqi_engine'
    exe=next((p for p in [build/'Release'/name,build/name] if p.exists()),None)
    if not exe:raise RuntimeError('Built engine not found')
    target=ROOT/'bin'/('windows-x64' if os.name=='nt' else 'linux-x64')/name
    target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(exe,target)
    sources={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'native').rglob('*') if p.is_file()}
    record=dict(executable=target.relative_to(ROOT).as_posix(),sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
                onnxruntime=onnxruntime.__version__,sources=sources,source_contract='portable editor engine, SP1 input/output; not byte-identical historical jqe binary')
    (target.parent/'build.json').write_text(json.dumps(record,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in record.items() if k!='sources'},indent=2))
if __name__=='__main__':main()
