"""Serial engineering checks; no training, arena, or performance benchmark."""
import argparse,json,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def main():
    p=argparse.ArgumentParser();p.add_argument('--device',choices=['cpu','cuda','tensorrt'],default='cpu');p.add_argument('--runtime-only',action='store_true');a=p.parse_args()
    commands=[['tools/doctor.py','--device',a.device]]
    if not a.runtime_only:
        commands += [['tools/inspect_model.py','--device','cpu'],['tools/check_onnx.py'],
                     ['-m','unittest','discover','-s','search/tests','-p','test_nbt3_network.py']]
    commands += [['tools/smoke_test.py','--device',a.device]]
    records=[]
    for command in commands:
        before=time.monotonic();result=subprocess.run([sys.executable,*command],cwd=ROOT,capture_output=True,text=True,encoding='utf-8',errors='replace')
        print(result.stdout,flush=True)
        if result.stderr:print(result.stderr,file=sys.stderr,flush=True)
        records.append(dict(command=command,exit_code=result.returncode,seconds=round(time.monotonic()-before,3)))
        if result.returncode:raise SystemExit(result.returncode)
    print(json.dumps(dict(status='PASS',checks=records,new_arena_games=0,training_updates=0),indent=2))
if __name__=='__main__':main()
