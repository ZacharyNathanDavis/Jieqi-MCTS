"""Explicitly run a small real learning cycle and verify its candidate in the UI."""
import argparse,json,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from learning.common import output_path,save,read
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu');a=p.parse_args();out=output_path(a.out)
    if out.exists():raise ValueError('Verification output must be new')
    out.mkdir(parents=True);records=[]
    commands=[['-m','unittest','discover','-s','tests'],
        ['tools/learning_cycle.py','--out',str(out/'cycle'),'--device',a.device,'--train-device',a.device,
         '--games','6','--workers','2','--epochs','1','--pairs','1','--simulations','8','--seed','100','--batch-size','64','--microbatch','8'],
        ['tools/smoke_test.py','--device',a.device,'--bundle',str(out/'cycle/candidate/bundle.json')]]
    for index,command in enumerate(commands):
        started=time.monotonic()
        with (out/f'check_{index}.log').open('w',encoding='utf-8') as log:
            result=subprocess.run([sys.executable,*command],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        records.append(dict(command=command,exit_code=result.returncode,seconds=round(time.monotonic()-started,3)))
        print(json.dumps(records[-1]),flush=True)
        if result.returncode:raise RuntimeError('Verification failed; see '+str(out/f'check_{index}.log'))
    result=dict(status='PASS',checks=records,small_engineering_run=True,strength_claim=False,automatic_promotion=False)
    save(out/'validation.json',result)
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
