"""Portable controller/native sink/final dataset/model integration, <=2 games."""
from pathlib import Path
import hashlib,json,subprocess,sys,tarfile,time
from trace_data import HERE,ROOT,read,save,sha

def run(script,*args):
 loader="import runpy,sys;from pathlib import Path;p=Path(sys.argv.pop(1));sys.path.insert(0,str(p.parent));sys.argv[0]=str(p);runpy.run_path(str(p),run_name='__main__')"
 result=subprocess.run([sys.executable,'-X','utf8','-I','-c',loader,str(script),*map(str,args)],cwd=script.parent,
  stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',timeout=60)
 if result.returncode:raise RuntimeError(result.stdout[-4000:])
 return result.stdout

def main():
 package=read(HERE/'release/package.json');archive=Path(package['path']);assert sha(archive)==package['sha256']
 folder=HERE/'release/abj_native_compact_cloud32_h128_20261201';code=folder/'maintenance/20261201_abj_native_compact'
 with tarfile.open(archive,'r:gz') as f:
  for m in f.getmembers():assert not Path(m.name).is_absolute() and '..' not in Path(m.name).parts and not m.issym() and not m.islnk()
  for name,h in read(code/'bundle.json')['files'].items():
   assert sha(folder/name)==h and hashlib.sha256(f.extractfile(folder.name+'/'+name).read()).hexdigest()==h
 output=HERE/'portable_checks';output.mkdir(exist_ok=True);workflow=output/'workflow'
 if not (workflow/'status.json').exists():
  text=run(code/'control.py','start','--out',workflow,'--workers','2','--nodes','512','--hash-mb','128','--shard-games','2',
    '--max-ply','6','--games','2','--reserve-gib','0')
  (output/'start.log').write_text(text,encoding='utf-8')
 for _ in range(150):
  if (workflow/'status.json').exists() and read(workflow/'status.json')['status'] in ['COMPLETE','FAILED']:break
  time.sleep(.1)
 state=read(workflow/'status.json');assert state['status']=='COMPLETE' and state['completed_games']==2
 run(code/'control.py','verify','--out',workflow)
 dm=workflow/'shards/shard_0000000/dataset/manifest.json';m=read(dm)
 assert m['schema']=='abj_teacher_dataset_tactics_v3' and m['see_labels'] and m['dark_threat_labels'] and m['storage']=='compact'
 checkpoint=ROOT/'maintenance/20261128_epoch06_sp01_download/downloads/abj_epoch06_sp_epoch01.pt'
 program='''import io,json,sys,torch
sys.path.insert(0,sys.argv[1])
from training import TeacherDataset,extended_teacher_loss
from model import load_extended_checkpoint
torch.set_num_threads(2)
dataset=TeacherDataset(sys.argv[2]);model=load_extended_checkpoint(sys.argv[3],'cpu').eval()
b=dataset.batch(list(range(min(4,int(dataset.offsets[-1])))),mirror=True,seed=43)
with torch.no_grad():
 out=model(b['board'],b['globals']);loss,parts,metrics=extended_teacher_loss(out,b);v,p=model.base(b['board'],b['globals'])
assert torch.equal(out['value'],v) and torch.equal(out['policy'],p) and torch.isfinite(loss)
buffer=io.BytesIO();torch.save(model.training_checkpoint({}),buffer);buffer.seek(0);resume=load_extended_checkpoint(buffer)
assert all(torch.equal(v,resume.state_dict()[k]) for k,v in model.state_dict().items())
print(json.dumps(dict(status='PASS',metrics=metrics,checkpoint_resume=True,optimizer_steps=0)))
'''
 p=subprocess.run([sys.executable,'-X','utf8','-I','-c',program,str(code),str(dm),str(checkpoint)],cwd=folder,
  stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',timeout=45)
 if p.returncode:raise RuntimeError(p.stdout)
 (output/'model.log').write_text(p.stdout,encoding='utf-8')
 result=dict(status='PASS',platform='Windows',isolated_imports=True,workers=2,hash_mb=128,
  native_compact_collection_and_parallel_finalization=True,controller_receipt_verify=True,
  original_NBT3_model_PV_and_all_losses=True,V3_checkpoint_resume=True,
  training_rows=m['rows'],archive_sha256=package['sha256'],optimizer_steps=0,linux_execution_verified=False)
 save(HERE/'release/portable_verification.json',result);print(result)

if __name__=='__main__':main()
