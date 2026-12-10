"""Interactive native UCI shell using the published SP1 and selected provider."""
import argparse,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from runtime.engine import launch_config
def main():
    p=argparse.ArgumentParser();p.add_argument('--device',choices=['auto','cpu','cuda','tensorrt'],default='auto');p.add_argument('--bundle',type=Path);a,extra=p.parse_known_args()
    command,env,device=launch_config(a.device,bundle=a.bundle)
    print('Requested engine backend:',device,flush=True)
    raise SystemExit(subprocess.call(command+extra,cwd=ROOT,env=env))
if __name__=='__main__':main()
