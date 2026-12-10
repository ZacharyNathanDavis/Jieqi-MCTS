"""Inspect a run or request graceful stop of the current complete optimizer/game."""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from learning.common import output_path,read
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['status','stop','clear-stop']);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    folder=output_path(a.out)
    if not folder.is_dir():p.error('Run directory does not exist')
    paths=[folder]
    if (folder/'cycle.json').exists():paths.extend(folder/name for name in ['data','train','evaluation'] if (folder/name).is_dir())
    if a.action in ['stop','clear-stop']:
        for path in paths:
            if a.action=='stop':(path/'STOP').write_text('stop\n',encoding='ascii')
            else:(path/'STOP').unlink(missing_ok=True)
    print(json.dumps(dict(action=a.action,status={str(path.relative_to(folder)):(read(path/'status.json') if (path/'status.json').exists() else {}) for path in paths}),ensure_ascii=False,indent=2))
if __name__=='__main__':main()
