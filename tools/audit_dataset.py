"""Verify self-play bytes, legal supports, terminal labels and optional replay."""
import argparse,sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from learning.records import catalog,load_game,replay
from learning.common import save
from runtime.engine import EngineProcess
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',type=Path,required=True);p.add_argument('--replay',action='store_true');a=p.parse_args()
    data=catalog(a.data);count=0
    if a.replay:
        engine=EngineProcess('cpu',referee=True)
        try:
            engine.start()
            for row in data['games']:replay(load_game(a.data/row['path']),engine);count+=1
        finally:engine.close()
    result=dict(status='PASS',games=len(data['games']),rows=data['rows'],replayed_games=count,
        train_games=sum(r['split']=='train' for r in data['games']),validation_games=sum(r['split']=='validation' for r in data['games']))
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
