"""One serial CPU/GPU engineering smoke: new game, reply, undo, analysis, setup."""
from pathlib import Path
import argparse,json,os,sys,tempfile,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))

def main():
    p=argparse.ArgumentParser();p.add_argument('--device',choices=['cpu','cuda','tensorrt'],default='cpu');p.add_argument('--bundle',type=Path);a=p.parse_args()
    started=time.monotonic()
    with tempfile.TemporaryDirectory(prefix='jieqi-ui-smoke-') as td:
        os.environ['JIEQI_DATA_DIR']=td;os.environ['JIEQI_DEVICE']=a.device
        if a.bundle:os.environ['JIEQI_MODEL_BUNDLE']=str(a.bundle.resolve())
        else:os.environ.pop('JIEQI_MODEL_BUNDLE',None)
        from ui.jieqi_ui import app,SESSION
        client=app.test_client()
        def state():
            s=client.get('/api/state').get_json()
            assert 'seed' not in s and 'truth' not in s and 'true_pools' not in s
            return s
        def wait():
            deadline=time.monotonic()+(1000 if a.device=='tensorrt' else 90)
            while time.monotonic()<deadline:
                s=state()
                if not s['busy']:
                    if s['error']:raise RuntimeError(s['error'])
                    return s
                time.sleep(.05)
            raise TimeoutError('UI operation failed to finish')
        def post(path,body):
            r=client.post(path,json=body)
            if r.status_code!=202:raise RuntimeError(str(r.get_json()))
            return wait()
        try:
            assert client.get('/').status_code==200
            s=post('/api/new-game',dict(human='red',mode='play',movetime_ms=250))
            assert s['engine_ready'] and s['legal']
            if a.bundle:
                from runtime.engine import identity
                assert s['network_short']==identity(a.bundle)['id']
            else:assert s['network_short']=='ABJ6 → SP1'
            print(json.dumps(dict(stage='engine_ready',device=SESSION.engine.device,
                provider_evidence=[line for line in SESSION.engine.startup if 'cuda_ep=' in line or 'tensorrt_ep=' in line],
                startup_tail=SESSION.engine.startup[-6:])),flush=True)
            move=s['legal'][0]
            s=post('/api/move',dict(move=move))
            assert len(s['moves'])==2 and s['side']=='red'
            s=post('/api/undo',{})
            assert s['cursor']==0
            s=post('/api/mode',dict(mode='analysis'))
            r=client.post('/api/analyze',json={});assert r.status_code==202
            deadline=time.monotonic()+30
            while time.monotonic()<deadline:
                s=state()
                if s['analysis'] and s['analysis'].get('simulations',0)>0:break
                if s['error']:raise RuntimeError(s['error'])
                time.sleep(.05)
            assert s['analysis'] and s['analysis']['simulations']>0
            assert client.post('/api/stop-analysis',json={}).status_code==200
            s=wait();assert not s['analysis_running'] and s['analysis']['simulations']>0
            cells=['.']*90
            for square,piece in [('e0','K'),('e9','k'),('e5','P'),('a0','R'),('a9','r')]:
                cells[(9-int(square[1]))*9+ord(square[0])-97]=piece
            s=post('/api/setup',dict(cells=''.join(cells),side='red',human='red',mode='analysis',pools=dict(red=[0]*6,black=[0]*6)))
            assert s['setup'] and s['legal']
            bad=client.post('/api/setup',json=dict(cells='.'*90,side='red',human='red',mode='analysis',pools=dict(red=[0]*6,black=[0]*6)))
            assert bad.status_code==202
            deadline=time.monotonic()+20
            while state()['busy'] and time.monotonic()<deadline:time.sleep(.05)
            assert state()['error'] and state()['setup']==s['setup']
            print(json.dumps(dict(status='PASS',device=a.device,model='candidate' if a.bundle else 'SP1',
                checks=['new game','human move','network reply','undo','continuous analysis update/stop','custom setup','invalid setup preserves game','public state hides seed/truth'],
                seconds=round(time.monotonic()-started,2),training_updates=0,new_arena_games=0),indent=2))
        finally:
            if SESSION.engine:SESSION.engine.close()
if __name__=='__main__':main()
