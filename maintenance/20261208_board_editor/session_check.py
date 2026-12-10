"""Exercise custom-root play, replay, analysis and rollback in isolated local saves."""
import importlib.util,json,time,hashlib
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
spec=importlib.util.spec_from_file_location('editor_ui',ROOT/'ui/jieqi_ui.py');ui=importlib.util.module_from_spec(spec);spec.loader.exec_module(ui)
ui.UI=HERE/'test_sessions';ui.UI.mkdir(exist_ok=True)
def cells(pieces):
    b=['.']*90
    for square,p in pieces.items():b[(9-int(square[1]))*9+ord(square[0])-97]=p
    return ''.join(b)
def main():
    g=ui.GameSession();checks={};evidence={}
    full=cells(dict(e0='K',e9='k',e4='P',a0='R',a9='r'))
    mixed=cells(dict(e0='K',e9='k',e4='P',b2='X',h2='X',b7='x',h7='x'))
    try:
        g._setup(dict(cells=full,side='black',human='black',pools=dict(red=[0]*6,black=[0]*6),mode='analysis'))
        assert g.side=='black' and g.cursor==0 and g.base_side=='black';initial=g.fen
        g._move(dict(move=g.legal[0]));assert g.side=='red' and g.cursor==1
        g._replay(0);assert g.fen==initial and g.side=='black';checks['revealed_black_root_and_replay']=True
        g._mode(dict(mode='play'));g._move(dict(move=g.legal[0]));assert g.cursor==2 and g.side=='black'
        g._undo({});assert g.cursor==0 and g.side=='black' and g.fen==initial;checks['black_custom_base_play_undo']=True
        g._setup(dict(cells=mixed,side='red',human='red',pools=dict(red=[1,0,1,0,0,0],black=[0,1,0,0,0,1]),mode='analysis'))
        initial=g.fen;g._move(dict(move='b2b3'));revealed=g.records[0]['reveal'];g._replay(0);g._move(dict(move='b2b3'));assert g.records[0]['reveal']==revealed
        checks['custom_hidden_reveal_repeat_after_undo']=True
        before=g.fen;g.submit('analyze',{});updates=[];started=time.monotonic()
        while time.monotonic()-started<2:
            s=g.state()
            if s['analysis']:updates.append(s['analysis']['simulations'])
            time.sleep(.1)
        g.stop_analysis()
        while g.state()['busy']:time.sleep(.05)
        s=g.state();assert not s['error'],s['error'];assert s['fen']==before and s['analysis']['side']=='black'
        assert len(set(updates))>=2 and updates==sorted(updates),updates
        checks['unlimited_custom_analysis_correct_actor_and_live_N']=True;evidence['analysis']=dict(seconds=s['analysis']['seconds'],simulations=s['analysis']['simulations'],updates=updates)
        g._save();same=g.fen;seed=g.seed;gameid=g.game_id;cursor=g.cursor;saved=g.setup
        g.engine.close();g.engine=None
        g._restore({});assert (g.fen,g.seed,g.game_id,g.cursor,g.setup)==(same,seed,gameid,cursor,saved)
        checks['custom_setup_save_restore']=True
        invalid=dict(cells=cells(dict(e0='K',e9='k')),side='red',human='red',pools=dict(red=[0]*6,black=[0]*6),mode='analysis')
        try:g._setup(invalid);raise AssertionError('accepted facing kings')
        except ValueError:pass
        assert g.fen==same and g.setup==saved and g.seed==seed;checks['rejected_setup_preserves_current_session']=True
        g._new(dict(human='red',mode='play'));assert g.setup is None and g.side=='red' and g.cursor==0
        g._move(dict(move='a3a4'));assert g.cursor==2 and g.side=='red';checks['normal_game_after_setup']=True
        assert 'seed' not in g.state() and len(g.state()['fen'].split())==2;checks['no_hidden_truth_in_browser_payload']=True
    finally:
        if g.analysis_running:g.stop_analysis()
        if g.engine:g.engine.close()
    for p,h in json.loads((HERE/'protected.json').read_text(encoding='utf-8')).items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h,p
    checks['594_protected_hashes']=True
    (HERE/'session_check.json').write_text(json.dumps(dict(state='PASS',checks=checks,evidence=evidence),ensure_ascii=False,indent=2),encoding='utf-8');print(checks,flush=True)
if __name__=='__main__':main()
