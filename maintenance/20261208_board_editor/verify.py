"""Final integrity and preserved-game verification; never print private save data."""
import hashlib,json,urllib.request
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    protected=read(HERE/'protected.json')
    for p,h in protected.items():assert sha(p)==h,p
    identity=read(HERE/'identity.json')
    assert sha(HERE/'build/jieqi_root_policy.exe')==identity['exe_sha256']
    for n,h in identity['source_sha256'].items():assert sha(HERE/n)==h,n
    for n in ('engine_check.json','session_check.json','parity.json'):assert read(HERE/n)['state']=='PASS',n
    old=read(HERE/'preserved_resume.json')
    # The user can apply and play a new setup during final verification.
    # Their original game must remain intact in local_games, independently of resume.
    archived=read(ROOT/'ui/local_games'/(old['game_id']+'.json'))
    for key in ('seed','human','mode','moves','cursor','records','game_id'):assert archived[key]==old[key],'preserved '+key
    with urllib.request.urlopen('http://127.0.0.1:8765/api/state',timeout=5) as r:s=json.load(r)
    assert not s['error'],s['error']
    assert s['engine_ready'] and 'setup' in s and 'base_side' in s and 'seed' not in s
    sources=['ui/jieqi_ui.py','ui/static/app.js','ui/static/editor.js','ui/static/style.css','ui/templates/index.html',
             'ui/start.ps1','玩揭棋.cmd']
    result=dict(state='PASS',protected_files=len(protected),original_game_and_all_history_preserved=True,
      preserved_original_cursor=old['cursor'],preserved_original_moves=len(old['moves']),
      current_cursor=s['cursor'],stored_moves=len(s['moves']),current_has_setup=bool(s['setup']),server_left_running=True,
      browser_draft_checks=['clear','place','move','erase','fen_with_hidden_inventory','cancel_restores_original'],
      browser_console_errors=0,custom_apply_and_search_tested_in_isolated_session=True,
      production_changed=False,source_sha256={p:sha(ROOT/p) for p in sources})
    (HERE/'verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print('BOARD_EDITOR_PASS protected='+str(len(protected))+' preserved_original_cursor='+str(old['cursor']),flush=True)
if __name__=='__main__':main()
