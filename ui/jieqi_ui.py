"""Local human play and observer-correct analysis using our epoch04 network.

One live engine, one serial job. Browser payloads never contain deal seeds,
true hidden boards, true pools, or another player's private capture identities.
"""
from __future__ import annotations
import atexit,copy,ctypes,hashlib,json,os,queue,re,secrets,subprocess,threading,time
from pathlib import Path
from flask import Flask,jsonify,render_template,request

ROOT=Path(__file__).resolve().parents[1]
UI=ROOT/'ui'
PRODUCTION=ROOT/'search/production_v2_20261114'
ENGINE=ROOT/'maintenance/20261208_board_editor/build/jieqi_root_policy.exe'
RULES=PRODUCTION/'rulespec.yaml'
RUNTIME_RECORD=ROOT/'maintenance/20261207_chance_fast_plan/FAST_RUNTIME.json'
MODEL_NAME='第 4 轮 · 我们的网络'
app=Flask(__name__,static_folder='static',template_folder='templates')
GLYPHS=dict(R='车',N='马',C='炮',B='相',A='仕',K='帅',P='兵',r='車',n='馬',c='砲',b='象',a='士',k='将',p='卒',X='暗',x='暗')
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def fields(line):return dict(re.findall(r'(\w+)=([^\s]+)',line))
def board(fen):return list(''.join('.'*int(c) if c.isdigit() else c for c in fen.split()[0].replace('/','')))
def sqindex(text):return (9-int(text[1]))*9+ord(text[0])-97
class MemoryStatus(ctypes.Structure):
    _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(n,ctypes.c_ulonglong) for n in ('total','available','page_total','page_available','virtual_total','virtual_available','extended')]
def memory_exhausted():
    if os.name!='nt':return False
    status=MemoryStatus();status.length=ctypes.sizeof(status)
    return bool(ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)) and status.available<1024**3)

class EngineProcess:
    def __init__(self):
        self.process=None;self.lines=queue.Queue();self.tail=[];self.startup=[]
        self.stop_file=Path('D:/JieqiUIRuntime')/f'analysis_{os.getpid()}.stop'
        self.stop_file.parent.mkdir(exist_ok=True)
    def start(self):
        runtime=json.loads(RUNTIME_RECORD.read_text(encoding='utf-8'))
        production=json.loads((ROOT/'PRODUCTION.json').read_text(encoding='utf-8'))
        stream=json.loads((ROOT/'maintenance/20261208_board_editor/identity.json').read_text(encoding='utf-8'))
        for path,digest in [(ENGINE,stream['exe_sha256']),(PRODUCTION/'jieqi_root_policy.exe',production['search_sha256']),(RULES,production['rulespec_sha256']),
            (runtime['model'],runtime['model_sha256']),(runtime['engine']['engine'],runtime['engine']['engine_sha256'])]:
            if sha(path)!=digest:raise RuntimeError('网络或引擎文件校验失败，请检查本地文件')
        env=os.environ.copy()
        for k in list(env):
            if k.startswith('JIEQI_'):env.pop(k)
        for k in runtime.get('remove_environment',[]):env.pop(k,None)
        env.update(runtime['environment'])
        env['JIEQI_UI_STOP_FILE']=str(self.stop_file)
        env['JIEQI_UI_CONTINUOUS']='0'
        env['PATH']=os.pathsep.join([str(PRODUCTION),r'D:\JieqiTensorRT_ort1202\runtime\tensorrt_libs',r'D:\cuda_dll',
            r'C:\Users\64907\anaconda3\envs\jieqi\Lib\site-packages\torch\lib',env.get('PATH','')])
        args=[str(ENGINE),'--model',runtime['model'],'--rulespec',str(RULES),'--network-v2','--graph-chance',
            '--worlds','1','--sims','10000','--movetime','1000','--graph-depth','16','--batch-rounds','32',
            '--graph-recursive-q','--no-graph-transposition-stop','--tensorrt-fixed-batch','32','--ort-io-binding',
            '--warmup-joint-batches','--graph-release-policy-logits','--graph-fast-q-cache','--graph-observer-policy',
            '--graph-arena','--graph-history-text-cache','--graph-reuse-leaf-material','--graph-feedback-pipeline']
        self.process=subprocess.Popen(args,cwd=ROOT,env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace',bufsize=1,
            creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        threading.Thread(target=self._read,daemon=True).start()
        self.startup=self.command('uci','uciok',120)+self.command('isready','readyok',120)
        if not any('tensorrt_ep=1' in x for x in self.startup):raise RuntimeError('GPU 推理未成功启用')
        self.command('jqcapabilities','capabilities')
    def _read(self):
        for raw in self.process.stdout:
            line=raw.rstrip('\r\n');self.tail.append(line);del self.tail[:-100];self.lines.put(line)
        self.lines.put(None)
    def command(self,command,prefix,timeout=30,on_line=None):
        if not self.process or self.process.poll() is not None:raise RuntimeError('引擎未就绪，请重新开局')
        self.process.stdin.write(command+'\n');self.process.stdin.flush();deadline=time.monotonic()+timeout if timeout is not None else float('inf');lines=[]
        while time.monotonic()<deadline:
            try:line=self.lines.get(timeout=min(.2,max(.001,deadline-time.monotonic())))
            except queue.Empty:continue
            if line is None:raise RuntimeError('引擎意外退出，请重新开局')
            if not line.startswith('uianalysis '):lines.append(line)
            if on_line:on_line(line)
            if line.startswith(prefix):return lines
        self.close();raise TimeoutError('引擎响应超时，请重新开局')
    def close(self):
        process=self.process
        if process and process.poll() is None:
            try:process.stdin.write('quit\n');process.stdin.flush();process.wait(timeout=4)
            except Exception:process.kill();process.wait(timeout=4)
        self.process=None

class GameSession:
    def __init__(self):
        self.state_lock=threading.RLock();self.engine=None;self.human='red';self.mode='play';self.seed=None
        self.moves=[];self.records=[];self.cursor=0;self.fen='';self.side='red';self.legal=[];self.result=0
        self.analysis=None;self.last_engine=None;self.movetime_ms=1000;self.busy=False;self.job='';self.error=''
        self.analysis_running=False;self.analysis_stop_reason=''
        self.setup=None;self.base_side='red'
        self.revision=0;self.game_id='';self.snapshot={};self._publish()
    def _publish(self):
        with self.state_lock:
            self.revision+=1;ready=bool(self.engine and self.engine.process and self.engine.process.poll() is None)
            self.snapshot=dict(human=self.human,mode=self.mode,fen=self.fen,side=self.side,legal=list(self.legal),
                moves=list(self.moves),records=copy.deepcopy(self.records),cursor=self.cursor,result=self.result,
                busy=self.busy,job=self.job,error=self.error,engine_ready=ready,analysis=copy.deepcopy(self.analysis),analysis_running=self.analysis_running,
                last_engine=copy.deepcopy(self.last_engine),movetime_ms=self.movetime_ms,revision=self.revision,
                network=MODEL_NAME,network_short='Epoch 04',game_id=self.game_id,setup=copy.deepcopy(self.setup),base_side=self.base_side,
                rules='暗子首步按原位走法，揭开后按真身走；5 次重复裁决，80 半回合无吃子判和')
    def state(self):
        with self.state_lock:return copy.deepcopy(self.snapshot)
    def submit(self,action,body):
        with self.state_lock:
            if self.busy:raise ValueError('正在思考，请稍候')
            if action=='analyze' and self.engine:
                self.engine.stop_file.unlink(missing_ok=True)
                self.analysis_running=True;self.analysis_stop_reason=''
            self.busy=True;self.job={'new':'准备棋局','move':'走子','analyze':'分析局面','undo':'悔棋','seek':'切换局面','mode':'切换模式','restore':'恢复棋局','setup':'应用摆棋局面'}[action]
            self.error='';self._publish()
            def work():
                try:getattr(self,'_'+action)(body)
                except Exception as exc:
                    self.error=str(exc)
                    (UI/'last_error.log').write_text(repr(exc)+'\n'+'\n'.join(self.engine.tail[-30:] if self.engine else []),encoding='utf-8')
                finally:self.busy=False;self.job='';self.analysis_running=False;self._publish()
            threading.Thread(target=work,daemon=True).start()
            return self.state()
    def _refresh(self):
        # Referee FEN carries exact pools internally. Serialize only public squares and turn.
        raw=self.engine.command('jieqifen public','fen ')[-1][4:].split()
        # Fully revealed setups have an empty inventory field in the engine FEN.
        turn=raw[1] if len(raw)>1 and raw[1] in ('w','b') else raw[2] if len(raw)>2 else ''
        if turn not in ('w','b'):raise RuntimeError('棋盘数据无效')
        self.fen=raw[0]+' '+turn;self.side='red' if turn=='w' else 'black'
        line=self.engine.command('jqlegal','legal ')[-1]
        self.legal=[x for x in line.split(' moves=',1)[1].split(',') if x] if ' moves=' in line else []
        self.result=int(self.engine.command('jqresult','result ')[-1].split()[1])
        if self.result:self.legal=[]
    def _save(self):
        if self.seed is None:return
        folder=UI/'local_games';folder.mkdir(exist_ok=True);path=folder/(self.game_id+'.json')
        data=dict(seed=self.seed,human=self.human,mode=self.mode,moves=self.moves,cursor=self.cursor,records=self.records,game_id=self.game_id,setup=self.setup,base_side=self.base_side,
            network=MODEL_NAME,model_sha256=json.loads(RUNTIME_RECORD.read_text(encoding='utf-8'))['model_sha256'])
        text=json.dumps(data,ensure_ascii=False,indent=2)
        temp=path.with_suffix('.tmp');temp.write_text(text,encoding='utf-8');os.replace(temp,path)
        temp=UI/'resume.tmp';temp.write_text(text,encoding='utf-8');os.replace(temp,UI/'resume.json')
    def _new(self,body):
        human=body.get('human','red');mode=body.get('mode','play')
        if human not in ('red','black') or mode not in ('play','analysis'):raise ValueError('请选择有效的执棋方与模式')
        if self.engine and (not self.engine.process or self.engine.process.poll() is not None):self.engine.close();self.engine=None
        if not self.engine:
            self.engine=EngineProcess()
            try:self.engine.start()
            except Exception:self.engine.close();self.engine=None;raise
        self.human,self.mode=human,mode;self.movetime_ms=max(250,min(10000,int(body.get('movetime_ms',1000))))
        self.setup=None;self.base_side='red';self.engine.command('jqsetup off','setup ')
        self.seed=secrets.randbits(63);self.game_id=time.strftime('%Y%m%d_%H%M%S_')+secrets.token_hex(3)
        self.moves,self.records,self.cursor=[],[],0;self.analysis,self.last_engine=None,None
        self.engine.command(f'jqseed {self.seed}','ok seed');self._refresh();self._publish()
        if self.mode=='play' and self.side!=self.human:self._computer_move()
        self._save()
    def _require_game(self):
        if not self.engine or not self.fen:raise ValueError('请先开始新对局')
    def _apply(self,move):
        if not re.fullmatch(r'[a-i][0-9][a-i][0-9]',move) or move not in self.legal:raise ValueError('这步棋不合法')
        old=board(self.fen);source,target=sqindex(move[:2]),sqindex(move[2:]);piece,captured,side=old[source],old[target],self.side
        if not self.engine.command('jqapply '+move,'apply ')[-1].startswith('apply ok'):raise ValueError('引擎拒绝了这步棋')
        self._refresh();revealed=board(self.fen)[target] if piece in 'Xx' else None
        private_capture=None
        if captured in 'Xx' and side==self.human:
            # Only the capturing human may learn a privately captured identity.
            # jqteacher uses that viewer's private ledger, never the truth FEN.
            history=self.engine.command('jqteacher '+self.human,'teacher ')[-1].split()[-1]
            suffix=history[4:]
            at=1 if piece in 'Xx' else 0
            if len(suffix)>at and suffix[at] in GLYPHS:private_capture=suffix[at]
        label=f'{GLYPHS.get(piece,piece)} {move[:2]} → {move[2:]}'
        if captured!='.':label+=' · 吃'+GLYPHS[private_capture or captured]
        if revealed:label+=' · 揭'+GLYPHS[revealed]
        self.moves=self.moves[:self.cursor]+[move]
        self.records=self.records[:self.cursor]+[dict(move=move,side=side,label=label,reveal=revealed,captured=None if captured=='.' else (private_capture or captured))]
        self.cursor+=1;self.analysis=None
    def _search(self,ms,continuous=False):
        self._require_game()
        if self.result:raise ValueError('本局已结束')
        ms=0 if continuous else max(250,min(10000,int(ms)))
        self.engine.command('jqanalysis '+('on' if continuous else 'off'),'analysisok ')
        self.engine.command(f'jqbudget {10000000 if continuous else 10000 if ms==1000 else 10000000} {ms}','budget ok')
        self.engine.command(f'jqsearchseed {secrets.randbits(63)}','ok searchseed')
        def update(line):
            if not line.startswith('uianalysis '):return
            data=json.loads(line[len('uianalysis '):]);roots=data['candidates']
            if not roots:return
            roots.sort(key=lambda r:(-r['visits'],-r['q']))
            data.update(bestmove=roots[0]['move'],side=self.side,cursor=self.cursor,network='Epoch 04',continuous=True,stop_reason=self.analysis_stop_reason)
            self.analysis=data;self._publish()
            if not self.analysis_stop_reason and memory_exhausted():
                self.analysis_stop_reason='memory';self.engine.stop_file.write_text('memory\n',encoding='ascii')
        started=time.monotonic();lines=self.engine.command('jqdecide','bestmove ',None if continuous else ms/1000+60,on_line=update if continuous else None);elapsed=time.monotonic()-started
        best=lines[-1].split()[1];roots=[];replies={}
        for line in lines:
            if line.startswith('rootstat '):
                d=fields(line);roots.append(dict(move=d['move'],visits=int(d['visits']),q=float(d['mean'])))
            elif line.startswith('rootreply '):
                d=fields(line);replies.setdefault(d['root'],[]).append(dict(move=d['move'],visits=int(d['samples'])))
        if best not in self.legal or not roots:raise RuntimeError('搜索没有返回合法候选')
        roots.sort(key=lambda r:(-r['visits'],-r['q']))
        for r in roots:r['replies']=replies.get(r['move'],[])
        timing=fields(next((x for x in lines if x.startswith('graphtiming ')),''))
        self.engine.command('jqanalysis off','analysisok ')
        return dict(bestmove=best,candidates=roots,simulations=sum(r['visits'] for r in roots),seconds=round(elapsed,3),
            side=self.side,cursor=self.cursor,network='Epoch 04',node_count=int(timing.get('node_creates',0)),continuous=continuous,stop_reason=self.analysis_stop_reason)
    def _computer_move(self):
        self.job='网络思考中';self._publish();result=self._search(self.movetime_ms);self._apply(result['bestmove'])
        self.last_engine=dict(move=result['bestmove'],seconds=result['seconds'],simulations=result['simulations']);self._publish()
    def _move(self,body):
        self._require_game()
        if self.result:raise ValueError('对局已结束，请重新开局或回到前面的局面')
        if self.mode=='play' and self.side!=self.human:raise ValueError('现在轮到网络走棋')
        self._apply(str(body.get('move','')));self._publish()
        if self.mode=='play' and not self.result:self._computer_move()
        self._save()
    def _analyze(self,body):
        self._require_game()
        if self.mode!='analysis':raise ValueError('请先切换到分析模式')
        self.job='持续分析中';self._publish()
        self.analysis=self._search(0,continuous=True);self._publish()
    def stop_analysis(self):
        with self.state_lock:
            if self.analysis_running and self.engine:
                self.analysis_stop_reason='manual';self.job='正在停止分析'
                self.engine.stop_file.write_text('stop\n',encoding='ascii');self._publish()
            return self.state()
    def _replay(self,cursor):
        if self.setup:self._load_setup(self.setup,self.seed)
        else:
            self.engine.command('jqsetup off','setup ')
            self.engine.command(f'jqseed {self.seed}','ok seed')
        for move in self.moves[:cursor]:
            if not self.engine.command('jqapply '+move,'apply ')[-1].startswith('apply ok'):raise RuntimeError('历史棋局重放失败')
        self.cursor=cursor;self._refresh();self.analysis=None;self.last_engine=None;self._save()
    def _seek(self,body):
        self._require_game()
        if self.mode!='analysis':raise ValueError('分析模式下可以回看任意一步')
        cursor=int(body.get('cursor',self.cursor))
        if not 0<=cursor<=len(self.moves):raise ValueError('无效步数')
        self._replay(cursor)
    def _undo(self,body):
        self._require_game();cursor=max(0,self.cursor-1)
        if self.mode=='play':
            while cursor>0 and (self.base_side if cursor%2==0 else ('black' if self.base_side=='red' else 'red'))!=self.human:cursor-=1
        self._replay(cursor)
        if self.mode=='play' and self.side!=self.human and not self.result:self._computer_move()
    def _mode(self,body):
        mode=body.get('mode')
        if mode not in ('play','analysis'):raise ValueError('未知模式')
        self.mode=mode;self.analysis=None
        if mode=='play' and self.fen:
            self._publish()
            if self.side!=self.human and not self.result:self._computer_move()
        self._save()

    def _load_setup(self,setup,seed):
        stocks=[''.join(str(n) for n in setup['pools'][k]) for k in ('red','black')]
        answer=self.engine.command(f'jqsetup {setup["cells"]} {setup["side"]} {stocks[0]} {stocks[1]} {seed}','setup ')[-1]
        if answer!='setup ok':
            errors=dict(board_or_turn='棋盘或行棋方无效',piece_character='棋子类型无效',dark_must_stay_at_start='暗子只能放在本方初始暗子格',king_outside_palace='将帅必须放在本方九宫内',one_king_each='红黑双方都需要且只能有一个将帅',piece_count_exceeds_set='明子加暗子库存超过一副棋的数量',pool_dark_count_mismatch='每方暗子库存总数必须等于盘上暗子数',facing_kings='将帅不能直接照面',nonmoving_king_in_check='非行棋方不能正在被将军，请调整局面或行棋方')
            code=answer.removeprefix('setup error ')
            raise ValueError(errors.get(code,'局面载入失败：'+code))
    def _setup(self,body):
        cells=body.get('cells','');side=body.get('side','red');pools=body.get('pools',{})
        human=body.get('human',self.human);mode=body.get('mode','analysis')
        if not isinstance(cells,str) or not re.fullmatch(r'[.RNCBAKPXrncbakpx]{90}',cells):raise ValueError('棋盘必须包含90个有效交叉点')
        if side not in ('red','black') or human not in ('red','black') or mode not in ('analysis','play'):raise ValueError('请选择行棋方与应用方式')
        if not isinstance(pools,dict):raise ValueError('请填写暗子库存')
        for color in ('red','black'):
            ns=pools.get(color)
            if not isinstance(ns,list) or len(ns)!=6 or any(type(n) is not int or not 0<=n<=5 for n in ns):raise ValueError('每方需填写六类暗子的库存数量')
        if not self.engine or not self.engine.process or self.engine.process.poll() is not None:
            self.engine=EngineProcess()
            try:self.engine.start()
            except Exception:self.engine.close();self.engine=None;raise
        setup=dict(cells=cells,side=side,pools=pools);seed=secrets.randbits(63)
        self._load_setup(setup,seed) # transactional in engine; failed validation preserves the old game.
        self.seed=seed;self.setup=setup;self.base_side=side;self.human=human;self.mode=mode
        self.game_id=time.strftime('%Y%m%d_%H%M%S_')+secrets.token_hex(3)
        self.moves,self.records,self.cursor=[],[],0;self.analysis,self.last_engine=None,None
        self._refresh();self._publish();self._save()
        if mode=='play' and self.side!=self.human and not self.result:self._computer_move();self._save()

    def _restore(self,body):
        saved=json.loads((UI/'resume.json').read_text(encoding='utf-8'))
        self.engine=EngineProcess()
        try:self.engine.start()
        except Exception:self.engine.close();self.engine=None;raise
        self.seed=int(saved['seed']);self.human=saved['human'];self.mode=saved['mode']
        self.setup=saved.get('setup');self.base_side=saved.get('base_side','red')
        self.moves=saved['moves'];self.records=saved['records'];self.game_id=saved['game_id']
        self._replay(saved['cursor'])

SESSION=GameSession()
atexit.register(lambda:SESSION.engine.close() if SESSION.engine else None)
@app.get('/')
def index():return render_template('index.html')
@app.get('/api/state')
def api_state():
    response=jsonify(SESSION.state());response.headers['Cache-Control']='no-store';return response
@app.post('/api/stop-analysis')
def api_stop_analysis():return jsonify(SESSION.stop_analysis())
def operation(action):
    try:
        body=request.get_json(silent=True) or {}
        if not isinstance(body,dict):raise ValueError('请求格式无效')
        return jsonify(SESSION.submit(action,body)),202
    except ValueError as exc:return jsonify(error=str(exc)),409
for path,action in [('new-game','new'),('move','move'),('analyze','analyze'),('undo','undo'),('seek','seek'),('mode','mode'),('setup','setup')]:
    app.add_url_rule('/api/'+path,'api_'+action,lambda name=action:operation(name),methods=['POST'])
if __name__=='__main__':
    if (UI/'resume.json').exists():SESSION.submit('restore',{})
    app.run(host='127.0.0.1',port=int(os.environ.get('JIEQI_UI_PORT','8765')),debug=False,threaded=True)
