(() => {
  'use strict';
  const $=selector=>document.querySelector(selector),NS='http://www.w3.org/2000/svg';
  const glyphs={R:'车',N:'马',C:'炮',B:'相',A:'仕',K:'帅',P:'兵',r:'車',n:'馬',c:'砲',b:'象',a:'士',k:'将',p:'卒',X:'暗',x:'暗'};
  const opening='xxxxkxxxx/9/1x5x1/x1x1x1x1x/9/9/X1X1X1X1X/1X5X1/9/XXXXKXXXX w';
  let state={fen:'',legal:[],moves:[],records:[],cursor:0,human:'red',mode:'play',busy:false,revision:-1};
  let selected=null,candidate=null,flipped=false,pickedColor='red',pending=false,pollTimer=null,lastError='',editor=null;
  const cells=fen=>(fen||opening).split(' ')[0].split('/').flatMap(row=>[...row].flatMap(c=>/\d/.test(c)?Array(Number(c)).fill(null):[c]));
  const index=sq=>(9-Number(sq[1]))*9+sq.charCodeAt(0)-97;
  const square=i=>String.fromCharCode(97+i%9)+(9-Math.floor(i/9));
  const point=i=>({x:30+(flipped?8-i%9:i%9)*60,y:30+(flipped?9-Math.floor(i/9):Math.floor(i/9))*60});
  function node(tag,attrs={},text){const e=document.createElementNS(NS,tag);for(const[k,v]of Object.entries(attrs))e.setAttribute(k,String(v));if(text!==undefined)e.textContent=text;return e;}
  function add(tag,attrs,text,parent=$('#board')){const e=node(tag,attrs,text);parent.append(e);return e;}
  function toast(text){$('#toast').textContent=text;$('#toast').classList.add('show');clearTimeout(toast.timer);toast.timer=setTimeout(()=>$('#toast').classList.remove('show'),3500);}
  function drawBoard(){
    const svg=$('#board');svg.replaceChildren();const defs=add('defs');
    for(const[id,a,b]of[['piece-fill','#fff3cf','#e5cc93'],['hidden-fill','#68624e','#484e42']]){const g=add('radialGradient',{id,cx:'.38',cy:'.25',r:'.8'},undefined,defs);add('stop',{offset:'0%','stop-color':a},undefined,g);add('stop',{offset:'100%','stop-color':b},undefined,g);}
    const filter=add('filter',{id:'piece-shadow',x:'-30%',y:'-25%',width:'170%',height:'180%'},undefined,defs);add('feDropShadow',{dx:'0',dy:'2.2',stdDeviation:'1.4','flood-color':'#73562e','flood-opacity':'.27'},undefined,filter);
    const marker=add('marker',{id:'arrow-head',viewBox:'0 0 10 10',refX:'7.5',refY:'5',markerWidth:'3',markerHeight:'3',orient:'auto-start-reverse'},undefined,defs);add('path',{d:'M 0 0 L 9 5 L 0 10 z',fill:'#28664b'},undefined,marker);
    add('rect',{x:30,y:30,width:480,height:540,class:'board-outer'});
    for(let r=1;r<9;r++)add('path',{d:`M30 ${30+r*60}H510`,class:'board-line'});
    for(let c=1;c<8;c++)add('path',{d:`M${30+c*60} 30V270 M${30+c*60} 330V570`,class:'board-line'});
    for(const y of[30,450])add('path',{d:`M210 ${y}L330 ${y+120} M330 ${y}L210 ${y+120}`,class:'board-line'});
    add('text',{x:140,y:308,class:'river-text'},'楚 河');add('text',{x:351,y:308,class:'river-text'},'汉 界');
    for(let c=0;c<9;c++)add('text',{x:30+c*60,y:593,class:'board-coord'},String.fromCharCode(97+(flipped?8-c:c)));
    for(let r=0;r<10;r++)add('text',{x:12,y:34+r*60,class:'board-coord'},String(flipped?r:9-r));
    for(const[r,cs]of[[2,[1,7]],[7,[1,7]],[3,[0,2,4,6,8]],[6,[0,2,4,6,8]]])for(const c of cs){const p=point(r*9+c);for(const sx of[-1,1])for(const sy of[-1,1]){if((c===0&&sx===-1)||(c===8&&sx===1))continue;add('path',{d:`M${p.x+sx*7} ${p.y+sy*16}V${p.y+sy*7}H${p.x+sx*16}`,class:'board-line'});}}
    const last=!editor?.active&&state.cursor>0?state.moves[state.cursor-1]:null;
    if(last)for(const sq of[last.slice(0,2),last.slice(2)]){const p=point(index(sq));add('rect',{x:p.x-28,y:p.y-28,width:56,height:56,rx:4,class:'last-mark'});}
    const targets=editor?.active||selected===null?[]:state.legal.filter(m=>index(m.slice(0,2))===selected).map(m=>index(m.slice(2)));
    const position=editor?.active?editor.cells:cells(state.fen),selection=editor?.active?editor.selected:selected;
    position.forEach((piece,i)=>{const p=point(i);
      if(piece){const hidden=piece==='X'||piece==='x',red=piece===piece.toUpperCase();const g=add('g',{class:`piece-token ${red?'red':'black'}${hidden?' hidden':''}`,transform:`translate(${p.x},${p.y})`,'data-piece-square':square(i)});add('circle',{r:25.5,class:'piece-face'},undefined,g);add('circle',{r:21,class:'piece-inner'},undefined,g);add('text',{x:0,y:hidden?-1:0,class:'piece-glyph'},glyphs[piece],g);if(hidden)add('circle',{cx:0,cy:14,r:2.6,class:'owner-marker'},undefined,g);}
      if(i===selection)add('circle',{cx:p.x,cy:p.y,r:28,class:'selected-ring'});
      if(targets.includes(i))add('circle',{cx:p.x,cy:p.y,r:piece?27:7,class:piece?'target-ring':'target-dot'});
    });
    if(!editor?.active&&state.mode==='analysis'&&candidate&&state.analysis){const p=point(index(candidate.slice(0,2))),q=point(index(candidate.slice(2))),dx=q.x-p.x,dy=q.y-p.y,len=Math.hypot(dx,dy);add('line',{x1:p.x+dx/len*16,y1:p.y+dy/len*16,x2:q.x-dx/len*17,y2:q.y-dy/len*17,class:'analysis-arrow','marker-end':'url(#arrow-head)'});}
    // Last layer preserves click/touch targets over pieces, markers and arrows.
    position.forEach((piece,i)=>{const p=point(i),name=`${square(i)} ${piece?((piece===piece.toUpperCase()?'红':'黑')+glyphs[piece]):'空位'}`;const hit=add('rect',{x:p.x-29.8,y:p.y-29.8,width:59.6,height:59.6,rx:4,class:'square-hit',role:'button',tabindex:'0','aria-label':name,'data-square':square(i)});hit.addEventListener('click',()=>clickSquare(i));hit.addEventListener('keydown',e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();clickSquare(i);}});});
    $('#board-overlay').hidden=Boolean(state.fen)||Boolean(editor?.active);
  }
  function canMove(){return state.fen&&!pending&&!state.busy&&!state.result&&(state.mode==='analysis'||state.side===state.human);}
  function clickSquare(i){if(editor?.active){editor.click(i);return;}if(!canMove())return;const origin=state.legal.some(m=>index(m.slice(0,2))===i);if(selected!==null){const m=square(selected)+square(i);if(state.legal.includes(m)){selected=null;post('/api/move',{move:m});return;}}selected=origin&&selected!==i?i:null;drawBoard();}
  function moveName(move){const p=cells(state.fen)[index(move.slice(0,2))];return`${glyphs[p]||''} ${move.slice(0,2)} → ${move.slice(2)}`;}
  function renderAnalysis(){
    const a=state.analysis;$('#analysis-panel').hidden=state.mode!=='analysis'||Boolean(editor?.active);$('#analysis-empty').hidden=Boolean(a);$('#analysis-result').hidden=!a;$('#analysis-side').textContent=(state.side==='red'?'红方':'黑方')+'视角';
    $('#analyze').disabled=!state.fen||state.busy||pending||Boolean(state.result);$('#analyze').hidden=Boolean(state.analysis_running);$('#stop-analysis').hidden=!state.analysis_running;$('#stop-analysis').disabled=state.job==='正在停止分析';$('#play-candidate').disabled=!canMove()||!candidate;
    if(!a)return;const list=$('#candidates');list.replaceChildren();const max=Math.max(...a.candidates.map(c=>c.visits));
    for(const c of a.candidates.slice(0,10)){const b=document.createElement('button');b.className='candidate'+(candidate===c.move?' selected':'');b.dataset.move=c.move;b.setAttribute('aria-pressed',String(candidate===c.move));b.disabled=state.busy||pending;b.title=c.replies?.length?`最常见应手：${c.replies[0].move}（${c.replies[0].visits}次）`:'';const move=document.createElement('span');if(c.move===a.bestmove){const dot=document.createElement('i');dot.className='rec-dot';move.append(dot);}move.append(document.createTextNode(moveName(c.move)));const q=document.createElement('span');q.textContent=(c.q>=0?'+':'')+c.q.toFixed(3);const n=document.createElement('span');n.textContent=c.visits.toLocaleString();const bar=document.createElement('i');bar.className='candidate-bar';bar.style.width=(c.visits/max*100)+'%';b.append(move,q,n,bar);b.addEventListener('click',()=>{candidate=c.move;renderAnalysis();drawBoard();});list.append(b);}
  }
  function renderHistory(){
    const list=$('#move-list');list.replaceChildren();$('#history-empty').hidden=state.moves.length>0;$('#ply-count').textContent=state.moves.length+' 步';$('#history-nav').hidden=state.mode!=='analysis';$('#cursor-label').textContent=`${state.cursor} / ${state.moves.length}`;
    for(let i=0;i<state.records.length;i+=2){const n=document.createElement('span');n.className='move-number';n.textContent=(i/2+1)+'.';list.append(n);for(let j=i;j<i+2;j++){const rec=state.records[j];if(!rec){list.append(document.createElement('span'));continue;}const b=document.createElement('button');b.className='move-pill'+(j===state.cursor-1?' current':'')+(j>=state.cursor?' future':'');b.textContent=rec.label.split(' · ')[0];b.title=rec.label;b.disabled=state.mode!=='analysis'||state.busy||pending;b.addEventListener('click',()=>post('/api/seek',{cursor:j+1}));list.append(b);}}
    if(state.cursor===state.moves.length)list.scrollTop=list.scrollHeight;
    document.querySelectorAll('[data-seek]').forEach(b=>{const d=b.dataset.seek;b.disabled=state.busy||pending||!state.fen||(d==='start'||d==='prev'?state.cursor===0:state.cursor===state.moves.length);});
  }
  function renderCaptures(){
    const captured=window.jieqiCapturedPieces(state);
    for(const place of ['top','bottom']){
      const color=place==='top'?(flipped?'red':'black'):(flipped?'black':'red');
      const own=color===state.human,data=captured[color],tray=$('#'+place+'-captures');
      tray.hidden=!state.fen||Boolean(editor?.active);tray.replaceChildren();
      if(tray.hidden)continue;
      const name=own?'你已吃':'对方已吃',total=data.revealed.length+data.hidden.length;
      tray.setAttribute('aria-label',name+'，'+total+'枚');
      const title=document.createElement('div');title.className='capture-heading';
      const label=document.createElement('strong');label.textContent=name;
      const count=document.createElement('span');count.textContent=total+' 枚';title.append(label,count);tray.append(title);
      for(const [kind,text] of [['revealed','明子'],['hidden','暗子']]){
        const row=document.createElement('div');row.className='capture-row';row.dataset.captureKind=kind;
        const caption=document.createElement('span');caption.className='capture-kind';caption.textContent=text;row.append(caption);
        const pieces=document.createElement('div');pieces.className='captured-pieces';
        const grouped=new Map();for(const p of data[kind])grouped.set(p,(grouped.get(p)||0)+1);
        if(!grouped.size){const empty=document.createElement('span');empty.className='capture-empty';empty.textContent='—';pieces.append(empty);}
        for(const [p,n] of grouped){
          const unknown=p==='X'||p==='x',red=p===p.toUpperCase();
          const token=document.createElement('span');token.className='captured-token '+(red?'red':'black')+(unknown?' hidden':'');
          const description=unknown?'暗子（身份未知）':(red?'红':'黑')+glyphs[p]+(kind==='hidden'?'（吃暗子所得）':'');
          token.title=description+' × '+n;token.setAttribute('aria-label',description+'，'+n+'枚');token.dataset.piece=p;
          const glyph=document.createElement('span');glyph.className='captured-glyph';glyph.textContent=glyphs[p];token.append(glyph);
          if(n>1){const quantity=document.createElement('span');quantity.className='capture-quantity';quantity.textContent='×'+n;token.append(quantity);}
          pieces.append(token);
        }
        row.append(pieces);tray.append(row);
      }
    }
  }
  function render(){
    const busy=state.busy||pending,analysis=state.mode==='analysis',ready=state.engine_ready;
    document.querySelectorAll('.mode[data-mode]').forEach(b=>{const active=!editor?.active&&b.dataset.mode===state.mode;b.classList.toggle('active',active);b.setAttribute('aria-pressed',String(active));b.disabled=busy||Boolean(editor?.active);});
    $('#connection').textContent=busy?(state.job||'正在思考'):ready?'网络已连接':'本地对弈';$('.status-dot').className='status-dot'+(ready?' ready':'')+(busy?' busy':'');
    const result={1:'红方获胜',2:'黑方获胜',3:'本局和棋'}[state.result];
    $('#mode-caption').textContent=analysis?'局面分析':'人机对弈';$('#turn-label').textContent=busy?(state.job||'网络思考中'):result||(!state.fen?'棋盘已就绪':analysis?((state.side==='red'?'红方':'黑方')+'行棋'):state.side===state.human?'轮到你了':'轮到网络');
    $('#status-message').textContent=state.error||(state.analysis?.stop_reason==='memory'?'内存不足，已停止并保留分析结果。':!state.fen?'选好执棋方，就可以开始了。':busy?(state.analysis_running?'持续分析中，点击停止即可结束。':'正在用我们的网络计算，请稍候。'):result?'可以回到分析模式复盘，或重新开一局。':analysis?'试走、回看，看看网络怎样判断。':'点击己方棋子，再点击高亮落点。');$('.thinking-track').hidden=!busy;
    $('#round').textContent=state.fen?String(Math.floor(state.cursor/2)+1):'—';const last=state.analysis||state.last_engine;$('#think-time').textContent=last?last.seconds.toFixed(2)+' s':'—';$('#simulations').textContent=last?last.simulations.toLocaleString():'—';
    const shortNetwork=state.network_short||'ABJ6 → SP1';
    document.querySelector('.network-card strong').textContent=state.network||'NBT3 · 对砍 jqe 网络';
    document.querySelector('.network-card span').textContent=shortNetwork+' · Graph/Chance';
    const bottom=flipped?'black':'red',top=flipped?'red':'black',name=s=>s===state.human?'你':'我们的网络';$('#top-name').textContent=name(top);$('#bottom-name').textContent=name(bottom);$('#top-side').textContent=top==='red'?'红方':'黑方';$('#bottom-side').textContent=bottom==='red'?'红方':'黑方';$('#top-meta').textContent=top===state.human?'点选棋子，再点落点':shortNetwork+' · 1 秒思考';$('#bottom-meta').textContent=bottom===state.human?'点选棋子，再点落点':shortNetwork+' · 1 秒思考';
    $('#undo').disabled=busy||!state.cursor;$('#new-game').disabled=busy;$('#quick-start').disabled=busy;$('#new-game').textContent=busy&&!state.fen?'正在加载网络…':'开始新对局';document.querySelectorAll('.choice').forEach(b=>{b.classList.toggle('active',b.dataset.color===pickedColor);b.setAttribute('aria-pressed',String(b.dataset.color===pickedColor));b.disabled=busy;});renderAnalysis();renderHistory();
    $('.history-panel').hidden=Boolean(editor?.active);$('.new-game-panel').hidden=Boolean(editor?.active);
    if(editor?.active){$('#mode-caption').textContent='摆棋';$('#turn-label').textContent=busy?'应用局面中':'编辑棋盘';$('#status-message').textContent='选择棋子后放到棋盘，或选择移动与橡皮擦工具。';$('#undo').disabled=true;}
    editor?.update();renderCaptures();drawBoard();
  }
  function accept(data){
    if(data.revision<state.revision)return;const changed=data.cursor!==state.cursor||data.game_id!==state.game_id;const newAnalysis=data.analysis&&(!state.analysis||data.revision!==state.revision);
    if(changed){selected=null;candidate=null;}if(data.game_id!==state.game_id){flipped=data.human==='black';pickedColor=data.human;}state=data;editor?.onState(data);if(newAnalysis&&(!candidate||state.analysis_running))candidate=data.analysis.bestmove;if(!data.analysis)candidate=null;if(data.error&&data.error!==lastError)toast(data.error);lastError=data.error;render();clearTimeout(pollTimer);if(state.busy)pollTimer=setTimeout(refresh,280);
  }
  async function api(url,body){const r=await fetch(url,body===undefined?{cache:'no-store'}:{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});const d=await r.json();if(!r.ok)throw Error(d.error||'请求失败');return d;}
  async function refresh(){try{accept(await api('/api/state'));}catch(e){toast('连接暂时中断，请刷新页面。');}}
  async function post(url,body){if(pending||state.busy)return;pending=true;selected=null;render();try{const d=await api(url,body);pending=false;accept(d);}catch(e){pending=false;if(editor?.waiting)editor.onState({...state,busy:false,error:e.message});toast(e.message);render();}}
  function newGame(){post('/api/new-game',{human:pickedColor,mode:state.mode,movetime_ms:1000});}
  $('#new-game').addEventListener('click',()=>state.moves.length?$('#new-dialog').showModal():newGame());$('#cancel-new').addEventListener('click',()=>$('#new-dialog').close());$('#confirm-new').addEventListener('click',()=>{$('#new-dialog').close();newGame();});$('#quick-start').addEventListener('click',()=>{pickedColor='red';newGame();});
  document.querySelectorAll('.choice').forEach(b=>b.addEventListener('click',()=>{pickedColor=b.dataset.color;render();}));document.querySelectorAll('.mode[data-mode]').forEach(b=>b.addEventListener('click',()=>{if(b.dataset.mode!==state.mode)post('/api/mode',{mode:b.dataset.mode});}));$('#flip').addEventListener('click',()=>{flipped=!flipped;render();});$('#undo').addEventListener('click',()=>post('/api/undo',{}));$('#analyze').addEventListener('click',()=>post('/api/analyze',{}));$('#stop-analysis').addEventListener('click',async()=>{try{accept(await api('/api/stop-analysis',{}));}catch(e){toast(e.message);}});$('#play-candidate').addEventListener('click',()=>{if(candidate)post('/api/move',{move:candidate});});
  document.querySelectorAll('[data-seek]').forEach(b=>b.addEventListener('click',()=>{const d=b.dataset.seek;post('/api/seek',{cursor:d==='start'?0:d==='end'?state.moves.length:state.cursor+(d==='next'?1:-1)});}));
  document.addEventListener('keydown',e=>{if(editor?.active||e.target.matches('input,select,textarea')||state.mode!=='analysis'||state.busy||pending)return;if(e.key==='ArrowLeft'&&state.cursor>0){e.preventDefault();post('/api/seek',{cursor:state.cursor-1});}if(e.key==='ArrowRight'&&state.cursor<state.moves.length){e.preventDefault();post('/api/seek',{cursor:state.cursor+1});}if(e.key==='Escape'){selected=null;drawBoard();}});
  window.addEventListener('pagehide',()=>{if(state.analysis_running)navigator.sendBeacon('/api/stop-analysis','{}');});editor=window.createBoardEditor({getState:()=>state,getHuman:()=>pickedColor,render,load:post,toast});render();refresh();
})();
