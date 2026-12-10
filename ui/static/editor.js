window.createBoardEditor = ({getState,getHuman,render,load,toast}) => {
  const $=s=>document.querySelector(s),types='RNCBAP',quota=[2,2,2,2,2,5];
  const glyphs={R:'车',N:'马',C:'炮',B:'相',A:'仕',K:'帅',P:'兵',X:'暗',r:'車',n:'馬',c:'砲',b:'象',a:'士',k:'将',p:'卒',x:'暗'};
  const opening='xxxxkxxxx/9/1x5x1/x1x1x1x1x/9/9/X1X1X1X1X/1X5X1/9/XXXXKXXXX';
  const parse=b=>b.split('/').flatMap(row=>[...row].flatMap(c=>/^[1-9]$/.test(c)?Array(Number(c)).fill(null):[c]));
  const square=i=>String.fromCharCode(97+i%9)+(9-Math.floor(i/9));
  const darkAllowed=(i,red)=>{const row=Math.floor(i/9),col=i%9;return row===(red?9:0)?col!==4:row===(red?7:2)?col===1||col===7:row===(red?6:3)&&col%2===0;};
  const draft={active:false,selected:null,tool:'move',side:'red',cells:parse(opening),pools:{red:[...quota],black:[...quota]},waiting:false};
  function boardFen(){const rows=[];for(let r=0;r<10;r++){let text='',empty=0;for(let c=0;c<9;c++){const p=draft.cells[r*9+c];if(!p){empty++;continue;}if(empty){text+=empty;empty=0;}text+=p;}if(empty)text+=empty;rows.push(text);}return rows.join('/');}
  Object.defineProperty(draft,'fen',{get:()=>boardFen()+(draft.side==='red'?' w':' b')});
  function guessStocks(){for(const color of ['red','black']){const red=color==='red',dark=draft.cells.filter(p=>p===(red?'X':'x')).length;draft.pools[color]=[...types].map((p,i)=>dark?Math.max(0,quota[i]-draft.cells.filter(c=>c===(red?p:p.toLowerCase())).length):0);}}
  function validate(){
    const errors=[];
    for(const color of ['red','black']){const red=color==='red',name=red?'红方':'黑方',king=red?'K':'k',dark=red?'X':'x';const count=draft.cells.filter(p=>p===king).length;if(count!==1)errors.push(name+'需要且只能有一个将帅');
      const ds=draft.cells.filter(p=>p===dark).length,sum=draft.pools[color].reduce((a,b)=>a+b,0);if(ds!==sum)errors.push(name+`库存 ${sum} 枚，盘上暗子 ${ds} 枚`);
      for(let i=0;i<6;i++){const shown=draft.cells.filter(p=>p===(red?types[i]:types[i].toLowerCase())).length;if(shown+draft.pools[color][i]>quota[i])errors.push(name+glyphs[red?types[i]:types[i].toLowerCase()]+'数量过多');}
      draft.cells.forEach((p,i)=>{if(p===dark&&!darkAllowed(i,red))errors.push(name+'暗子需放回初始格');if(p===king){const r=Math.floor(i/9),c=i%9;if(c<3||c>5||(red?(r<7):(r>2)))errors.push(name+'将帅需在本方九宫内');}});
    }
    return [...new Set(errors)];
  }
  function enter(){const s=getState();if(s.busy)return;draft.active=true;draft.waiting=false;draft.cells=parse((s.fen||opening).split(' ')[0]);draft.side=s.side||'red';draft.selected=null;draft.tool='move';$('#setup-human').value=getHuman();guessStocks();render();}
  function leave(){draft.active=false;draft.selected=null;draft.waiting=false;render();}
  function click(i){
    if(getState().busy||draft.waiting)return;
    if(draft.tool==='erase'){draft.cells[i]=null;draft.selected=null;}
    else if(draft.tool==='move'){if(draft.selected===null){if(draft.cells[i])draft.selected=i;}else if(draft.selected===i)draft.selected=null;else{draft.cells[i]=draft.cells[draft.selected];draft.cells[draft.selected]=null;draft.selected=null;}}
    else{if((draft.tool==='X'||draft.tool==='x')&&!darkAllowed(i,draft.tool==='X')){toast('暗子只能放在本方初始暗子格');return;}draft.cells[i]=draft.tool;draft.selected=null;}
    render();
  }
  function serializedFen(){const pool=['red','black'].map(color=>draft.pools[color].map((n,i)=>n?(color==='red'?types[i]:types[i].toLowerCase())+n:'').join('')).join('');return draft.fen+' '+(pool||'-')+' 0 1';}
  function importFen(){try{const tokens=$('#setup-fen').value.trim().split(/\s+/),rows=tokens[0].split('/');if(rows.length!==10||rows.some(r=>parse(r).length!==9)||!/^[1-9RNCBAKPXrncbakpx/]+$/.test(tokens[0]))throw Error('棋盘 FEN 必须是10行、每行9格');const next=parse(tokens[0]);const turn=tokens[1]==='w'||tokens[1]==='b'?tokens[1]:tokens[2];if(turn!=='w'&&turn!=='b')throw Error('FEN 需要指定 w（红走）或 b（黑走）');const pool=tokens[1]==='w'||tokens[1]==='b'?tokens[2]:tokens[1];let stock=null;if(pool&&pool!=='-'&&/^(?:[RNCBAPrncbap][0-5])+$/.test(pool)){stock={red:[0,0,0,0,0,0],black:[0,0,0,0,0,0]};for(const match of pool.matchAll(/([RNCBAPrncbap])([0-5])/g)){const red=match[1]===match[1].toUpperCase(),i=types.indexOf(match[1].toUpperCase());stock[red?'red':'black'][i]+=Number(match[2]);}}draft.cells=next;draft.side=turn==='w'?'red':'black';draft.selected=null;if(stock)draft.pools=stock;else guessStocks();render();toast('FEN 已载入摆棋盘，请核对后应用');}catch(e){toast(e.message);}}
  function apply(mode){const errors=validate();if(errors.length){toast(errors[0]);return;}draft.waiting=true;render();load('/api/setup',{cells:draft.cells.map(p=>p||'.').join(''),side:draft.side,pools:draft.pools,human:$('#setup-human').value,mode});}
  function onState(s){if(draft.waiting&&!s.busy){draft.waiting=false;if(!s.error){draft.active=false;draft.selected=null;}}}
  function update(){
    $('#editor-panel').hidden=!draft.active;$('#edit-mode').classList.toggle('active',draft.active);$('#edit-mode').setAttribute('aria-pressed',String(draft.active));$('#edit-mode').disabled=getState().busy;
    if(!draft.active)return;
    const busy=getState().busy||draft.waiting,errors=validate();
    document.querySelectorAll('[data-edit-tool]').forEach(b=>{b.classList.toggle('active',b.dataset.editTool===draft.tool);b.setAttribute('aria-pressed',String(b.dataset.editTool===draft.tool));b.disabled=busy;});
    document.querySelectorAll('[data-edit-side]').forEach(b=>{b.classList.toggle('active',b.dataset.editSide===draft.side);b.setAttribute('aria-pressed',String(b.dataset.editSide===draft.side));b.disabled=busy;});
    for(const color of ['red','black']){let count=draft.cells.filter(p=>p===(color==='red'?'X':'x')).length,sum=draft.pools[color].reduce((a,b)=>a+b,0);const total=$('#stock-total-'+color);total.textContent=`${sum} / ${count}`;total.classList.toggle('invalid',sum!==count);for(let i=0;i<6;i++){const input=$(`[data-stock-color="${color}"][data-stock-type="${i}"]`);if(document.activeElement!==input)input.value=draft.pools[color][i];input.disabled=busy;}}
    $('#setup-validation').textContent=errors.length?errors.join('；'):'棋子与库存数量检查通过';$('#setup-validation').classList.toggle('valid',!errors.length);
    $('#setup-analyze').disabled=busy||errors.length>0;$('#setup-play').disabled=busy||errors.length>0;
    $('#setup-human').disabled=busy;
    for(const id of ['clear-board','standard-board','guess-stock','import-setup-fen','copy-setup-fen','cancel-editor'])$('#'+id).disabled=busy;
    if(document.activeElement!==$('#setup-fen'))$('#setup-fen').value=serializedFen();
  }
  for(const color of ['red','black']){const red=color==='red',palette=$('#'+color+'-palette');for(const type of 'RNCBAKPX'){const p=red?type:type.toLowerCase(),b=document.createElement('button');b.dataset.editTool=p;b.className='palette-piece '+color+(type==='X'?' hidden':'');b.textContent=glyphs[p];b.title=(red?'红方':'黑方')+(type==='X'?'暗子':glyphs[p]);b.setAttribute('aria-label',b.title);palette.append(b);}}
  const stock=$('#stock-inputs');for(const color of ['red','black']){const row=document.createElement('div');row.className='stock-row';const name=document.createElement('span');name.textContent=color==='red'?'红':'黑';row.append(name);for(let i=0;i<6;i++){const label=document.createElement('label'),text=document.createElement('span'),input=document.createElement('input');text.textContent=glyphs[color==='red'?types[i]:types[i].toLowerCase()];input.type='number';input.min='0';input.max=quota[i];input.value=draft.pools[color][i];input.dataset.stockColor=color;input.dataset.stockType=i;input.setAttribute('aria-label',(color==='red'?'红方':'黑方')+text.textContent+'暗子库存');input.addEventListener('input',()=>{draft.pools[color][i]=Math.max(0,Math.min(quota[i],Math.floor(Number(input.value)||0)));update();});label.append(text,input);row.append(label);}const total=document.createElement('span');total.id='stock-total-'+color;total.className='stock-total';row.append(total);stock.append(row);}
  document.querySelectorAll('[data-edit-tool]').forEach(b=>b.addEventListener('click',()=>{draft.tool=b.dataset.editTool;draft.selected=null;render();}));document.querySelectorAll('[data-edit-side]').forEach(b=>b.addEventListener('click',()=>{draft.side=b.dataset.editSide;render();}));
  $('#edit-mode').addEventListener('click',()=>draft.active?leave():enter());$('#cancel-editor').addEventListener('click',leave);$('#clear-board').addEventListener('click',()=>{draft.cells=Array(90).fill(null);draft.selected=null;guessStocks();render();});$('#standard-board').addEventListener('click',()=>{draft.cells=parse(opening);draft.side='red';draft.selected=null;guessStocks();render();});$('#guess-stock').addEventListener('click',()=>{guessStocks();render();});$('#import-setup-fen').addEventListener('click',importFen);$('#copy-setup-fen').addEventListener('click',async()=>{const text=serializedFen();$('#setup-fen').value=text;try{await navigator.clipboard.writeText(text);toast('已复制 FEN');}catch(e){$('#setup-fen').select();toast('请复制已选中的 FEN');}});$('#setup-analyze').addEventListener('click',()=>apply('analysis'));$('#setup-play').addEventListener('click',()=>apply('play'));
  return Object.assign(draft,{click,update,onState,erase:i=>{draft.cells[i]=null;draft.selected=null;render();}});
};
