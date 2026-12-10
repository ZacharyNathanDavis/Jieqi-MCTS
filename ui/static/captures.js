// Reconstruct only public squares up to the viewed move. Private identities
// come exclusively from the existing human-visible capture record.
window.jieqiCapturedPieces = state => {
  const opening='xxxxkxxxx/9/1x5x1/x1x1x1x1x/9/9/X1X1X1X1X/1X5X1/9/XXXXKXXXX';
  const initial=state.setup?.cells;
  const board=initial?[...initial]:opening.split('/').flatMap(row=>[...row].flatMap(c=>/\d/.test(c)?Array(Number(c)).fill('.'):[c]));
  const index=sq=>(9-Number(sq[1]))*9+sq.charCodeAt(0)-97;
  const captures={red:{revealed:[],hidden:[]},black:{revealed:[],hidden:[]}};
  const records=(state.records||[]).slice(0,state.cursor||0);
  records.forEach((rec,ply)=>{
    if(!/^[a-i][0-9][a-i][0-9]$/.test(rec.move))return;
    const from=index(rec.move.slice(0,2)),to=index(rec.move.slice(2));
    const piece=board[from],victim=board[to];
    const side=rec.side||(ply%2===0?(state.base_side||'red'):(state.base_side==='black'?'red':'black'));
    if(victim&&victim!=='.'){
      const dark=victim==='X'||victim==='x';
      const known=typeof rec.captured==='string'&&/^[RNCBAKPrncbakp]$/.test(rec.captured);
      // Mask the opponent's dark captures even if a legacy record happens to
      // contain more information. Never infer identities from remaining stock.
      const shown=dark?(side===state.human&&known?rec.captured:victim):victim;
      captures[side][dark?'hidden':'revealed'].push(shown);
    }
    board[to]=rec.reveal||piece;board[from]='.';
  });
  return captures;
};
