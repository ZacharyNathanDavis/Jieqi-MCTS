"""Observer feature/target contracts and independent full-game replay audits."""
import gzip,hashlib,json,math
from pathlib import Path
import numpy as np
from learning.common import ROOT,read,sha,object_sha,fields

def action_id(move,side):
    if len(move)!=4 or move[0] not in 'abcdefghi' or move[2] not in 'abcdefghi' or move[1] not in '0123456789' or move[3] not in '0123456789':raise ValueError('Invalid move')
    a,b=int(move[1]),int(move[3])
    if side==0:a,b=9-a,9-b
    return (a*9+ord(move[0])-97)*90+b*9+ord(move[2])-97

def decode_features(value):
    raw=bytes.fromhex(value)
    if len(raw)!=260:raise ValueError('Expected 260-byte observer input')
    board=np.zeros((18,10,9),np.float32)
    board[:16]=np.unpackbits(np.frombuffer(raw[:180],np.uint8),bitorder='little').reshape(16,10,9)
    if np.any(board[:16].sum(0)>1):raise ValueError('Overlapping observer planes')
    board[16]=np.linspace(-1,1,10,dtype=np.float32)[:,None]
    board[17]=np.linspace(-1,1,9,dtype=np.float32)[None,:]
    globals_=np.frombuffer(raw[180:],dtype='<f4').copy()
    if not np.isfinite(globals_).all() or np.any(globals_<-1e-6) or np.any(globals_>1.00001):raise ValueError('Invalid observer globals')
    return board,globals_

def split(seed):return 'validation' if int(hashlib.sha256(str(seed).encode()).hexdigest(),16)%10==0 else 'train'

def load_game(path):
    with gzip.open(path,'rt',encoding='utf-8') as f:return json.load(f)

def validate_game(game):
    geometry=set(read(ROOT/'search/tools/jieqi_action_map2550.json')['compact_to_source90_target90'])
    if game.get('schema')!='jieqi_public_selfplay_game_v1' or game.get('result') not in (1,2,3):raise ValueError('Only terminal self-play games are training data')
    if game['plies']!=len(game['positions']) or game['plies']!=len(game['moves']) or not game['plies']:raise ValueError('Incomplete trajectory')
    for ply,(row,move) in enumerate(zip(game['positions'],game['moves'])):
        if row['ply']!=ply or row['side']!=ply%2:raise ValueError('Trajectory side/ply mismatch')
        decode_features(row['features_hex'])
        legal=row['legal_actions'];visits=row['visit_counts']
        if not legal or len(set(legal))!=len(legal) or len(legal)!=len(visits) or not set(legal)<=geometry:raise ValueError('Invalid legal policy support')
        if any(type(v)!=int or v<0 for v in visits) or sum(visits)!=row['simulations'] or sum(visits)<1:raise ValueError('Visit budget mismatch')
        if row['chosen_action']!=action_id(move,row['side']) or row['chosen_action'] not in legal or row['search_best_action'] not in legal:raise ValueError('Illegal chosen action')
        expected=.5 if game['result']==3 else float((game['result']==1)==(row['side']==0))
        if row['outcome']!=expected or not math.isfinite(row['root_value']) or not -1<=row['root_value']<=1:raise ValueError('Invalid actor-relative value target')
    return game

def catalog(folder,verify=True):
    folder=Path(folder).resolve();manifest=read(folder/'dataset.json')
    if manifest.get('schema')!='jieqi_public_selfplay_dataset_v1' or not manifest.get('complete'):raise ValueError('A complete audited self-play dataset is required')
    rows=manifest['games'];seen=set()
    if not rows:raise ValueError('Empty dataset')
    plan=read(folder/'plan.json')
    if manifest.get('plan_sha256')!=object_sha(plan):raise ValueError('Dataset plan identity mismatch')
    for row in rows:
        path=(folder/row['path']).resolve()
        if not path.is_relative_to(folder) or row['seed'] in seen or row['split']!=split(row['seed']):raise ValueError('Duplicate deal or invalid split/path')
        seen.add(row['seed'])
        if verify:
            if sha(path)!=row['sha256']:raise ValueError('Dataset file changed: '+row['path'])
            game=validate_game(load_game(path))
            if game['seed']!=row['seed'] or game['plies']!=row['rows']:raise ValueError('Dataset index mismatch')
            if game['plan_sha256']!=manifest['plan_sha256'] or game['network_sha256']!=manifest['network_sha256'] or game['rulespec_sha256']!=manifest['rulespec_sha256']:raise ValueError('Game provenance mismatch')
    if len(rows)!=plan['games']:raise ValueError('Complete dataset game count differs from plan')
    if manifest['rows']!=sum(r['rows'] for r in rows):raise ValueError('Dataset row count mismatch')
    return manifest

def replay(game,referee):
    """A second, network-free engine reconstructs every observation and verdict."""
    referee.command('jqsetup off','setup ')
    referee.command(f"jqseed {game['seed']}",'ok seed ')
    for ply,(row,move) in enumerate(zip(game['positions'],game['moves'])):
        obs=fields(referee.command('jqfeaturesv2','featuresv2 ')[-1])
        legal=fields(referee.command('jqlegal','legal ')[-1])
        actions=[action_id(m,row['side']) for m in legal['moves'].split(',') if m]
        if obs['hex']!=row['features_hex'] or set(actions)!=set(row['legal_actions']):raise ValueError(f'Replay observation/legality differs at ply {ply}')
        applied=referee.command('jqapply '+move,'apply ')[-1]
        if not applied.startswith('apply ok '):raise ValueError('Replay rejected a move')
        result=int(fields(applied)['res'])
        if (ply+1<len(game['moves']) and result) or (ply+1==len(game['moves']) and result!=game['result']):raise ValueError('Replay terminal verdict differs')
    return dict(plies=game['plies'],terminal_result=game['result'],observation_rows_checked=game['plies'])
