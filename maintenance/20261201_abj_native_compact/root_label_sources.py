"""Explicit V4 root labels from verified native decisions and actual games.

Native final best can use a partial next iteration; native score/depth are the
last completed root estimate. They are separately supervised, never combined
as if that score were an exact action-Q for the returned move.
"""
import copy,hashlib,math

SCHEMA='abj_root_labels_v4'
DATASET='abj_teacher_dataset_tactics_v4'
ROW='abj_branch_teacher_tactics_v4'
HEADER='abj_teacher_samples_tactics_v4'
INDEX='abj_teacher_dataset_index_v4'
OVERLAY='abj_root_label_overlay_v4'


def require(condition,message):
    if not condition:raise ValueError(message)


def geometry_action(move,side):
    a=move&127;b=(move>>7)&127
    require(0<=a<90 and 0<=b<90 and a!=b,'Invalid native decision coordinates')
    if side==0:a=(9-a//9)*9+a%9;b=(9-b//9)*9+b%9
    return a*90+b


def root_target(event,features_hex,trajectory_sha256):
    require(event['type']=='ply' and event['side'] in [0,1],'Invalid actual decision event')
    require(type(event['score']) is int and abs(event['score'])<=32001,'Nonfinite native root score')
    require(type(event['depth']) is int and event['depth']>=0,'Invalid completed depth')
    require(type(event['random']) is bool,'Random opening flag must be explicit')
    decision=not event['random'] and event['depth']>0
    finite=decision and abs(event['score'])<8000
    result=dict(schema=SCHEMA,policy_action=geometry_action(event['move'],event['side']),policy_mask=decision,
        policy_source='native_returned_decision_in_actual_trajectory',
        score=event['score'],teacher_value_mask=finite,completed_depth=event['depth'],
        value_source='native_last_completed_root_score',
        excluded_score_reason=None if finite else 'random_or_no_completed_search' if not decision else 'large_score_excluded_without_finite_fallback',
        decision_and_score_not_an_action_q_pair=True,side=event['side'],actual_ply=event['ply'],nodes=event['nodes'],
        observation_sha256=hashlib.sha256(bytes.fromhex(features_hex)).hexdigest(),
        actual_trajectory_sha256=trajectory_sha256,proof_verified=False)
    return result


def short_targets(events,result_red,valid_terminal):
    """Same-actor lambda returns; skip missing teacher terms, preserve suffix.

G_i=(1-lambda)*v_(i+2)+lambda*G_(i+2) for a finite teacher term.
When that term is excluded, carry G_(i+2) without inventing v=0 or using the
hidden outcome of an internal branch. Truncated games have unknown tail and
remain masked. Terminal-only targets are explicitly identified in metadata.
"""
    require(result_red in [-1,0,1] and type(valid_terminal) is bool,'Invalid final outcome')
    n=len(events);values=[[0.,0.] for _ in events];masks=[[False,False] for _ in events]
    support=[[0,0] for _ in events];terminal_weight=[[0.,0.] for _ in events]
    for j,lam in enumerate([.5,.875]):
        for i in range(n-1,-1,-1):
            require(events[i]['ply']==i and events[i]['side']==i%2,'Gapped or inconsistent actual side sequence')
            z=.5 if result_red==0 else float(result_red==(1 if events[i]['side']==0 else -1))
            if i+2>=n:
                if valid_terminal:values[i][j]=z;masks[i][j]=True;terminal_weight[i][j]=1.
            elif masks[i+2][j]:
                event=events[i+2];finite=not event['random'] and event['depth']>0 and abs(event['score'])<8000
                if finite:
                    p=1/(1+math.exp(-event['score']/430.))
                    values[i][j]=(1-lam)*p+lam*values[i+2][j]
                    support[i][j]=support[i+2][j]+1;terminal_weight[i][j]=lam*terminal_weight[i+2][j]
                else:
                    values[i][j]=values[i+2][j];support[i][j]=support[i+2][j];terminal_weight[i][j]=terminal_weight[i+2][j]
                masks[i][j]=True
    return values,masks,[dict(schema='abj_short_returns_v4',missing_term='carry_same_actor_suffix',
        finite_future_teacher_terms=support[i],terminal_weight=terminal_weight[i],terminal_only=[masks[i][j] and support[i][j]==0 for j in range(2)]) for i in range(n)]


def apply_root(row,target,short_value,short_mask,short_source):
    require(row['sample_kind']=='actual_root','Root target applied to an internal sample')
    require(target['observation_sha256']==row['observation_sha256'],'Root label observation differs')
    require(target['side']==row['side'] and target['actual_ply']==row['actual_ply'],'Root target actor/ply differs')
    require(target['policy_action']==row['played_action'],'Root policy differs from actual native decision')
    result=dict(row,schema=ROW,root_targets=copy.deepcopy(target),main_policy_approved=target['policy_mask'],
        main_policy_kind='native_returned_decision_v4',short_value=list(short_value),short_mask=list(short_mask),
        short_target_source=copy.deepcopy(short_source))
    validate_root(result);return result


def validate_root(row):
    t=row.get('root_targets');require(type(t) is dict and t.get('schema')==SCHEMA,'Missing V4 root source record')
    require(t['policy_source']=='native_returned_decision_in_actual_trajectory' and t['value_source']=='native_last_completed_root_score','Unknown root label source')
    require(t['observation_sha256']==row['observation_sha256'] and t['policy_action']==row['played_action'],'Root source binding differs')
    require(t['side']==row['side'] and t['actual_ply']==row['actual_ply'],'Root source scope differs')
    require(type(t['score']) is int and abs(t['score'])<=32001 and type(t['completed_depth']) is int and t['completed_depth']>=0,'Invalid native value source')
    require(type(t['policy_mask']) is bool and type(t['teacher_value_mask']) is bool,'Root masks must be explicit booleans')
    require(t['teacher_value_mask']==bool(t['policy_mask'] and abs(t['score'])<8000),'Unsafe/omitted root score not masked')
    require(not t['policy_mask'] or t['completed_depth']>0,'Fallback with no completed search cannot be a teacher policy')
    require(t['decision_and_score_not_an_action_q_pair'] is True and t['proof_verified'] is False,'Root estimate mislabeled as action proof')
    require(row['main_policy_approved']==t['policy_mask'],'Root policy mask differs')
    require(len(row['short_value'])==len(row['short_mask'])==2,'Short label shape differs')
    require(all(math.isfinite(x) and 0<=x<=1 for x in row['short_value']),'Invalid short value')
    require(all(not m or row['outcome_mask'] for m in row['short_mask']),'Unknown terminal tail used as actual outcome')
    require(row.get('short_target_source',{}).get('schema')=='abj_short_returns_v4','Short label source missing')


def apply_overlay(rows,overlay):
    require(overlay.get('schema')==OVERLAY,'Unknown root overlay version')
    result=[];seen=set()
    for row in rows:
        if row['sample_kind']=='actual_root':
            ply=row['actual_ply'];require(ply not in seen,'Repeated actual root');seen.add(ply)
            item=overlay['roots'][str(ply)]
            row=apply_root(row,item['target'],item['short_value'],item['short_mask'],item['short_source'])
        else:row=dict(row,schema=ROW)
        result.append(row)
    require(seen=={int(ply) for ply in overlay['roots']},'Missing or additional actual roots in overlay')
    return result
