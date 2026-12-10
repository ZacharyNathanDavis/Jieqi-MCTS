"""Search evidence -> typed auxiliary targets. No hidden-identity prediction."""
import math

def score_probability(score):
 return 1/(1+math.exp(-max(-10000,min(10000,float(score)))/430.))

def correction_targets(frame,history):
 """Signed deep-minus-static / deep-minus-earliest-completed-shallow deltas.

 All values are actor-relative in the same complete observer/path context.
 Neither a deep result nor a nominal EXACT status is a ground-truth proof.
 """
 value=score_probability(frame['score']);target=[0.,0.];mask=[False,False];evidence=[None,None]
 raw=[e for e in frame['evals'] if len(e)>=3 and e[2] in [0,1,2] and abs(e[0])<8000]
 if raw:
  static=raw[0][0];target[0]=value-score_probability(static);mask[0]=True
  evidence[0]=dict(kind='raw_static',score=static,deep_score=frame['score'])
 shallow=[f for f in history if not f['aborted'] and f['bound']==3 and f['actual_depth']<frame['actual_depth'] and abs(f['score'])<8000]
 if shallow:
  first=min(shallow,key=lambda f:(f['actual_depth'],f['id']))
  target[1]=value-score_probability(first['score']);mask[1]=True
  evidence[1]=dict(kind='completed_shallower',call=first['id'],depth=first['actual_depth'],score=first['score'],deep_score=frame['score'])
 return dict(target=target,mask=mask,evidence=evidence,unit='probability_delta_K430',deep_call=frame['id'],deep_depth=frame['actual_depth'])

def reveal_targets(events):
 """Fixed horizon: native complete depth-0 qsearch probes for each reveal.

 Individual conditions may be missing; the weighted-mean loss is enabled only
 when every positive-mass identity has an ordinary probe at this horizon.
 Native mixed-depth ChanceMix final value is intentionally a different field.
 """
 support={};probes={};mode=None
 for event in events:
  v=event['values']
  if event['kind']==40:
   if v[1] in support and support[v[1]]!=(v[2],v[3]):raise ValueError('Changed chance support within one call')
   support[v[1]]=(v[2],v[3])
  elif event['kind']==41:
   if mode is None and event.get('expected_score') is None and event.get('coefficients') is None:
    mode=dict(probe_depth=v[1],flags=v[4])
   # Probe rows have a double payload and stage=1. No other event can be
   # accepted as a condition value, regardless of its numeric flags.
   if v[3]==1 and event.get('expected_score') is not None and v[2]==0 and mode and not mode['flags']&2:
    e=float(event['expected_score'])
    if not math.isfinite(e) or not 0<=e<=1:raise ValueError('Nonfinite conditional probe utility')
    probes[v[1]]=e
 probability=[0.]*6;target=[0.]*6;mask=[False]*6
 if support:
  totals={total for _,total in support.values()}
  if len(totals)!=1:raise ValueError('Chance totals differ')
  total=next(iter(totals))
  if total<=0 or sum(count for count,_ in support.values())!=total:raise ValueError('Incomplete/malformed inventory support')
  for slot,(count,_) in support.items():
   if not 0<=slot<6 or count<=0:raise ValueError('Invalid chance slot/count')
   probability[slot]=count/total
   if slot in probes:
    u=2*probes[slot]-1
    if abs(u)<.999:target[slot]=u;mask[slot]=True
 complete=bool(support) and all(mask[s] for s in support)
 mean=sum(p*u for p,u in zip(probability,target)) if complete else 0.
 return dict(probability=probability,target=target,mask=mask,mean=mean,mean_mask=complete,
   coverage=sum(p for p,m in zip(probability,mask) if m),horizon='native_qsearch_depth0',
   identity_order=['R','N','B','A','C','P'],probability_source='observer_inventory_not_search_cost',
   utility='2*sigmoid(score/430)-1',confidence_calibrated=False)
