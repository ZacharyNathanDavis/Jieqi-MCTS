"""Independent speed candidates: public route context and wider readouts."""
import copy,math,sys
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'maintenance/20261202_nbt3_readout'))
from model import ReadoutCandidate
from jieqi_nbt3_network import action_map,ARCHITECTURE as BASE

SCHEMA='jieqi_nbt3_route_readout_20261204_v1'
CONFIGS={
    'route':dict(action_width=16,action_hidden=32,route_width=16,value_queries=4,value_width=32),
    'route_wide':dict(action_width=32,action_hidden=64,route_width=16,value_queries=8,value_width=32),
}


def route_matrix(actions):
    """Only fixed movement geometry. No piece identities or hidden world data."""
    matrix=torch.zeros(90,len(actions));lengths=[];kinds=[]
    for i,action in enumerate(actions):
        source,target=divmod(action,90);sr,sc=divmod(source,9);tr,tc=divmod(target,9);dr,dc=tr-sr,tc-sc
        squares=[];kind='none'
        if dr==0 and dc:
            squares=[sr*9+c for c in range(min(sc,tc)+1,max(sc,tc))];kind='rank'
        elif dc==0 and dr:
            squares=[r*9+sc for r in range(min(sr,tr)+1,max(sr,tr))];kind='file'
        elif abs(dr)*abs(dc)==2:
            squares=[(sr+(1 if dr>0 else -1))*9+sc] if abs(dr)==2 else [sr*9+sc+(1 if dc>0 else -1)];kind='horse_leg'
        elif abs(dr)==2 and abs(dc)==2:
            squares=[(sr+dr//2)*9+sc+dc//2];kind='elephant_eye'
        for sq in squares:matrix[sq,i]=1/max(1,len(squares))
        lengths.append(len(squares));kinds.append(kind)
    return matrix,torch.tensor(lengths,dtype=torch.float32),kinds


class RouteAction(nn.Module):
    def __init__(self,config):
        super().__init__();self.config=copy.deepcopy(config);d=config['action_width'];h=config['action_hidden'];rd=config['route_width']
        self.source=nn.Linear(256,d,bias=False);self.target=nn.Linear(256,d,bias=False)
        self.source_hidden=nn.Linear(d,h,bias=False);self.target_hidden=nn.Linear(d,h,bias=False)
        self.product_hidden=nn.Linear(d,h,bias=False);self.context=nn.Linear(768,h)
        self.geometry_hidden=nn.Linear(8,h,bias=False);self.policy=nn.Linear(h,1);self.q=nn.Linear(h,1)
        self.route_projection=nn.Linear(256,rd,bias=False);self.route_hidden=nn.Linear(rd,h,bias=False)
        self.route_length=nn.Linear(1,h,bias=False)
        nn.init.zeros_(self.policy.weight);nn.init.zeros_(self.policy.bias)
        actions=torch.tensor(action_map(),dtype=torch.long);source=actions//90;target=actions%90
        dr=(target//9-source//9).float();dc=(target%9-source%9).float()
        geometry=torch.stack((dr/9,dc/8,dr.abs()/9,dc.abs()/8,(dr==0).float(),(dc==0).float(),
            ((dr.abs()*dc.abs())==2).float(),((dr.abs()==2)&(dc.abs()==2)).float()),-1)
        inverse=torch.zeros(8100,dtype=torch.long);inverse[actions]=torch.arange(2550)+1
        matrix,lengths,kinds=route_matrix(actions.tolist());self.route_kinds=kinds
        self.register_buffer('source_ids',source,persistent=False);self.register_buffer('target_ids',target,persistent=False)
        self.register_buffer('geometry',geometry,persistent=False);self.register_buffer('inverse',inverse,persistent=False)
        self.register_buffer('route_matrix',matrix,persistent=False);self.register_buffer('route_lengths',lengths[:,None]/8.,persistent=False)

    def hidden(self,x,pooled):
        source=self.source(x);target=self.target(x)
        additive=self.source_hidden(source).index_select(1,self.source_ids)+self.target_hidden(target).index_select(1,self.target_ids)
        product=source.index_select(1,self.source_ids)*target.index_select(1,self.target_ids)
        route=(self.route_projection(x).transpose(1,2)@self.route_matrix).transpose(1,2)
        return F.silu(additive+self.product_hidden(product)+self.context(pooled)[:,None]+
            self.geometry_hidden(self.geometry)[None]+self.route_hidden(route)+self.route_length(self.route_lengths)[None])

    def forward(self,x,pooled):return 2.*self.policy(self.hidden(x,pooled)).squeeze(-1).tanh()
    def full_residual(self,compact):return torch.cat((compact[:,:1]*0.,compact),1).index_select(1,self.inverse)


class QueryValue(nn.Module):
    def __init__(self,config):
        super().__init__();self.queries=config['value_queries'];self.width=config['value_width'];d=self.width;q=self.queries
        self.key=nn.Linear(256,d,bias=False);self.value=nn.Linear(256,d,bias=False)
        self.query=nn.Parameter(torch.empty(q,d));nn.init.normal_(self.query,std=.02)
        self.context=nn.Linear(256,q*d,bias=False);self.output=nn.Linear(q*d,1)
        nn.init.zeros_(self.output.weight);nn.init.zeros_(self.output.bias)

    def forward(self,x,g):
        query=self.query[None]+self.context(g).reshape(-1,self.queries,self.width)
        attention=(query@self.key(x).transpose(1,2)/math.sqrt(self.width)).softmax(-1)
        value=(attention@self.value(x)).reshape(-1,self.queries*self.width)
        return self.output(F.silu(value)).squeeze(-1)


class ExpandedReadout(ReadoutCandidate):
    def __init__(self,base,variant):
        nn.Module.__init__(self)
        if base.architecture!=BASE or variant not in CONFIGS:raise ValueError('Unsupported independent route candidate')
        self.base=base;self.variant=variant;self.model_config=copy.deepcopy(CONFIGS[variant])
        self.action=RouteAction(self.model_config);self.value_readout=QueryValue(self.model_config)
        self.architecture=SCHEMA+'_'+variant

    def checkpoint(self,**metadata):
        reserved={'architecture','model_config','state_dict','base_architecture','variant'}
        if reserved & metadata.keys():raise ValueError('Candidate identity override')
        return dict(architecture=self.architecture,model_config=copy.deepcopy(self.model_config),base_architecture=BASE,
            variant=self.variant,state_dict=self.state_dict(),**metadata)


def load(blob):
    from jieqi_nbt3_network import JieqiNBT3
    variant=blob.get('variant')
    if variant not in CONFIGS or blob.get('model_config')!=CONFIGS[variant] or blob.get('base_architecture')!=BASE:raise ValueError('Unsupported route checkpoint')
    model=ExpandedReadout(JieqiNBT3(),variant)
    if blob.get('architecture')!=model.architecture:raise ValueError('Route architecture identity mismatch')
    model.load_state_dict(blob['state_dict'],strict=True);return model
