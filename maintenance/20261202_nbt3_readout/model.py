"""Independent NBT3 readout candidates; original checkpoints stay immutable.

The action MLP covers all 2550 geometric actions, including low-prior moves.
Output layers start at zero. Nonzero diagnostic copies are used for timing,
so constant folding cannot silently remove the proposed modules.
"""
import copy, math, sys
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'search/tools'))
from jieqi_nbt3_network import ARCHITECTURE as BASE_ARCHITECTURE, action_map
from nbt_inference_export import FrozenNBTExport

SCHEMA='jieqi_nbt3_readout_candidate_20261202_v1'
CONFIG=dict(action_width=16,action_hidden=32,policy_residual_bound=2.,geometry_features=8,
            value_queries=4,value_width=32,input='observer_v3_18x10x9_plus20',
            policy='all_geometry2550_with_full8100_compatibility',training_only_action_q=True)


class ActionInteraction(nn.Module):
    def __init__(self,channels=256):
        super().__init__();d=CONFIG['action_width'];h=CONFIG['action_hidden']
        self.source=nn.Linear(channels,d,bias=False);self.target=nn.Linear(channels,d,bias=False)
        self.source_hidden=nn.Linear(d,h,bias=False);self.target_hidden=nn.Linear(d,h,bias=False)
        self.product_hidden=nn.Linear(d,h,bias=False);self.context=nn.Linear(channels*3,h)
        self.geometry_hidden=nn.Linear(8,h,bias=False)
        self.policy=nn.Linear(h,1);self.q=nn.Linear(h,1)
        nn.init.zeros_(self.policy.weight);nn.init.zeros_(self.policy.bias)
        actions=torch.tensor(action_map(),dtype=torch.long);source=actions//90;target=actions%90
        dr=(target//9-source//9).float();dc=(target%9-source%9).float()
        geometry=torch.stack((dr/9,dc/8,dr.abs()/9,dc.abs()/8,(dr==0).float(),(dc==0).float(),
            ((dr.abs()*dc.abs())==2).float(),((dr.abs()==2)&(dc.abs()==2)).float()),-1)
        inverse=torch.zeros(8100,dtype=torch.long);inverse[actions]=torch.arange(2550)+1
        self.register_buffer('source_ids',source,persistent=False);self.register_buffer('target_ids',target,persistent=False)
        self.register_buffer('geometry',geometry,persistent=False);self.register_buffer('inverse',inverse,persistent=False)

    def hidden(self,x,pooled):
        source=self.source(x);target=self.target(x)
        # Distribute the first concatenated linear over individual components:
        # project shared token terms before Gather; only products are per-action.
        additive=self.source_hidden(source).index_select(1,self.source_ids)+self.target_hidden(target).index_select(1,self.target_ids)
        pair=source.index_select(1,self.source_ids)*target.index_select(1,self.target_ids)
        return F.silu(additive+self.product_hidden(pair)+self.context(pooled)[:,None]+self.geometry_hidden(self.geometry)[None])

    def forward(self,x,pooled):
        return CONFIG['policy_residual_bound']*self.policy(self.hidden(x,pooled)).squeeze(-1).tanh()

    def full_residual(self,compact):
        # A constant zero sentinel maps geometry-excluded actions to zero.
        padded=torch.cat((compact[:,:1]*0.,compact),1)
        return padded.index_select(1,self.inverse)


class ValueReadout(nn.Module):
    def __init__(self,channels=256):
        super().__init__();d=CONFIG['value_width'];q=CONFIG['value_queries']
        self.key=nn.Linear(channels,d,bias=False);self.value=nn.Linear(channels,d,bias=False)
        self.query=nn.Parameter(torch.empty(q,d));nn.init.normal_(self.query,std=.02)
        self.context=nn.Linear(channels,q*d,bias=False);self.output=nn.Linear(q*d,1)
        nn.init.zeros_(self.output.weight);nn.init.zeros_(self.output.bias)

    def forward(self,x,g):
        query=self.query[None]+self.context(g).reshape(-1,CONFIG['value_queries'],CONFIG['value_width'])
        attention=(query@self.key(x).transpose(1,2)/math.sqrt(CONFIG['value_width'])).softmax(-1)
        read=(attention@self.value(x)).reshape(-1,CONFIG['value_queries']*CONFIG['value_width'])
        return self.output(F.silu(read)).squeeze(-1)


def output_heads(base,x,g,action=None,value_readout=None,with_q=False):
    pooled=torch.cat((x.mean(1),x.amax(1),g),-1)
    value_logit=base.value_head(pooled).squeeze(1)
    if value_readout is not None:value_logit=value_logit+value_readout(x,g)
    q,k=base.policy_query(x),base.policy_key(x)
    logits=q@k.transpose(-2,-1)/math.sqrt(base.model_config['policy_dim'])
    logits=logits+base.policy_from_bias(x)+base.policy_to_bias(x).transpose(1,2)
    policy=logits.reshape(-1,8100)
    action_q=None
    if action is not None:
        hidden=action.hidden(x,pooled)
        delta=CONFIG['policy_residual_bound']*action.policy(hidden).squeeze(-1).tanh()
        policy=policy+action.full_residual(delta)
        if with_q:action_q=action.q(hidden).squeeze(-1).tanh()
    return value_logit.sigmoid(),policy,action_q


class ReadoutCandidate(nn.Module):
    def __init__(self,base,with_action=True,with_value=False):
        super().__init__()
        if base.architecture!=BASE_ARCHITECTURE:raise ValueError('Pinned NBT3 base required')
        self.base=base;self.action=ActionInteraction() if with_action else None
        self.value_readout=ValueReadout() if with_value else None
        self.model_config=copy.deepcopy(CONFIG)
        self.architecture=SCHEMA+('_action' if with_action else '')+('_value' if with_value else '')

    def features(self,board,global_input):
        base=self.base;g=base.global_encoder(global_input)
        x=base.stem(board).flatten(2).transpose(1,2)+g[:,None];relations=base.relations(board)
        for block in base.blocks:x=block(x,relations)
        return F.silu(base.final_norm(x)),g

    def forward_full(self,board,global_input):
        x,g=self.features(board,global_input)
        with torch.autocast(device_type=board.device.type,enabled=False):
            value,policy,_=output_heads(self.base,x.float(),g.float(),self.action,self.value_readout)
        return value,policy

    def forward(self,board,global_input):
        value,policy=self.forward_full(board,global_input)
        return value,policy.index_select(1,self.base.compact_to_full)

    def forward_training(self,board,global_input):
        x,g=self.features(board,global_input)
        with torch.autocast(device_type=board.device.type,enabled=False):
            value,policy,q=output_heads(self.base,x.float(),g.float(),self.action,self.value_readout,with_q=True)
        return dict(value=value,policy=policy.index_select(1,self.base.compact_to_full),action_q=q)

    def checkpoint(self,**metadata):
        reserved={'architecture','model_config','state_dict','base_architecture','with_action','with_value'}
        if reserved & metadata.keys():raise ValueError('Candidate checkpoint identity override')
        return dict(architecture=self.architecture,model_config=copy.deepcopy(CONFIG),base_architecture=BASE_ARCHITECTURE,
            with_action=self.action is not None,with_value=self.value_readout is not None,state_dict=self.state_dict(),**metadata)


class FrozenReadout(nn.Module):
    def __init__(self,candidate):
        super().__init__();self.lowered=FrozenNBTExport(candidate.base,packed=True,sdpa_attention=True,ffn_layout='separate')
        self.action=copy.deepcopy(candidate.action);self.value_readout=copy.deepcopy(candidate.value_readout)
        # Q is a training objective, not a search value initializer. It is absent
        # from the exported graph and cannot replace explored graph/chance Q.
        if self.action is not None:
            self.action.q=None
            with torch.no_grad():geometry=self.action.geometry_hidden(self.action.geometry).clone()
            self.action.geometry_hidden=FixedGeometry(geometry)
        self.requires_grad_(False);self.eval()

    def train(self,mode=True):
        if mode:raise RuntimeError('FrozenReadout is checkpoint-specific inference only')
        return super().train(False)

    def forward(self,board,global_input):
        lower=self.lowered;base=lower.model;code=lower.code_builder(board)
        g=base.global_encoder(global_input);x=base.stem(board).flatten(2).transpose(1,2)+g[:,None]
        for block in base.blocks:x=block(x,code)
        x=F.silu(base.final_norm(x))
        value,policy,_=output_heads(base,x,g,self.action,self.value_readout)
        return value,policy


class FixedGeometry(nn.Module):
    def __init__(self,value):super().__init__();self.register_buffer('value',value)
    def forward(self,unused):return self.value


def load_candidate(blob):
    from jieqi_nbt3_network import JieqiNBT3
    if blob.get('model_config')!=CONFIG or blob.get('base_architecture')!=BASE_ARCHITECTURE:raise ValueError('Invalid readout candidate config')
    model=ReadoutCandidate(JieqiNBT3(),blob['with_action'],blob['with_value'])
    if blob.get('architecture')!=model.architecture:raise ValueError('Candidate architecture identity mismatch')
    model.load_state_dict(blob['state_dict'],strict=True)
    return model
