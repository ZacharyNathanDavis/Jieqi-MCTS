"""NBT3 R2 research model: 256/128, 4x3, SwiGLU256, observer-only.

Shares audited NBT building blocks; independent configuration/checkpoint ID.
Native training output is the pinned 2550 geometry map. Compatibility inference
may retain 8100 logits so the frozen evaluator need not be changed.
"""
import copy
import hashlib
import json
from pathlib import Path

import torch
from torch import nn
from jieqi_nbt_transformer import (JieqiNBTTransformer, NBTBlock, PublicRelations,
                                   SpatialRMSNorm)

ARCHITECTURE = 'jieqi_nbt3_256x128_4x3_ff256_v1'
ACTION_MAP_SCHEMA = 'jieqi_geometry_superset2550_jieqilab_order_v1'
ACTION_MAP_SHA256 = 'ffb73f6bedb7ed1a164aa74019c8207ef759d79346a9b43f005292dc9b815c99'
CONFIG = dict(channels=256, mid_channels=128, blocks=4, inner_blocks=3,
              attention_heads=4, head_dim=32, ffn_dim=256, policy_dim=64,
              global_hidden=128, value_hidden=256, rms_epsilon=1e-6,
              normalization='fixed_variance_outer_token_rms_inner_spatial_rms_tip',
              rope='per_layer_per_head_mixed_2d', rope_frequency_min=.02,
              rope_frequency_max=1., relation_features=7, relation_bound=2.,
              dropout=0., input_encoding='observer_v3_18x10x9_plus20',
              action_encoding=ACTION_MAP_SCHEMA, action_map_sha256=ACTION_MAP_SHA256,
              value='expected_score_0_1')


def action_map():
    path = Path(__file__).with_name('jieqi_action_map2550.json')
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != ACTION_MAP_SHA256:
        raise ValueError('NBT3 action map hash mismatch')
    mapping = json.loads(raw)
    if mapping['schema'] != ACTION_MAP_SCHEMA:
        raise ValueError('NBT3 action map schema mismatch')
    actions = mapping['compact_to_source90_target90']
    if len(actions) != 2550 or len(set(actions)) != 2550:
        raise ValueError('NBT3 action map size/uniqueness mismatch')
    return actions


def validate_config(config):
    if config != CONFIG:
        raise ValueError('incompatible NBT3 model_config; use a distinct architecture version')


class JieqiNBT3(JieqiNBTTransformer):
    architecture = ARCHITECTURE

    def __init__(self, config=None):
        # Reuse the established forward, but do not call the NBT2-only validator.
        nn.Module.__init__(self)
        cfg = copy.deepcopy(CONFIG if config is None else config)
        validate_config(cfg)
        self.model_config = cfg
        c, gh = cfg['channels'], cfg['global_hidden']
        self.stem = nn.Conv2d(18, c, 3, padding=1, bias=False)
        self.global_encoder = nn.Sequential(nn.Linear(20, gh), nn.SiLU(), nn.Linear(gh, c))
        self.relations = PublicRelations()
        self.blocks = nn.ModuleList([NBTBlock(cfg, i) for i in range(cfg['blocks'])])
        self.final_norm = SpatialRMSNorm(c, cfg['rms_epsilon'])
        self.value_head = nn.Sequential(nn.Linear(c*3, cfg['value_hidden']), nn.SiLU(),
                                        nn.Linear(cfg['value_hidden'],1))
        self.policy_query = nn.Linear(c, cfg['policy_dim'], bias=False)
        self.policy_key = nn.Linear(c, cfg['policy_dim'], bias=False)
        self.policy_from_bias = nn.Linear(c,1,bias=False)
        self.policy_to_bias = nn.Linear(c,1,bias=False)
        self.register_buffer('compact_to_full', torch.tensor(action_map(),dtype=torch.long),persistent=False)
        inverse=torch.full((8100,),-1,dtype=torch.long)
        inverse[self.compact_to_full]=torch.arange(2550)
        self.register_buffer('full_to_compact',inverse,persistent=False)

    def encode_actions(self, actions, valid_mask=None):
        """Map ABJ full IDs or padded SP legal IDs, failing on invalid labels."""
        if actions.dtype != torch.long:raise ValueError('action IDs must be int64')
        if actions.device != self.full_to_compact.device:raise ValueError('action/model device mismatch')
        if valid_mask is None:valid_mask=torch.ones_like(actions,dtype=torch.bool)
        if valid_mask.shape != actions.shape or valid_mask.dtype != torch.bool:
            raise ValueError('action mask shape/type mismatch')
        selected=actions[valid_mask]
        if torch.any((selected<0)|(selected>=8100)):raise ValueError('action ID outside full contract')
        mapped=self.full_to_compact[selected]
        if torch.any(mapped<0):raise ValueError('action ID outside geometry action map')
        result=torch.zeros_like(actions)
        result[valid_mask]=mapped
        return result

    def forward_full(self, board, global_input):
        return super().forward(board, global_input)

    def forward(self, board, global_input):
        value, full = self.forward_full(board, global_input)
        return value, full.index_select(1, self.compact_to_full)


class NBT3Export(nn.Module):
    """Checkpoint-specific LUT/RoPE lowering, native2550 or legacy8100."""
    def __init__(self, model, compact=True, split_half_rope=False, sdpa_attention=False,
                 ffn_layout='reference'):
        super().__init__()
        from nbt_inference_export import FrozenNBTExport
        self.lowered = FrozenNBTExport(model,packed=True,split_half_rope=split_half_rope,
                                      sdpa_attention=sdpa_attention,ffn_layout=ffn_layout)
        self.compact = compact
        self.register_buffer('actions',torch.tensor(action_map(),dtype=torch.long),persistent=False)
        self.requires_grad_(False)
        self.eval()

    def train(self,mode=True):
        if mode:raise RuntimeError('NBT3 export freezes checkpoint tables; train JieqiNBT3 instead')
        return super().train(False)

    def forward(self, board, global_input):
        value, full = self.lowered(board,global_input)
        return value, full.index_select(1,self.actions) if self.compact else full


def checkpoint(model, **extra):
    reserved = {'architecture','model_config','channels','blocks','policy_dim','state_dict'}
    if reserved & extra.keys():raise ValueError('checkpoint identity override')
    return dict(architecture=ARCHITECTURE, model_config=copy.deepcopy(model.model_config),
                channels=256,blocks=4,policy_dim=64,state_dict=model.state_dict(),**extra)
