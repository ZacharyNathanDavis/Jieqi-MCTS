"""Route readout plus the approved, training-only ABJ auxiliary heads."""
import importlib.util
import sys
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'search/tools'))
sys.path.insert(0, str(ROOT / 'maintenance/20261204_nbt3_route_readout'))
from expanded_model import ExpandedReadout
from model import output_heads
from jieqi_nbt3_network import JieqiNBT3, ARCHITECTURE, CONFIG

spec = importlib.util.spec_from_file_location('route_auxiliary_source', ROOT / 'maintenance/20261201_abj_native_compact/model.py')
aux = importlib.util.module_from_spec(spec)
spec.loader.exec_module(aux)
INITIAL_SHA = '5d05aa1ea16ef153194daabd76d004e23c9be0a444bd9c28b1848e28535a2ee9'
SCHEMA = 'abj_route_training_20261205_v1'


class TrainingModel(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.network = ExpandedReadout(base, 'route')
        heads = aux.ExtendedAuxiliaryNBT3(base)
        for name in ('wdl', 'short', 'error', 'moves_left', 'soft_policy', 'future',
                     'reveal_probe_value', 'search_correction', 'see_exchange', 'dark_threat_loss'):
            setattr(self, name, getattr(heads, name))
        # RouteAction.q directly supervises the deployed route representation.
        # The unrelated old PairHead Q is deliberately not registered.

    def forward(self, board, globals):
        net = self.network
        x, g = net.features(board, globals)
        with torch.autocast(device_type=board.device.type, enabled=False):
            x, g = x.float(), g.float()
            pooled = torch.cat((x.mean(1), x.amax(1), g), -1)
            value, policy, q = output_heads(net.base, x, g, net.action, net.value_readout, with_q=True)
            return dict(value=value, policy=policy.index_select(1, net.base.compact_to_full),
                action_q=q, wdl=self.wdl(pooled), short_value=self.short(pooled).sigmoid(),
                value_error=F.softplus(self.error(pooled)), soft_policy=self.soft_policy(x),
                future_board=self.future(x).reshape(-1, 90, 2, 17).permute(0, 2, 3, 1),
                moves_left=F.softplus(self.moves_left(pooled).squeeze(1)),
                reveal_probe_value=self.reveal_probe_value(x),
                search_correction=self.search_correction(pooled).tanh(), see_exchange=self.see_exchange(x),
                dark_threat_loss=F.softplus(self.dark_threat_loss(x).squeeze(-1)))


def initialize(path):
    import hashlib
    if hashlib.sha256(Path(path).read_bytes()).hexdigest() != INITIAL_SHA:
        raise ValueError('Initial SP1 checkpoint SHA differs')
    blob = torch.load(path, map_location='cpu', weights_only=False)
    if blob.get('architecture') != ARCHITECTURE or blob.get('model_config') != CONFIG:
        raise ValueError('Initial checkpoint architecture/config differs')
    base = JieqiNBT3(CONFIG)
    base.load_state_dict(blob['state_dict'], strict=True)
    return TrainingModel(base)
