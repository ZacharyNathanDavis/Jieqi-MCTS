"""Actual GPU batch capacity test for frozen-base auxiliary-head calibration."""
import copy
import json
from pathlib import Path
import sys
import time

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'search/tools'), str(HERE)]
from model import AuxiliaryNBT3, supervised_loss
from network_model_factory import load_checkpoint_model
from test_contracts import batch_fixture, CONFIG
from data import sha
from train import save_json


def main():
    if not torch.cuda.is_available():
        raise RuntimeError('GPU required')
    torch.set_num_threads(2)
    torch.manual_seed(20261129)
    state = torch.load(ROOT / CONFIG['parent_checkpoint'], map_location='cpu', weights_only=False)
    model = AuxiliaryNBT3(load_checkpoint_model(state, 'cuda')).cuda()
    params = model.freeze_for_head_calibration()
    optimizer = torch.optim.AdamW(params, lr=.001)
    reference = {name: value.clone() for name, value in model.base.state_dict().items()}
    result = dict(gpu=torch.cuda.get_device_name(0), parent_sha256=sha(ROOT / CONFIG['parent_checkpoint']), batches=[])
    for size in [32, 256, 1024]:
        small = batch_fixture('cuda', 2)
        batch = {k: v.repeat((size // 2,) + (1,) * (v.ndim - 1)) for k, v in small.items()}
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.autocast('cuda', dtype=torch.bfloat16):
            output = model(batch['board'], batch['globals'])
        loss, _, _ = supervised_loss(output, batch, CONFIG)
        loss.backward()
        if any(p.grad is not None for p in model.base.parameters()):
            raise ValueError('Gradient on frozen base')
        optimizer.step()
        torch.cuda.synchronize()
        if not all(torch.equal(v, reference[n]) for n, v in model.base.state_dict().items()):
            raise ValueError('Frozen base changed')
        result['batches'].append(dict(batch=size, seconds=time.perf_counter()-start,
            peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
            loss=float(loss.detach()), base_unchanged=True))
    result['passed'] = True
    save_json(HERE / 'local_calibration_preflight.json', result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
