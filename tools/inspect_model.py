"""Inspect the exact historical SP1 on CUDA or CPU; no training or search."""
from pathlib import Path
import sys
import json
import hashlib
import argparse
import torch
import numpy as np
try:
    from numpy._core.multiarray import scalar
except ImportError:
    from numpy.core.multiarray import scalar

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'search/tools'))
from jieqi_nbt3_network import JieqiNBT3, ARCHITECTURE, CONFIG

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto',
                        help='auto uses CUDA when available, otherwise CPU; cuda requires a GPU')
    args = parser.parse_args()
    torch.set_num_threads(2)
    available = torch.cuda.is_available() if args.device != 'cpu' else False
    if args.device == 'cuda' and not available:
        parser.error('CUDA is unavailable. Install a CUDA-enabled PyTorch build and a compatible NVIDIA driver, or use --device cpu.')
    device = torch.device('cuda' if args.device == 'cuda' or (args.device == 'auto' and available) else 'cpu')
    identity = json.loads((ROOT / 'PUBLISHED_NETWORK.json').read_text(encoding='utf-8'))
    checkpoint = ROOT / identity['checkpoint']
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != identity['checkpoint_sha256']:
        raise ValueError('SP1 checkpoint checksum mismatch')
    allowed = [scalar, np.dtype] + [type(np.dtype(t)) for t in
        ['float16', 'float32', 'float64', 'int32', 'int64']]
    with torch.serialization.safe_globals(allowed):
        blob = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if blob.get('architecture') != ARCHITECTURE or blob.get('model_config') != CONFIG:
        raise ValueError('SP1 architecture/config mismatch')
    model = JieqiNBT3().cpu().eval()
    model.load_state_dict(blob['state_dict'], strict=True)
    model = model.to(device)
    board = torch.zeros(1, 18, 10, 9, device=device)
    globals = torch.zeros(1, 20, device=device)
    with torch.inference_mode():
        value, policy = model(board, globals)
    if not torch.isfinite(value).all() or not torch.isfinite(policy).all():
        raise ValueError('Non-finite SP1 output')
    print(json.dumps(dict(device=str(device), device_requested=args.device,
        gpu=torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
        backend='PyTorch FP32 inspection', random_weights=False,
        published_network=identity['id'],optimizer_updates=0,
        parameters=sum(p.numel() for p in model.parameters()),
        value_shape=list(value.shape), policy_shape=list(policy.shape)), indent=2))

if __name__ == '__main__':
    main()
