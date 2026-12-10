"""Initialize/export/check an UNTRAINED local candidate. Never starts training."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import onnx
import onnxruntime as ort
import torch

from jieqi_hybrid_network import ARCHITECTURE, CONFIG, JieqiHybridNet, PublicRelations
from network_model_factory import load_checkpoint_model
from train_cnn_v2_candidate import export_policy_onnx

ROOT = Path(__file__).resolve().parents[2]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def check_onnx(model, path, rows, legal):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    session = ort.InferenceSession(str(path), sess_options=opts, providers=['CPUExecutionProvider'])
    trials = []
    for trial, size in enumerate((1, 7, 32, 12, 32, 1)):
        ids = (np.arange(size) + trial * 5) % len(rows)
        b, g = rows[ids, :1620].reshape(-1, 18, 10, 9).copy(), rows[ids, 1620:].copy()
        with torch.no_grad():
            expected = [x.numpy() for x in model(torch.from_numpy(b), torch.from_numpy(g))]
        got = session.run(None, {'board': b, 'global_features': g})
        assert got[0].shape == (size,) and got[1].shape == (size, 8100)
        assert all(np.isfinite(v).all() for v in got)
        errors = [float(np.max(np.abs(a - z))) for a, z in zip(expected, got)]
        prior_error = 0.
        for i, row_id in enumerate(ids):
            mask = legal[row_id].astype(bool)
            probabilities = []
            for logits in (expected[1][i, mask], got[1][i, mask]):
                p = np.exp(logits.astype(np.float64) - logits.max())
                probabilities.append(p / p.sum())
            prior_error = max(prior_error, float(np.max(np.abs(probabilities[0] - probabilities[1]))))
        assert errors[0] < 2e-4 and errors[1] < .01 and prior_error < 2e-4, (errors, prior_error)
        trials.append(dict(batch=size, value_max_abs=errors[0], logits_max_abs=errors[1],
                           legal_prior_max_abs=prior_error))
    return trials


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--production', type=Path, default=ROOT / 'PRODUCTION.json')
    args = p.parse_args()
    out = args.out.resolve()
    if out.is_relative_to((ROOT / 'baselines').resolve()):
        raise ValueError('candidate artifacts must be outside frozen baselines')
    if out.exists():
        raise FileExistsError('refusing to overwrite candidate directory: ' + str(out))
    out.mkdir(parents=True)
    torch.set_num_threads(2)
    torch.manual_seed(20261121)
    pointer = json.loads(args.production.read_text(encoding='utf-8'))
    parent_path = ROOT / pointer['checkpoint']
    assert digest(parent_path) == pointer['checkpoint_sha256']
    assert digest(ROOT / pointer['onnx']) == pointer['network_sha256']
    parent = torch.load(parent_path, map_location='cpu', weights_only=False)
    model = JieqiHybridNet.from_cnn(parent).eval()
    old = load_checkpoint_model(parent, 'cpu').eval()
    checkpoint = dict(architecture=ARCHITECTURE, model_config=copy.deepcopy(CONFIG),
        channels=128, blocks=6, policy_dim=32, state_dict=model.state_dict(), epoch=0,
        state='UNTRAINED_ARCHITECTURE_INITIALIZATION', trained=False,
        parent_sha256=pointer['checkpoint_sha256'], parent_production_id=pointer['id'])
    torch.save(checkpoint, out / 'initialized.pt')
    # Reload with the same strict factory that validation/training will use.
    model = load_checkpoint_model(torch.load(out / 'initialized.pt', weights_only=False), 'cpu').eval()
    fixtures = ROOT / 'search/experiments/tensorrt_production_20261118'
    rows = np.fromfile(fixtures / 'observer_inputs.bin', dtype='<f4').reshape(-1, 1640)
    legal = np.fromfile(fixtures / 'observer_legal.bin', dtype='u1').reshape(-1, 8100)
    assert len(rows) == len(legal) and len(rows) >= 32
    board = torch.from_numpy(rows[:, :1620].copy().reshape(-1, 18, 10, 9))
    glob = torch.from_numpy(rows[:, 1620:].copy())
    with torch.no_grad():
        a, z = old(board, glob), model(board, glob)
    initialization_difference = dict(value_max_abs=float((a[0] - z[0]).abs().max()),
                                     logits_max_abs=float((a[1] - z[1]).abs().max()))
    started = time.monotonic()
    export_policy_onnx(model, out / 'initialized.onnx', torch.device('cpu'))
    exported = check_onnx(model, out / 'initialized.onnx', rows, legal)
    print('PASS initialized ONNX actual observer inputs', flush=True)
    # Small residual gates and a neutral relation head can hide bugs. Check a
    # disposable non-neutral diagnostic model too; no optimizer is ever run.
    stress = copy.deepcopy(model)
    with torch.no_grad():
        for block in stress.attention:
            block.gamma_attention.fill_(.2)
            block.gamma_ffn.fill_(.2)
            block.relation_mlp[-1].weight.normal_(0, .15)
            block.relation_mlp[-1].bias.normal_(0, .05)
    export_policy_onnx(stress, out / 'diagnostic_non_neutral.onnx', torch.device('cpu'))
    stress_result = check_onnx(stress, out / 'diagnostic_non_neutral.onnx', rows, legal)
    print('PASS non-neutral ONNX actual observer inputs', flush=True)
    # Separately validate changing blockers, empty cells,
    # and mirrored boards at the feature boundary, independent of network heads.
    relation = PublicRelations().eval()
    relation_path = out / 'diagnostic_relations.onnx'
    torch.onnx.export(relation, (board[:1],), str(relation_path), input_names=['board'],
                      output_names=['relations'], dynamic_axes={'board': {0: 'batch'},
                      'relations': {0: 'batch'}}, opset_version=17, dynamo=False)
    onnx.checker.check_model(onnx.load(str(relation_path)))
    relation_opts = ort.SessionOptions()
    relation_opts.intra_op_num_threads = 2
    session = ort.InferenceSession(str(relation_path), sess_options=relation_opts, providers=['CPUExecutionProvider'])
    board_cases = torch.cat((board[:7], board[:7].flip(-1), torch.zeros_like(board[:2])))
    with torch.no_grad():
        expected = relation(board_cases).numpy()
    actual = session.run(None, {'board': board_cases.numpy()})[0]
    relation_error = float(np.max(np.abs(expected - actual)))
    assert relation_error < 1e-6, relation_error
    report = dict(state='LOCAL_IMPLEMENTATION_VALIDATED_CPU_ONNX', trained=False,
        architecture=ARCHITECTURE, model_config=CONFIG, parent=pointer,
        parameters=sum(x.numel() for x in model.parameters()),
        parent_parameters=sum(x.numel() for x in old.parameters()),
        initialization_difference=initialization_difference, actual_observer_rows=len(rows),
        initialized_parity=exported, non_neutral_parity=stress_result,
        relation_export_max_abs=relation_error, seconds=time.monotonic() - started,
        fixtures={name: digest(fixtures / name) for name in ('observer_inputs.bin', 'observer_legal.bin')},
        artifacts={name: digest(out / name) for name in ('initialized.pt', 'initialized.onnx',
                   'diagnostic_non_neutral.onnx', 'diagnostic_relations.onnx')},
        limitations=['untrained initialization is not a playing-strength candidate',
                     'TensorRT changed-input graph replay is a separate required runtime check'])
    save(out / 'implementation_validation.json', report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
