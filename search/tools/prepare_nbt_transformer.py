"""Create/check an untrained local NBT2 candidate, never start chess training."""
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

from jieqi_nbt_transformer import ARCHITECTURE, CONFIG, JieqiNBTTransformer, PublicRelations, checkpoint
from network_model_factory import load_checkpoint_model
from train_cnn_v2_candidate import export_policy_onnx

ROOT = Path(__file__).resolve().parents[2]


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):h.update(chunk)
    return h.hexdigest()


def save(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)


def inference_checks(model, path, rows, legal):
    options = ort.SessionOptions();options.intra_op_num_threads = 2
    session = ort.InferenceSession(str(path), sess_options=options, providers=['CPUExecutionProvider'])
    assert session.get_outputs()[1].shape[1:] == [8100], 'C++ requires an explicit 8100 action dimension'
    results = []
    for trial, size in enumerate((1, 7, 32, 12, 32, 1)):
        ids = (np.arange(size) + trial * 5) % len(rows)
        board = rows[ids, :1620].reshape(-1, 18, 10, 9).copy()
        glob = rows[ids, 1620:].copy()
        with torch.inference_mode():expected = [v.numpy() for v in model(torch.from_numpy(board), torch.from_numpy(glob))]
        actual = session.run(None, {'board': board, 'global_features': glob})
        assert actual[0].shape == (size,) and actual[1].shape == (size, 8100)
        assert all(np.isfinite(x).all() for x in actual)
        errors = [float(np.abs(a - b).max()) for a, b in zip(actual, expected)]
        prior_error = 0.
        for i, source in enumerate(ids):
            mask = legal[source].astype(bool);assert mask.any()
            priors = []
            for logits in (expected[1][i, mask], actual[1][i, mask]):
                p = np.exp(logits.astype('f8') - logits.max());priors.append(p / p.sum())
            prior_error = max(prior_error, float(np.abs(priors[0] - priors[1]).max()))
        assert errors[0] < 2e-4 and errors[1] < .01 and prior_error < 2e-4, (errors, prior_error)
        results.append(dict(batch=size, value_max_abs=errors[0], logits_max_abs=errors[1], legal_prior_max_abs=prior_error))
    return results


def gpu_checks_and_benchmark(model, diagnostic, parent, rows, legal):
    if not torch.cuda.is_available():return dict(state='SKIPPED_NO_CUDA')
    device = torch.device('cuda')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = True
    board = torch.from_numpy(rows[:32, :1620].copy().reshape(-1, 18, 10, 9)).to(device)
    glob = torch.from_numpy(rows[:32, 1620:].copy()).to(device)
    candidate = copy.deepcopy(diagnostic).to(device).eval()
    with torch.inference_mode():
        candidate_fp32 = candidate(board, glob)
        with torch.autocast('cuda', dtype=torch.float16):candidate_amp = candidate(board, glob)
    amp_errors = [float((a - b).abs().max()) for a, b in zip(candidate_fp32, candidate_amp)]
    # This is a disposable optimizer smoke, not a saved or promoted model.
    train_model = copy.deepcopy(model).to(device).train()
    opt = torch.optim.AdamW(train_model.parameters(), lr=1e-4, weight_decay=1e-4)
    scaler = torch.amp.GradScaler('cuda', init_scale=256)
    action = torch.from_numpy(np.argmax(legal[:4], 1).astype('i8')).to(device)
    before = train_model.blocks[0].attention[0].qkv.weight.detach().clone()
    losses = []
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.float16):
            p, logits = train_model(board[:4], glob[:4])
            loss = (p - .5).square().mean() + .01 * torch.nn.functional.cross_entropy(logits, action)
        assert torch.isfinite(loss)
        scaler.scale(loss).backward();scaler.unscale_(opt)
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in train_model.parameters())
        torch.nn.utils.clip_grad_norm_(train_model.parameters(), 5.)
        scaler.step(opt);scaler.update();losses.append(float(loss.detach()))
    assert not torch.equal(before, train_model.blocks[0].attention[0].qkv.weight)
    del train_model, opt, scaler
    parent = parent.to(device).eval()
    timing = []
    # Bracket the candidate with the same actual CNN for a warm-only reference.
    for name, network in [('production_cnn_before', parent), ('nbt2_non_neutral', candidate), ('production_cnn_after', parent)]:
        for precision in ('fp32', 'fp16'):
            with torch.inference_mode(), torch.autocast('cuda', dtype=torch.float16, enabled=precision == 'fp16'):
                for _ in range(12):network(board, glob)
                torch.cuda.synchronize()
                samples = []
                for _ in range(50):
                    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    start.record();network(board, glob);end.record();end.synchronize()
                    samples.append(start.elapsed_time(end))
            p50 = float(np.median(samples))
            timing.append(dict(model=name, precision=precision, batch=32, p50_ms=p50,
                               p90_ms=float(np.percentile(samples, 90)), positions_per_second=32000 / p50))
    return dict(state='COMPLETE',gpu=torch.cuda.get_device_name(0), torch_version=torch.__version__,
                amp_value_max_abs=amp_errors[0],amp_logits_max_abs=amp_errors[1],
                disposable_amp_steps=3,disposable_losses=losses,parameters_saved_after_optimizer=False,
                timing=timing, limitations=['PyTorch warm forward with GPU-resident real inputs; not TensorRT or full search',
                'All NBT weights are untrained; no playing-strength conclusions'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--gpu-benchmark', action='store_true')
    args = parser.parse_args()
    out = args.out.resolve()
    if out.is_relative_to((ROOT / 'baselines').resolve()):raise ValueError('frozen baseline output forbidden')
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2);torch.manual_seed(20261123)
    pointer = json.loads((ROOT / 'PRODUCTION.json').read_text(encoding='utf-8'))
    protected = [ROOT / 'PRODUCTION.json', ROOT / 'BASELINE.json', ROOT / pointer['onnx'],
                 ROOT / pointer['checkpoint'], ROOT / pointer['profile']]
    previous = {str(p): digest(p) for p in protected}
    assert digest(ROOT / pointer['onnx']) == pointer['network_sha256']
    assert digest(ROOT / pointer['checkpoint']) == pointer['checkpoint_sha256']
    parent = load_checkpoint_model(torch.load(ROOT / pointer['checkpoint'], map_location='cpu', weights_only=False), 'cpu').eval()
    model = JieqiNBTTransformer().eval()
    torch.save(checkpoint(model, trained=False, epoch=0, state='UNTRAINED_ARCHITECTURE_INITIALIZATION',
                          initialization='random_from_scratch_no_cnn_weights_copied'), out / 'initialized.pt')
    restored = load_checkpoint_model(torch.load(out / 'initialized.pt', map_location='cpu', weights_only=False), 'cpu').eval()
    fixtures = ROOT / 'search/experiments/tensorrt_production_20261118'
    rows = np.fromfile(fixtures / 'observer_inputs.bin', dtype='<f4').reshape(-1, 1640)
    legal = np.fromfile(fixtures / 'observer_legal.bin', dtype='u1').reshape(-1, 8100)
    assert len(rows) == len(legal) and len(rows) >= 32
    export_policy_onnx(restored, out / 'initialized.onnx', torch.device('cpu'))
    initial_parity = inference_checks(restored, out / 'initialized.onnx', rows, legal)
    print('PASS initialized dynamic ONNX real inputs', flush=True)
    diagnostic = copy.deepcopy(model)
    with torch.no_grad():
        for block in diagnostic.blocks:
            for attn in block.attention:attn.relation_weight.normal_(0, .15)
    torch.save(checkpoint(diagnostic, trained=False, epoch=0, state='DISPOSABLE_NON_NEUTRAL_RELATION_DIAGNOSTIC'),
               out / 'diagnostic_non_neutral.pt')
    export_policy_onnx(diagnostic, out / 'diagnostic_non_neutral.onnx', torch.device('cpu'))
    nonneutral_parity = inference_checks(diagnostic, out / 'diagnostic_non_neutral.onnx', rows, legal)
    print('PASS non-neutral dynamic ONNX real inputs', flush=True)
    # Verify changing occupancy through the independently exported relation subgraph.
    relation = PublicRelations()
    b = torch.from_numpy(rows[:7, :1620].copy().reshape(-1, 18, 10, 9))
    cases = torch.cat((b, b.flip(-1), torch.zeros_like(b[:2])))
    torch.onnx.export(relation, (b[:1],), str(out / 'diagnostic_relations.onnx'),
        input_names=['board'], output_names=['relations'], dynamic_axes={'board': {0: 'batch'}, 'relations': {0: 'batch'}},
        opset_version=17, dynamo=False)
    opts = ort.SessionOptions();opts.intra_op_num_threads = 2
    session = ort.InferenceSession(str(out / 'diagnostic_relations.onnx'), sess_options=opts, providers=['CPUExecutionProvider'])
    with torch.inference_mode():expected = relation(cases).numpy()
    error = float(np.abs(expected - session.run(None, {'board': cases.numpy()})[0]).max())
    assert error == 0., error
    gpu = gpu_checks_and_benchmark(model, diagnostic, parent, rows, legal) if args.gpu_benchmark else dict(state='NOT_REQUESTED')
    assert previous == {str(p): digest(p) for p in protected}, 'production or baseline files changed'
    sources = ['jieqi_nbt_transformer.py', 'network_model_factory.py', 'prepare_nbt_transformer.py']
    report = dict(state='LOCAL_IMPLEMENTATION_VALIDATED', trained=False, architecture=ARCHITECTURE, model_config=CONFIG,
        parameters=sum(p.numel() for p in model.parameters()), production_parameters=sum(p.numel() for p in parent.parameters()),
        initialization='random, fixed-scale outer projections, nonzero trunk; no LayerScale',
        initialized_parity=initial_parity, non_neutral_parity=nonneutral_parity, relation_export_max_abs=error,
        gpu=gpu, production_unchanged=True, protected_hashes=previous,
        fixture_hashes={name:digest(fixtures / name) for name in ('observer_inputs.bin', 'observer_legal.bin')},
        sources={name:digest(ROOT / 'search/tools' / name) for name in sources},
        artifacts={p.name:digest(p) for p in out.iterdir() if p.suffix in ('.pt', '.onnx')})
    save(out / 'implementation_validation.json', report)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':main()
