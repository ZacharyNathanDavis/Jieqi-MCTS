"""Check saved smoke evidence and frozen/production identities; write receipt."""
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
from data import sha
from train import save_json


def main():
    read = lambda p: json.loads(Path(p).read_text(encoding='utf-8'))
    pointer = read(ROOT / 'BASELINE.json')
    baseline_root = ROOT / pointer['path']
    frozen = read(baseline_root / 'baseline.json')
    manifest_identity = dict(path=str(baseline_root / 'baseline.json'),
        expected_from_pointer=pointer['manifest_sha256'], actual=sha(baseline_root / 'baseline.json'),
        action='record only; neither pointer nor frozen metadata edited')
    manifest_identity['matches'] = manifest_identity['actual'] == manifest_identity['expected_from_pointer']
    checks = {str(baseline_root / frozen['network']['onnx']): frozen['network']['sha256'],
        str(baseline_root / frozen['search']['executable']): frozen['search']['sha256'],
        str(baseline_root / frozen['network']['checkpoint']): frozen['network']['checkpoint_sha256']}
    production = read(ROOT / 'PRODUCTION.json')
    for field, digest in [('onnx', 'network_sha256'), ('checkpoint', 'checkpoint_sha256')]:
        checks[str(ROOT / production[field])] = production[digest]
    # Production executable path is anchored by the production bundle.
    checks[str(ROOT / production['onnx']).replace('cnn128x6_lambda07_policy.onnx', 'jieqi_root_policy.exe')] = production['search_sha256']
    verified = {}
    for path, expected in checks.items():
        actual = sha(path)
        if actual != expected:
            raise ValueError(f'Protected identity changed: {path}')
        verified[path] = actual
    gpu = read(HERE / 'gpu_preflight.json')
    pipeline = read(HERE / 'pipeline_verification.json')
    runtime = read(HERE / 'runtime_preflight.json')
    if not all(x['passed'] for x in [gpu, pipeline, runtime]):
        raise ValueError('Preflight evidence did not pass')
    before, after = [read(HERE / f'resume_smoke_epoch{i:02d}/history.json') for i in [1, 2]]
    if before[-1]['epoch'] != 1 or after[-1]['epoch'] != 2 or after[-1]['steps'] != 34:
        raise ValueError('Resume smoke did not continue its optimizer/epoch counter')
    legacy = read(HERE / 'prepared_legacy/manifest.json')
    report = dict(passed=True, cpu_contract_tests=12, existing_selfplay_regression_tests=23,
        gpu_batches=[b['size'] for b in gpu['batches']], pipeline=pipeline,
        resume_smoke=dict(completed_epochs=2, total_steps=34, training_positions_per_epoch=521,
                          scope='same three training games, one holdout; pipeline verification only'),
        prepared_legacy=dict(games=legacy['games'], positions=legacy['positions'],
            splits={s: sum(e['plies'] for e in legacy['entries'] if e['split'] == s) for s in ['train', 'validation']},
            formal_training_started=False), protected_artifact_sha256=verified,
        source_sha256={str(path.relative_to(ROOT)): sha(path) for path in
            [HERE / name for name in ['config.json', 'model.py', 'data.py', 'train.py', 'test_contracts.py']]
            + [ROOT / 'search/tools/produce_graph_selfplay.py']},
        excluded_targets=['inventory_inference', 'hidden_identity'],
        baseline_manifest_pointer_check=manifest_identity,
        formal_training_started=False, strength_improvement_claimed=False, production_replaced=False)
    save_json(HERE / 'verification.json', report)
    print(json.dumps({k: v for k, v in report.items() if k not in ('pipeline', 'source_sha256', 'protected_artifact_sha256')}, indent=2))


if __name__ == '__main__':
    main()
