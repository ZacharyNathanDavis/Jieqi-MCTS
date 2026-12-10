"""One real GPU root to verify optional Q collection; does not start self-play."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'search/tools'), str(HERE)]
from produce_graph_selfplay import GraphEngine, digest
from selfplay_runtime import inference_settings
from data import action_q_labels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=HERE / 'runtime_root')
    cli = parser.parse_args()
    if not cli.out.resolve().is_relative_to(HERE):
        raise ValueError('Runtime smoke output must be inside this experiment')
    engine = ROOT / 'maintenance/20261127_feedback_reuse/build/jieqi_root_policy.exe'
    model = ROOT / 'maintenance/20261128_sp01_position_retest/sp01_sdpa8100.onnx'
    rules = ROOT / 'search/rules/mistboard.yaml'
    args = argparse.Namespace(engine=engine, model=model, rulespec=rules,
        out=cli.out, simulations=10000000, device='cuda', gpu_backend='cuda',
        trt_cache_root=None, movetime_ms=1000, root_policy_temperature=0.,
        move_temperature=1., temperature_plies=8, opening_budget_plies=0,
        opening_simulations=2048, simulation_limit_mode='safety',
        no_graph_transposition_stop=True, record_action_q=True)
    args.out.mkdir(exist_ok=False)
    args.label_identity = dict(engine_sha256=digest(engine), model_sha256=digest(model), rulespec_sha256=digest(rules))
    args.inference = inference_settings(args)
    instance = GraphEngine(0, args)
    try:
        instance.reset(2026112901, 2126112901)
        row, move, result = instance.position_record(0, 2026112901, 2126112901, 0, args, np.random.default_rng(29))
        q, mask, support = action_q_labels(row, args.label_identity, 16)
        if not mask.any() or row['action_q_visits'] != row['visit_counts']:
            raise RuntimeError('No genuine supported action-Q labels')
        (args.out / 'row.json').write_text(json.dumps(row, indent=2), encoding='utf-8')
        report = dict(passed=True, smoke='one real GPU root, not a full game or strength test',
            identity=args.label_identity, backend=instance.backend, move=move,
            simulations=row['simulations'], seconds=row['decision_seconds'],
            legal_actions=len(row['legal_actions']), supported_q_actions=int(mask.sum()),
            q_range=[float(q[mask].min()), float(q[mask].max())],
            root_visits=row['root_visit_total'], movetime_ms=1000,
            transposition_stop_requested=False, q_support='correlated visits, not IID sample size')
        (HERE / 'runtime_preflight.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
        print(json.dumps(report, indent=2))
    finally:
        instance.close()


if __name__ == '__main__':
    main()
