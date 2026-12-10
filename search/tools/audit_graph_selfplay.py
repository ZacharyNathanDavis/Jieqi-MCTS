"""Audit a stable snapshot of atomically committed self-play game shards."""
import argparse
from collections import Counter
from datetime import datetime
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from produce_graph_selfplay import action_id, decode_compact_features, atomic_json, digest
from run_network_head_to_head import Referee
from selfplay_runtime import verify_search_budget


def verify_recent_root_record(row):
    recent = row.get('root_recent')
    if recent is None:
        return
    count = recent['verify_candidate'] + recent['verify_incumbent']
    assert count == recent['issued'] and 0 <= count <= 128
    assert recent['normal_n'] + count == row['simulations']
    assert row['root_recent_coordinate_system'] == 'internal_rank0_top'
    if recent['override']:
        assert recent['mode'] == 'apply' and recent['passed']
        assert recent['verify_candidate'] == recent['verify_incumbent'] >= 32
        assert recent['checkpoints'] >= 2 and recent['final_gap'] >= .01
        m = recent['candidate']
        external = m[0] + str(9 - int(m[1])) + m[2] + str(9 - int(m[3]))
        assert action_id(external, row['side']) == row['search_best_action']


def budget_plan_for_game(plan, gid):
    for transition in reversed(plan.get("simulation_budget_history", [])):
        for completed in transition.get("completed_games", []):
            if int(completed["gid"]) == int(gid):
                return {**plan, **transition["from"]}
    return plan


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--referee', type=Path)
    parser.add_argument('--rulespec', type=Path, help="relocated, hash-matching referee rules for historical games")
    args = parser.parse_args()
    plan = json.loads((args.data / 'plan.json').read_text(encoding='utf-8'))
    paths = sorted(args.data.glob('game_*.jsonl.gz'))
    results, features, openings, trajectories = Counter(), Counter(), Counter(), Counter()
    opening_prefixes, seeds, search_seeds = Counter(), set(), set()
    lengths, values, outcomes, top_shares, entropies, coverage = [], [], [], [], [], []
    sampled_temperatures, sampled_probabilities = [], []
    search_best_matches, recorded_search_rows = 0, 0
    budget_counts = Counter()
    errors, replayed, seen = [], 0, set()
    ref = None
    if args.referee:
        rules = args.rulespec or Path(plan['rulespec'])
        if digest(rules) != plan['rulespec_sha256']:
            parser.error("referee rules differ from collection; pass --rulespec with the recorded SHA256")
        ref = Referee(args.referee, rules)
    try:
        for path in paths:
            try:
                with gzip.open(path, 'rt', encoding='utf-8') as stream:
                    header = json.loads(next(stream))
                    rows = [json.loads(line) for line in stream]
                gid, result = header['gid'], header['result']
                assert gid not in seen and path.name == f'game_{gid:06d}.jsonl.gz'
                seen.add(gid)
                seeds.add(header['seed'])
                search_seeds.add(header['search_seed'])
                assert result in (1, 2, 3)
                assert len(rows) == header['plies'] == len(header['moves'])
                game_budget = budget_plan_for_game(plan, gid)
                budget_counts[(int(game_budget.get('opening_simulations', 0)),
                               int(game_budget.get('simulations', 0)))] += 1
                opening_prefixes[tuple(header['moves'][:8])] += 1
                for ply, row in enumerate(rows):
                    assert row['gid'] == gid and row['ply'] == ply and row['side'] == ply % 2
                    assert row['seed'] == header['seed'] and row['search_seed'] == header['search_seed']
                    decode_compact_features(row['features_hex'])
                    legal, visits = row['legal_actions'], np.asarray(row['visit_counts'])
                    assert len(set(legal)) == len(legal) > 0 and all(0 <= a < 8100 for a in legal)
                    assert len(legal) == len(visits) and np.all(visits >= 0)
                    assert np.all(visits == visits.astype(np.int64))
                    assert visits.sum() == row['root_visit_total']
                    if plan.get('budget_mode', '').startswith('mixed'):
                        assert int(row['simulations']) == int(row['root_visit_total'])
                        assert int(row.get('movetime_ms', 0)) >= 0
                    else:
                        verify_search_budget(game_budget, int(row['simulations']), int(row['root_visit_total']), row['ply'])
                        assert int(row.get('movetime_ms', 0)) == int(game_budget.get('movetime_ms', 0))
                    assert row['chosen_action'] == action_id(header['moves'][ply], row['side'])
                    assert row['chosen_action'] in legal
                    if plan.get('move_sampling') == 'root_visit_count_power_law':
                        temperature = float(row['move_temperature'])
                        expected_temperature = (float(plan['move_temperature'])
                                                if ply < int(plan['temperature_plies']) else 0.0)
                        assert abs(temperature - expected_temperature) < 1e-9
                        assert row['search_best_action'] in legal
                        best_index = legal.index(row['search_best_action'])
                        assert visits[best_index] == visits.max()
                        if temperature > 0:
                            assert row['move_selection'] == 'visit_temperature'
                            positive = visits > 0
                            weights = visits[positive].astype(np.float64) ** (1.0 / temperature)
                            weights /= weights.sum()
                            chosen_index = legal.index(row['chosen_action'])
                            positive_actions = [legal[i] for i in np.flatnonzero(positive)]
                            expected_probability = weights[positive_actions.index(row['chosen_action'])]
                            assert abs(float(row['move_sampling_probability']) - expected_probability) < 1e-6
                            sampled_temperatures.append(temperature)
                            sampled_probabilities.append(float(row['move_sampling_probability']))
                        else:
                            recent = row.get('root_recent')
                            expected_selection = ('root_recent_verified' if recent and recent['override']
                                                  else 'search_argmax')
                            assert row['move_selection'] == expected_selection
                            assert row['chosen_action'] == row['search_best_action']
                        search_best_matches += int(row['chosen_action'] == row['search_best_action'])
                        recorded_search_rows += 1
                    verify_recent_root_record(row)
                    expected = 1 if result == 3 else 2 if result == row['side'] + 1 else 0
                    assert row['outcome'] == expected
                    v = row['root_value']
                    assert np.isfinite(v) and -1 <= v <= 1
                    p = visits[visits > 0] / visits.sum()
                    entropy = float(-(p * np.log(p)).sum())
                    assert abs(entropy - row['root_entropy']) < 1e-6
                    values.append(v)
                    outcomes.append(row['outcome'] / 2)
                    features[hashlib.sha256(bytes.fromhex(row['features_hex'])).hexdigest()] += 1
                    top_shares.append(float(p.max()))
                    entropies.append(entropy)
                    coverage.append(float(np.count_nonzero(visits) / len(legal)))
                if ref:
                    ref.replay(header['seed'], header['moves'], result)
                    replayed += 1
                lengths.append(len(rows))
                results[result] += 1
                openings[header['moves'][0]] += 1
                trajectories[tuple(header['moves'])] += 1
            except Exception as exc:
                errors.append({'file': path.name, 'error': f'{type(exc).__name__}: {exc}'})
    finally:
        if ref:
            ref.close()
    if len(seeds) != len(lengths):
        errors.append({'file': '<dataset>', 'error': 'duplicate game seed'})
    if len(search_seeds) != len(lengths):
        errors.append({'file': '<dataset>', 'error': 'duplicate search seed'})
    def stats(x):
        return {'mean': float(np.mean(x)), 'min': float(np.min(x)), 'median': float(np.median(x)),
                'p90': float(np.quantile(x, .9)), 'max': float(np.max(x))} if x else None
    def entropy_bits(counter):
        total = sum(counter.values())
        return float(-sum((n / total) * np.log2(n / total) for n in counter.values())) if total else 0.0
    values, outcomes = np.asarray(values), np.asarray(outcomes)
    report = {
        'checked_at': datetime.now().astimezone().isoformat(), 'data': str(args.data),
        'snapshot_games': len(paths), 'valid_games': len(lengths), 'positions': len(values),
        'red_wins': results[1], 'black_wins': results[2], 'draws': results[3],
        'independent_cpu_replays': replayed, 'errors': errors,
        'compressed_bytes': sum(p.stat().st_size for p in paths), 'plies': stats(lengths),
        'unique_observations': len(features), 'duplicate_observation_fraction': 1-len(features)/len(values) if len(values) else None,
        'repeated_full_move_sequences': sum(n-1 for n in trajectories.values()),
        'simulation_budget_games': [
            {'opening_simulations': opening, 'later_simulations': later, 'games': count}
            for (opening, later), count in sorted(budget_counts.items())],
        'opening_moves': dict(openings), 'policy_top_share': stats(top_shares),
        'unique_game_seeds': len(seeds), 'unique_search_seeds': len(search_seeds),
        'unique_first_eight_ply_sequences': len(opening_prefixes),
        'first_eight_sequence_uniqueness_fraction': len(opening_prefixes) / len(lengths) if lengths else None,
        'first_move_entropy_bits': entropy_bits(openings),
        'sampled_opening_positions': len(sampled_temperatures),
        'sampled_opening_temperature': stats(sampled_temperatures),
        'sampled_action_probability': stats(sampled_probabilities),
        'chosen_move_matches_search_argmax_fraction': (search_best_matches / recorded_search_rows
                                                       if recorded_search_rows else None),
        'policy_visit_entropy': stats(entropies), 'legal_visit_coverage': stats(coverage),
        'root_value': stats(values.tolist()),
        'root_value_saturated_fraction': float(np.mean(np.abs(values) >= .99)) if len(values) else None,
        'root_value_result_brier': float(np.mean(((values+1)/2-outcomes)**2)) if len(values) else None,
        'model_sha256': plan['model_sha256'], 'engine_sha256': plan['engine_sha256'],
        'rulespec_sha256': plan['rulespec_sha256'],
        'limitations': ['Referee replay uses a separate CPU process of the project rules engine, not an independent rules implementation.',
                        'Root-value result Brier is descriptive on correlated self-play rows, not a held-out strength metric.',
                        'Visit-temperature move sampling diversifies the realized opening; the policy target remains the full root visit distribution.',
                        'No Dirichlet noise is mixed into root priors.'],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(args.out, report)
    print(json.dumps(report, indent=2))
    return int(bool(errors))


if __name__ == '__main__':
    raise SystemExit(main())
