"""Reuse verified V2 games and their bound extras without replaying any search."""
import argparse
import copy
from pathlib import Path

from make_dataset import load_lines, write_lines
from tactical_targets import counters, tactical_targets
from trace_data import HERE, need, read, save, sha


def upgrade(source, output):
    source = Path(source).resolve()
    output = Path(output).resolve()
    m = read(source)
    build = read(HERE / 'build.json')
    need(m['schema'] == 'abj_teacher_dataset_extensions_v2', 'Only explicit V2 datasets can be upgraded')
    need(m['data_contract_status'] == 'validated' and m['whole_deal_split_preserved'], 'Unvalidated V2 source')
    need(m['source_identity'] == build['source_identity'], 'Native source identity differs')
    need(sha(Path(m['collection']) / 'manifest.json') == m['collection_manifest_sha256'], 'Original collection changed')
    need(sha(Path(m['collection']) / 'plan.json') == m['plan_sha256'], 'Original collection plan changed')
    need(not output.exists(), 'Dataset output must be new')
    output.mkdir(parents=True)
    entries = []
    all_counts = None
    for entry in m['entries']:
        path = source.parent / entry['path']
        need(sha(path) == entry['sha256'], 'V2 sample changed')
        header, *rows = load_lines(path)
        need(len(rows) == entry['rows'], 'V2 row count differs')
        header = dict(header, schema='abj_teacher_samples_tactics_v3',
                      previous_samples_sha256=entry['sha256'])
        for row in rows:
            need(row['schema'] == 'abj_branch_teacher_extensions_v2' and row['observer_view_verified'], 'Unverified V2 actor')
            need(row['game_seed'] == entry['game_seed'] and row['split'] == entry['split'], 'V2 split identity differs')
            row['schema'] = 'abj_branch_teacher_tactics_v3'
            row['tactical_supervision'] = tactical_targets(row.get('root_extras', []), row['features_hex'],
                                                          row['side'], actual_root=row['sample_kind'] == 'actual_root')
        counts = counters(rows)
        if all_counts is None:
            all_counts = dict.fromkeys(counts, 0)
        for key, value in counts.items():
            all_counts[key] += value
        dest = output / entry['path']
        write_lines(dest, [header, *rows])
        entries.append(dict(entry, sha256=sha(dest), previous_samples_sha256=entry['sha256']))
    result = copy.deepcopy(m)
    result.update(schema='abj_teacher_dataset_tactics_v3', entries=entries,
                  previous_dataset=dict(manifest=str(source), sha256=sha(source)),
                  training_started=False, **all_counts)
    result['added_supervision'] += ['weak_SEE_exchange', 'weak_dark_expected_loss']
    save(output / 'manifest.json', result)
    print('UPGRADED', m['rows'], 'rows', all_counts, flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    upgrade(args.source, args.output)
