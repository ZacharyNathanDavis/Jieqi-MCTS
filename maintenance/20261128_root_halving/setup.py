"""Create an independent source copy; never overwrite parent or production."""
from pathlib import Path
import hashlib
import json
import shutil

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
PARENT=HERE.parent/'20261128_search_policy_weights'

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

if __name__=='__main__':
    assert not (HERE/'source').exists(), 'source already initialized'
    shutil.copytree(PARENT/'source',HERE/'source')
    for name in ('build.py','probe.cpp','test_quality.cpp'):
        shutil.copy2(PARENT/name,HERE/name)
    protected=json.loads((HERE.parent/'20261128_search_quality_implementation/protected_before.json').read_text())
    assert all(sha(ROOT/p)==s for p,s in protected.items())
    (HERE/'protected_before.json').write_text(json.dumps(protected,indent=2)+'\n')
    (HERE/'parent_identity.json').write_text(json.dumps(dict(
        build_identity_sha256=sha(PARENT/'build_identity.json'),
        probe_sha256=sha(PARENT/'build/probe.exe'),
        source={str(p.relative_to(PARENT/'source')):sha(p) for p in (PARENT/'source').rglob('*') if p.is_file()}),indent=2)+'\n')
    config=dict(algorithm='prior-leader reserved + Gumbel sampled candidates; Q-ranked sequential halving',
        faithful_full_gumbel_muzero=False,max_candidates=8,primary_budget=4096,rounds=3,
        stage_barrier='all issued leaves complete before elimination',
        root_temperature=1.0,internal_search='existing PUCT/GraphChance/recursive-Q',
        verification=False,separate_policy_counts=False,final_q_guard=False,
        only_root_scheduler_changes=True,worlds=1,batch=32,depth=16,
        new_holdout_games=[32,58,77,106,133,169,215,241],fractions=[.25,.55],
        model='ABJ epoch06 -> selfplay epoch01',
        model_sha256='2dd2295dafa203a4f088b3d5d2544b1f53ea93dab8789de4788e41d37b24846a',
        no_retuning_on_results=True,production_changed=False)
    (HERE/'parameters_locked.json').write_text(json.dumps(config,indent=2)+'\n')
    print('Independent source and parameters initialized')
