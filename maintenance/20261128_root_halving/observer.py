"""Distinct actual deals, identical observation and search seed, same schedule."""
import json
import subprocess
import experiment as e

args=[str(e.HERE/'build/jieqi_root_policy.exe'),'--model',str(e.MODEL),'--rulespec',str(e.RULES),
      '--network-v2','--graph-chance','--worlds','1','--sims','257','--graph-depth','8',
      '--batch-rounds','32','--graph-recursive-q','--graph-contract-checks','--root-halving',
      '--quality-diagnostics','--cpu','--temp','0']
commands=['uci','isready']
for seed in (101,202):commands += [f'jqseed {seed}','jqtruefen','jieqifen red','jqsearchseed 777','jqdecide']
commands+=['quit']
p=subprocess.run(args,input='\n'.join(commands)+'\n',capture_output=True,text=True,encoding='utf-8',
    errors='replace',env=e.env(cpu=True),cwd=e.ROOT,timeout=300)
(e.HERE/'observer.log').write_text(p.stdout+p.stderr,encoding='utf-8');assert p.returncode==0,p.stderr[-3000:]
fens=[line[4:] for line in p.stdout.splitlines() if line.startswith('fen ')]
assert len(fens)==4 and fens[0]!=fens[2] and fens[1]==fens[3]
blocks=[];current=None
for line in p.stdout.splitlines():
    if line.startswith('searchkey '):current=[]
    elif current is not None and line.startswith(('rootstat ','rootquality ','bestmove ')):
        current.append(line)
        if line.startswith('bestmove '):blocks.append(current);current=None
assert len(blocks)==2 and blocks[0]==blocks[1]
stages=[json.loads(line[len('rootshalving '):]) for line in p.stderr.splitlines() if line.startswith('rootshalving ')]
assert stages and len(stages)%2==0 and stages[:len(stages)//2]==stages[len(stages)//2:]
assert stages[-1]['completed']==257
e.save(e.HERE/'observer.json',dict(passed=True,model_sha256=e.sha(e.MODEL),executable_sha256=e.sha(e.HERE/'build/jieqi_root_policy.exe'),distinct_true_deals=True,
    same_observation=True,identical_roots_and_choice=True,identical_candidate_phases=True,root_simulations=257))
print('PASS observer-only root halving, same phases/N/Q/chosen move')
