"""Cleanly compile the isolated quality candidate with matching headers/objects."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import subprocess

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
BUILD=HERE/'build';BUILD.mkdir(exist_ok=True)
SRC=HERE/'source'
ORT=ROOT/'search/third_party/onnxruntime'
REF=ROOT/'search/third_party/abj_rule_reference'
compiler=Path(r'C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat')
flags='/nologo /std:c++20 /O2 /EHsc /utf-8 /W3 '+ ' '.join(f'/I"{SRC/d}"' for d in ['core','engine','information','vendor'])+f' /I"{ORT/"include"}"'
core=['core_board','core_game','core_movegen','core_rules','core_rulespec','core_types','core_abj_rule_state',
      'information_belief_state','information_belief_updater','information_consistency','information_observation','information_sampler',
      'engine_belief_mcts','engine_onnx_evaluator','engine_tensor_builder','engine_network_input_v2','engine_reveal_bias']
all_objects=' '.join(f'"{BUILD/(s+".obj")}"' for s in core)
libraries=' '.join(f'"{REF/(s+".obj")}"' for s in ['bitboard','position','movegen','uci_minimal'])+f' "{ORT/"lib/onnxruntime_cuda.lib"}"'
lines=['@echo off',f'call "{compiler}" >nul || exit /b 1']
parser=argparse.ArgumentParser();parser.add_argument('--incremental',action='store_true');args=parser.parse_args()
for stem in core:
    directory,name=stem.split('_',1)
    object_path=BUILD/(stem+'.obj')
    dependencies=[SRC/directory/(name+'.cpp'),*SRC.rglob('*.h'),*SRC.rglob('*.inc')]
    if args.incremental and object_path.exists() and object_path.stat().st_mtime>=max(p.stat().st_mtime for p in dependencies):continue
    extra='/DNDEBUG /DNO_PREFETCH /DUSE_PEXT /DUSE_POPCNT' if stem=='core_abj_rule_state' else ''
    lines.append(f'cl {flags} {extra} /c "{SRC/directory/(name+".cpp")}" /Fo:"{BUILD/(stem+".obj")}" || exit /b 1')
for suffix,define in [('', ''),('_test','/DJIEQI_GRAPH_UNIT_TESTS')]:
    target=BUILD/("engine_is_mcts"+suffix+".obj")
    if args.incremental and target.exists() and target.stat().st_mtime>=max(p.stat().st_mtime for p in (SRC/'engine').glob('*') if p.suffix in ('.h','.cpp','.inc')):
        continue
    lines.append(f'cl {flags} {define} /c "{SRC/"engine/is_mcts.cpp"}" /Fo:"{BUILD/("engine_is_mcts"+suffix+".obj")}" || exit /b 1')
def link(source,stem,extra=''):
    lines.append(f'cl {flags} "{source}" {extra} {all_objects} {libraries} /Fo:"{BUILD/(stem+".obj")}" /Fe:"{BUILD/(stem+".exe")}" || exit /b 1')
link(SRC/'selfplay/jieqi_uci.cpp','jieqi_root_policy',f'"{BUILD/"engine_is_mcts.obj"}"')
link(HERE/'probe.cpp','probe',f'"{BUILD/"engine_is_mcts.obj"}"')
fixture=(ROOT/'search/tests/graph_chance_unit.cpp').read_text(encoding='utf-8').replace('"../source/', '"'+SRC.as_posix()+'/')
(HERE/'graph_chance_unit.cpp').write_text(fixture,encoding='utf-8')
link(HERE/'graph_chance_unit.cpp','graph_chance_unit',f'"{BUILD/"engine_is_mcts_test.obj"}"')
lines.append(f'cl {flags} "{HERE/"test_quality.cpp"}" /Fo:"{BUILD/"test_quality.obj"}" /Fe:"{BUILD/"test_quality.exe"}" || exit /b 1')
lines.append(f'"{BUILD/"test_quality.exe"}" || exit /b 1')
lines.append(f'cl {flags} "{HERE/"test_halving.cpp"}" /Fo:"{BUILD/"test_halving.obj"}" /Fe:"{BUILD/"test_halving.exe"}" || exit /b 1')
lines.append(f'"{BUILD/"test_halving.exe"}" || exit /b 1')
command=HERE/'build.cmd';command.write_text('\n'.join(lines)+'\n',encoding='utf-8')
with (HERE/'build.log').open('w',encoding='utf-8') as log:
    result=subprocess.run(['cmd','/c',str(command)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
for path in (ORT/'lib').glob('onnxruntime*.dll'):
    destination=BUILD/path.name
    if not destination.exists():os.link(path,destination)
if result.returncode:
    print((HERE/'build.log').read_text(encoding='utf-8',errors='replace')[-8000:]);raise SystemExit(result.returncode)
receipt=dict(source={str(p.relative_to(SRC)):hashlib.sha256(p.read_bytes()).hexdigest() for p in SRC.rglob('*') if p.is_file()},
    executables={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in BUILD.glob('*.exe')})
(HERE/'build_identity.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8')
print('PASS clean candidate build and quality unit tests',flush=True)
