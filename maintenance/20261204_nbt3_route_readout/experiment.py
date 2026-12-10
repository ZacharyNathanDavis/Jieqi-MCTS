"""Two bounded geometry-aware candidates; actual fixed32 C++ timing only."""
import argparse,copy,json,os,re,shutil,statistics,subprocess,sys,time
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'maintenance/20261129_inference_1ms'));import common as c
sys.path.insert(0,str(ROOT/'maintenance/20261204_nbt3_fusion'));import clean_compile as prior
from expanded_model import ExpandedReadout,CONFIGS,load,route_matrix
from merge_export import export_merged
from network_model_factory import load_checkpoint_model,architecture_metadata
import onnx
RUNTIME=Path('D:/JieqiRouteReadout_20261204')
NAMES=['full_reference',*CONFIGS]


def paths(name):
    if name=='full_reference':return prior.RUNTIME/'clean_action_value/model.onnx',prior.RUNTIME/'clean_action_value/cache'
    return RUNTIME/name/'model.onnx',RUNTIME/name/'cache'


def env(cache):
    value=prior.previous.environment(cache);value['JIEQI_TRT_TIMING_CACHE_PATH']=str(cache.parent/'timing');return value


def prepare():
    guards=prior.previous.protect();c.torch.set_num_threads(2);board,g=c.inputs();x=c.torch.from_numpy(board);global_=c.torch.from_numpy(g)
    base=load_checkpoint_model(c.torch.load(c.CHECKPOINT,map_location='cpu',weights_only=False),'cpu').eval()
    original={k:v.clone() for k,v in base.state_dict().items()};rows=[];opts=c.ort.SessionOptions();opts.intra_op_num_threads=2;opts.inter_op_num_threads=1
    for name in CONFIGS:
        folder=HERE/name;folder.mkdir(exist_ok=True);runtime=RUNTIME/name;runtime.mkdir(parents=True,exist_ok=True)
        c.torch.manual_seed(2026120401);model=ExpandedReadout(copy.deepcopy(base),name).eval()
        # Geometry invariants: source/target excluded, horse/elephant path and
        # file/rank paths mirror with full action permutation.
        actions=prior.previous.c.read(ROOT/'search/tools/jieqi_action_map2550.json')['compact_to_source90_target90']
        matrix=model.action.route_matrix.numpy();lookup={a:i for i,a in enumerate(actions)}
        mirror=lambda sq:sq//9*9+8-sq%9
        for i,a in enumerate(actions):
            source,target=divmod(a,90);assert matrix[source,i]==0 and matrix[target,i]==0
            reflected=lookup[mirror(source)*90+mirror(target)]
            assert c.np.array_equal(matrix[:,i],matrix[c.np.array([mirror(sq) for sq in range(90)]),reflected])
        with c.torch.no_grad():
            v,p=model.forward_full(x[:7],global_[:7]);bv,bp=base.forward_full(x[:7],global_[:7])
            assert c.torch.equal(v,bv) and c.torch.equal(p,bp)
        initial=model.checkpoint(trained=False,diagnostic_only=False,parent_sha256=c.sha(c.CHECKPOINT))
        c.torch.save(initial,folder/'initial.pt');reloaded=load(initial)
        assert all(c.torch.equal(t,reloaded.state_dict()[key]) for key,t in model.state_dict().items())
        try:architecture_metadata(initial)
        except ValueError:pass
        else:raise AssertionError('Unknown candidate accepted as production architecture')
        # Nonzero output weights ensure all added branches execute for speed.
        with c.torch.no_grad():
            model.action.policy.weight.normal_(0,.01);model.action.policy.bias.fill_(.007)
            model.value_readout.output.weight.normal_(0,.01);model.value_readout.output.bias.fill_(.005)
        out=model.forward_training(x[:2],global_[:2]);loss=out['policy'][:,[0,500,2000]].square().mean()+out['action_q'].square().mean()+out['value'].square().mean();loss.backward()
        assert model.action.route_projection.weight.grad.abs().sum()>0 and model.action.route_hidden.weight.grad.abs().sum()>0
        assert model.value_readout.output.weight.grad.abs().sum()>0;model.zero_grad(set_to_none=True)
        c.torch.save(model.checkpoint(trained=False,diagnostic_only=True,parent_sha256=c.sha(c.CHECKPOINT)),folder/'diagnostic.pt')
        export_merged(model,c.HERE/'separate.onnx',folder/'model.onnx');graph=onnx.load(str(folder/'model.onnx'));onnx.checker.check_model(graph)
        session=c.ort.InferenceSession(str(folder/'model.onnx'),opts,providers=['CPUExecutionProvider']);checks=[]
        with c.torch.no_grad():
            for batch in [1,7,32]:
                expected=model.forward_full(x[:batch],global_[:batch]);actual=session.run(None,dict(board=board[:batch],global_features=g[:batch]))
                errors=[float(abs(a.numpy()-b).max()) for a,b in zip(expected,actual)]
                assert errors[0]<2e-5 and errors[1]<3e-4,errors;checks.append(dict(batch=batch,errors=errors))
        target,cache=paths(name);shutil.copyfile(folder/'model.onnx',target);cache.mkdir(exist_ok=True)
        timing=runtime/'timing';timing.mkdir(exist_ok=True)
        for p in (prior.RUNTIME/'clean_action_value/timing').glob('*.timing'):shutil.copyfile(p,timing/p.name)
        count=sum(p.numel() for p in model.parameters());row=dict(name=name,config=CONFIGS[name],parameters=count,
            additional_to_NBT3=count-2542545,model_sha256=c.sha(target),checkpoint_sha256=c.sha(folder/'diagnostic.pt'),
            cpu_parity=checks,route_mirror_and_endpoint_checks=True,nonzero_gradients=True,zero_initial_PV_bitwise_identical=True,
            new_heads_untrained=True,source_trunk_unchanged=True)
        rows.append(row);print('PREPARED',row,flush=True)
    assert all(c.torch.equal(v,original[k]) for k,v in base.state_dict().items())
    c.save(HERE/'exports.json',rows);c.save(HERE/'plan.json',dict(guards=guards,physical_batch=32,logical_batch=32,
        user_latency_budget_ms=3.,budget_note='report p50 and p90; no promise of hard per-call worst case',
        candidates=list(CONFIGS),source_checkpoint_sha256=c.sha(c.CHECKPOINT),training_started=False,production_changed=False))


def call(name,label):
    model,cache=paths(name);start=time.monotonic();p=subprocess.run([str(prior.previous.BENCH),str(model),str(prior.previous.FIXTURE),str(HERE/f'{label}_{name}.bin')],
        cwd=ROOT,env=env(cache),capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=900)
    text=p.stdout+p.stderr;(HERE/f'{label}_{name}.log').write_text(text,encoding='utf-8');assert p.returncode==0,text[-2000:]
    row=json.loads(next(line for line in p.stdout.splitlines() if line.startswith('{')));row.update(name=name,label=label,process_seconds=time.monotonic()-start)
    print('BENCH',row,flush=True);return row


def inspect(name):
    model,cache=paths(name);plans=list(cache.glob('*.engine'));assert len(plans)==1,plans
    logger=c.trt.Logger(c.trt.Logger.ERROR);runtime=c.trt.Runtime(logger);engine=runtime.deserialize_cuda_engine(plans[0].read_bytes());assert engine
    info=engine.create_engine_inspector().get_engine_information(c.trt.LayerInformationFormat.JSON);(HERE/f'{name}_layers.json').write_text(info,encoding='utf-8')
    row=dict(name=name,layers=engine.num_layers,fused_mha=info.count('gemm_mha_v2'),engine_sha256=c.sha(plans[0]),model_sha256=c.sha(model))
    print('ENGINE',row,flush=True);return row


def bench():
    prior.previous.protect();engines=[]
    for name in NAMES:call(name,'preflight');engines.append(inspect(name))
    c.save(HERE/'engines.json',engines);rows=[]
    for repeat in range(3):
        order=NAMES[repeat:]+NAMES[:repeat]
        if repeat%2:order.reverse()
        for name in order:
            row=call(name,f'timed_{repeat}');rows.append(row);c.save(HERE/'timing_progress.json',rows)
    medians={name:{key:statistics.median(row[key] for row in rows if row['name']==name) for key in ['p50_ms','p90_ms']} for name in NAMES}
    for name,row in medians.items():
        row['fused_mha']=next(e['fused_mha'] for e in engines if e['name']==name)
        row['p50_under_3ms']=row['p50_ms']<=3.;row['p90_under_3ms']=row['p90_ms']<=3.
    c.save(HERE/'timings.json',dict(rows=rows,medians=medians,engines=engines));print('MEDIANS',medians,flush=True)


def verify():
    checks=[]
    for name in NAMES:
        model,cache=paths(name);arrays=[c.np.fromfile(HERE/f'timed_{i}_{name}.bin',dtype='<f4').reshape(32,2551) for i in range(3)]
        assert all(c.np.isfinite(a).all() for a in arrays) and all(c.np.array_equal(arrays[0],a) for a in arrays[1:])
        p=subprocess.run([str(prior.previous.REPLAY),str(model),str(ROOT/'search/experiments/tensorrt_production_20261118/observer_inputs.bin'),
            str(ROOT/'search/experiments/tensorrt_production_20261118/observer_legal.bin')],cwd=ROOT,env=env(cache),capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=180)
        text=p.stdout+p.stderr;(HERE/f'{name}_replay.log').write_text(text,encoding='utf-8')
        row=dict(name=name,passed=p.returncode==0 and 'PASS changed-input CUDA Graph replay' in text,
            utility_max_abs=max(map(float,re.findall(r'value_max_abs=([\d.eE+-]+)',text)),default=None),
            legal_prior_max_abs=max(map(float,re.findall(r'legal_prior_max_abs=([\d.eE+-]+)',text)),default=None),
            legal_argmax_mismatches=sum(map(int,re.findall(r'legal_argmax_mismatches=(\d+)',text))))
        checks.append(row);print('REPLAY',row,flush=True)
    guards=prior.previous.protect();c.save(HERE/'verification.json',dict(passed=all(r['passed'] for r in checks),checks=checks,guards=guards,
        optimizer_steps=0,production_unchanged=True,cloud_untouched=True,new_head_weights_untrained=True))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','bench','verify']);a=p.parse_args();globals()[a.phase]()
