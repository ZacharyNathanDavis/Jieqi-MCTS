"""Actual SP1 base + untrained heads; CPU contracts and matched C++/TRT speed."""
import argparse,copy,json,os,re,statistics,subprocess,sys,time,shutil
from pathlib import Path

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'maintenance/20261129_inference_1ms'))
import common as c
from model import CONFIG,ReadoutCandidate,FrozenReadout,load_candidate
from network_model_factory import load_checkpoint_model,architecture_metadata
from merge_export import export_merged
import onnx
torch,np,ort=c.torch,c.np,c.ort
NAMES=['reference','action','action_value']


def lock():
    assert c.sha(c.CHECKPOINT)=='5d05aa1ea16ef153194daabd76d004e23c9be0a444bd9c28b1848e28535a2ee9'
    entry=c.read(ROOT/'SP1_SEARCH.json');prod=c.read(ROOT/'PRODUCTION.json')
    protected={str(ROOT/'BASELINE.json'):c.sha(ROOT/'BASELINE.json')}
    for pointer in [entry,prod]:
        for path_key,hash_key in [('onnx','network_sha256'),('checkpoint','checkpoint_sha256')]:
            assert c.sha(ROOT/pointer[path_key])==pointer[hash_key]
            protected[str(ROOT/pointer[path_key])]=pointer[hash_key]
    frozen=ROOT/'baselines/B20261119_epoch03_graphchance'
    for name,h in c.read(frozen/'SHA256SUMS.json').items():assert c.sha(frozen/name)==h
    plan=dict(base_checkpoint=str(c.CHECKPOINT),base_checkpoint_sha256=c.sha(c.CHECKPOINT),
        base_parameters=2542545,config=CONFIG,candidates=NAMES,physical_batch=32,logical_batch=32,
        backend='existing C++ evaluator, ORT1.20.2/TRT10.4 FP16/CUDA Graph/async/GPU2550 gather',
        export_recipe='exact old separate ONNX trunk + appended heads graph',
        reference_onnx_sha256=c.sha(c.HERE/'separate.onnx'),
        ffn_layout='separate for every candidate including matched reference',
        fixture=str(ROOT/'maintenance/20261125_nbt_cpp_e2e/observer_inputs.bin'),
        fixture_sha256=c.sha(ROOT/'maintenance/20261125_nbt_cpp_e2e/observer_inputs.bin'),
        benchmark=str(c.HERE/'build/benchmark.exe'),benchmark_sha256=c.sha(c.HERE/'build/benchmark.exe'),
        seed=2026120201,timing_head_weights='nonzero random output weights std=.01; base weights trained SP1',
        protected_sha256=protected,training_started=False,production_changed=False)
    if (HERE/'plan.json').exists():assert c.read(HERE/'plan.json')==plan
    else:c.save(HERE/'plan.json',plan)
    return plan


def prepare():
    plan=lock();torch.set_num_threads(2);board,global_=c.inputs();x=torch.from_numpy(board);g=torch.from_numpy(global_)
    blob=torch.load(c.CHECKPOINT,map_location='cpu',weights_only=False)
    base=load_checkpoint_model(blob,'cpu').eval();before={k:v.clone() for k,v in base.state_dict().items()};rows=[]
    options=ort.SessionOptions();options.intra_op_num_threads=2;options.inter_op_num_threads=1
    for name in NAMES:
        folder=HERE/name;folder.mkdir(exist_ok=True)
        if (folder/'export.json').exists():rows.append(c.read(folder/'export.json'));continue
        torch.manual_seed(plan['seed']);model=ReadoutCandidate(copy.deepcopy(base),name!='reference',name=='action_value').eval()
        with torch.no_grad():
            value,policy=model.forward_full(x[:7],g[:7]);pv,pp=base.forward_full(x[:7],g[:7])
            assert torch.equal(value,pv) and torch.equal(policy,pp),'Zero-initialized candidate must preserve P/V exactly'
        zero=model.checkpoint(trained=False,diagnostic_only=False,parent_sha256=plan['base_checkpoint_sha256'])
        torch.save(zero,folder/'initial.pt');reloaded=load_candidate(zero).eval()
        assert all(torch.equal(v,reloaded.state_dict()[k]) for k,v in model.state_dict().items())
        rejected=False
        try:architecture_metadata(zero)
        except ValueError:rejected=True
        assert rejected,'Unknown candidate must not masquerade as production NBT3'
        if model.action is not None:
            # No optimization step; real-input gradients verify the new P and Q
            # paths can train. Q is always labeled/masked by the future trainer.
            model.train();out=model.forward_training(x[:2],g[:2]);loss=out['policy'][:,[0,500,2000]].square().mean()+out['action_q'].square().mean()+out['value'].square().mean()
            loss.backward()
            assert model.action.policy.weight.grad.abs().sum()>0 and model.action.q.weight.grad.abs().sum()>0
            assert model.action.product_hidden.weight.grad.abs().sum()>0
            assert model.base.stem.weight.grad is not None and torch.isfinite(model.base.stem.weight.grad).all()
            if model.value_readout is not None:assert model.value_readout.output.weight.grad.abs().sum()>0
            model.zero_grad(set_to_none=True);model.eval()
        # A NONZERO branch must execute in the GPU speed graph.
        with torch.no_grad():
            if model.action is not None:
                model.action.policy.weight.normal_(0,.01);model.action.policy.bias.fill_(.007)
            if model.value_readout is not None:
                model.value_readout.output.weight.normal_(0,.01);model.value_readout.output.bias.fill_(.005)
        diagnostic=model.checkpoint(trained=False,diagnostic_only=True,parent_sha256=plan['base_checkpoint_sha256'])
        torch.save(diagnostic,folder/'diagnostic.pt')
        export=FrozenReadout(model);path=folder/'model.onnx'
        if name=='reference':shutil.copyfile(c.HERE/'separate.onnx',path)
        else:export_merged(model,c.HERE/'separate.onnx',path)
        graph=onnx.load(str(path));onnx.checker.check_model(graph)
        onnx.helper.set_model_props(graph,dict(architecture=model.architecture,new_heads_trained='false',diagnostic_only='true',
            source_checkpoint_sha256=c.sha(folder/'diagnostic.pt'),input='observer_v3_18x10x9_plus20',policy_output='full8100',
            inference_ffn_layout='separate',purpose='speed measurement; do not deploy or arena'))
        onnx.save(graph,str(path));session=ort.InferenceSession(str(path),options,providers=['CPUExecutionProvider']);checks=[]
        with torch.no_grad():
            for batch in [1,7,32]:
                expected=model.forward_full(x[:batch],g[:batch]);actual=session.run(None,dict(board=board[:batch],global_features=global_[:batch]))
                errors=[float(np.max(np.abs(t.numpy()-a))) for t,a in zip(expected,actual)]
                assert errors[0]<2e-5 and errors[1]<2e-4,(name,batch,errors)
                assert np.isfinite(actual[0]).all() and np.isfinite(actual[1]).all()
                assert actual[0].shape==(batch,) and actual[1].shape==(batch,8100)
                checks.append(dict(batch=batch,value_max_abs=errors[0],policy_max_abs=errors[1]))
            newv,newp=model.forward_full(x[:7],g[:7]);pv,pp=base.forward_full(x[:7],g[:7])
            if name!='reference':assert (newp-pp).abs().max()>1e-5
            if name=='action_value':assert (newv-pv).abs().max()>1e-5
            if model.action is not None:
                excluded=(model.base.full_to_compact<0)
                assert torch.equal(newp[:,excluded],pp[:,excluded]),'Geometry excluded logits must stay unchanged'
                assert len(model.action.source_ids)==2550
                # Expanded shape stays full8100, including low-prior candidates;
                # no top-K gate or hidden truth can choose which action is scored.
                assert model.forward_training(x[:1],g[:1])['action_q'].shape==(1,2550)
        assert all(torch.equal(v,model.base.state_dict()[k]) for k,v in before.items()),'Base tensors modified'
        count=sum(p.numel() for p in model.parameters());export_count=sum(p.numel() for p in export.parameters())
        row=dict(name=name,architecture=model.architecture,parameters=count,inference_parameters=export_count,
            added_parameters=count-plan['base_parameters'],base_trained=True,new_heads_trained=False,
            zero_initialized_pv_bitwise_equal=True,geometry_excluded_logits_unchanged=True,action_q_training_only=True,
            cpu_parity=checks,gradient_checks='real input backward, no optimizer update' if name!='reference' else 'reference',
            source_base_unchanged=True,checkpoint_sha256=c.sha(folder/'diagnostic.pt'),model_sha256=c.sha(path),
            onnx_nodes=len(graph.graph.node))
        c.save(folder/'export.json',row);rows.append(row);print('EXPORTED',name,count,checks,flush=True)
    c.save(HERE/'exports.json',dict(passed=True,candidates=rows));lock()


def environment(cache):
    env=os.environ.copy()
    for key in list(env):
        if key.startswith('JIEQI_'):env.pop(key)
    env.update(JIEQI_TRT_ASYNC='1',JIEQI_TRT_POLICY_GATHER='1',JIEQI_PIPELINE_PROFILE='0',
        JIEQI_TRT_ENGINE_CACHE_PATH=str(cache),JIEQI_TRT_TIMING_CACHE_PATH=str(HERE/'timing.cache'))
    return env


def runtime_paths(name):
    if name=='reference':return c.HERE/'separate.onnx',c.HERE/'ort_separate'
    return HERE/name/'model.onnx',HERE/name/'ort_cache'


def call(name,label,timeout=1200):
    model,cache=runtime_paths(name);cache.mkdir(exist_ok=True)
    proc=subprocess.run([str(c.HERE/'build/benchmark.exe'),str(model),str(c.read(HERE/'plan.json')['fixture']),str(HERE/f'{label}_{name}.bin')],
        cwd=ROOT,env=environment(cache),capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=timeout)
    (HERE/f'{label}_{name}.log').write_text(proc.stdout+proc.stderr,encoding='utf-8')
    if proc.returncode:raise RuntimeError('C++ benchmark failed '+name+' '+proc.stderr[-3000:])
    row=json.loads(next(line for line in proc.stdout.splitlines() if line.startswith('{')))
    row.update(name=name,label=label,model_sha256=c.sha(model));c.save(HERE/f'{label}_{name}.json',row)
    return row


def bench():
    lock();assert c.read(HERE/'exports.json')['passed'];rows=[]
    for name in NAMES:
        if not (HERE/f'preflight_{name}.json').exists():
            start=time.perf_counter();print('BUILD',name,flush=True);call(name,'preflight')
            print('READY',name,'build+preflight_seconds',time.perf_counter()-start,flush=True)
    for repeat in range(3):
        order=NAMES[repeat:]+NAMES[:repeat]
        if repeat%2:order=list(reversed(order))
        for name in order:
            label=f'timed_{repeat}'
            row=c.read(HERE/f'{label}_{name}.json') if (HERE/f'{label}_{name}.json').exists() else call(name,label,120)
            rows.append(row);c.save(HERE/'timing_progress.json',rows);print(row,flush=True)
    medians={name:{key:statistics.median(r[key] for r in rows if r['name']==name) for key in ['p50_ms','p90_ms']} for name in NAMES}
    c.save(HERE/'timings.json',dict(rows=rows,medians=medians,full_cpp_call=True,batch=32,changed_inputs=True,
        initialization_and_build_excluded=True,relative_overhead={name:medians[name]['p50_ms']/medians['reference']['p50_ms']-1 for name in NAMES}))


def verify():
    lock();times=c.read(HERE/'timings.json');results=[];engines=[]
    logger=c.trt.Logger(c.trt.Logger.ERROR);runtime=c.trt.Runtime(logger)
    for name in NAMES:
        arrays=[np.fromfile(HERE/f'timed_{i}_{name}.bin',dtype='<f4').reshape(32,2551) for i in range(3)]
        assert all(np.isfinite(a).all() for a in arrays) and all(np.array_equal(arrays[0],a) for a in arrays[1:])
        model,cache=runtime_paths(name)
        proc=subprocess.run([str(c.HERE.parent/'20261127_nbt3_epoch03_pika/compact_replay.exe'),str(model),
            str(ROOT/'search/experiments/tensorrt_production_20261118/observer_inputs.bin'),
            str(ROOT/'search/experiments/tensorrt_production_20261118/observer_legal.bin')],
            cwd=ROOT,env=environment(cache),capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=240)
        text=proc.stdout+proc.stderr;(HERE/f'{name}_replay.log').write_text(text,encoding='utf-8')
        row=dict(name=name,passed=proc.returncode==0 and 'PASS changed-input CUDA Graph replay' in text,
            utility_max_abs=max(map(float,re.findall(r'value_max_abs=([\d.eE+-]+)',text)),default=None),
            legal_prior_max_abs=max(map(float,re.findall(r'legal_prior_max_abs=([\d.eE+-]+)',text)),default=None),
            legal_argmax_mismatches=sum(map(int,re.findall(r'legal_argmax_mismatches=(\d+)',text))))
        results.append(row);c.save(HERE/'replay_progress.json',results);print('REPLAY',row,flush=True)
        paths=list(cache.glob('*.engine'));assert len(paths)==1
        engine=runtime.deserialize_cuda_engine(paths[0].read_bytes());assert engine
        info=engine.create_engine_inspector().get_engine_information(c.trt.LayerInformationFormat.JSON)
        (HERE/f'{name}_trt_layers.json').write_text(info,encoding='utf-8')
        engines.append(dict(name=name,engine_sha256=c.sha(paths[0]),layers=engine.num_layers,fused_mha=info.count('gemm_mha_v2'),aux_streams=engine.num_aux_streams))
        del engine
    c.save(HERE/'verification.json',dict(passed=all(r['passed'] for r in results),replay=results,engines=engines,
        candidate_weights_not_trained=True,optimizer_updates=0,source_protection_verified=True,
        production_changed=False,max_gpu_jobs_at_once=1,training_started=False))
    print('VERIFIED',engines,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['prepare','bench','verify']);args=parser.parse_args()
    globals()[args.phase]()
