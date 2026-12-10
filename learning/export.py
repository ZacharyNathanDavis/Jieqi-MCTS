"""Export a strict NBT3 checkpoint and verify changed-input ONNX parity."""
import argparse,shutil
from pathlib import Path
import numpy as np
import torch
from learning.common import ROOT,read,save,sha,output_path,lock,load_model
from learning.records import catalog,load_game,decode_features

def run(args):
    torch.set_num_threads(2);model,state=load_model(args.checkpoint,'cpu');model.eval()
    out=output_path(args.out)
    if (out/'bundle.json').exists():raise ValueError('Use a new export directory; existing model bundles are immutable')
    from jieqi_nbt3_network import NBT3Export,action_map,ARCHITECTURE
    export=NBT3Export(model,compact=False,sdpa_attention=True).eval()
    with lock(out):
        checkpoint=out/'checkpoint.pt';onnx_path=out/'network.onnx'
        shutil.copy2(args.checkpoint,checkpoint)
        board=torch.zeros(1,18,10,9);globals_=torch.zeros(1,20)
        torch.onnx.export(export,(board,globals_),str(onnx_path),opset_version=17,dynamo=False,
            input_names=['board','global_features'],output_names=['value_probability','policy_logits'],
            dynamic_axes={'board':{0:'batch'},'global_features':{0:'batch'},'value_probability':{0:'batch'},'policy_logits':{0:'batch'}})
        import onnx,onnxruntime as ort
        onnx.checker.check_model(onnx.load(str(onnx_path)))
        options=ort.SessionOptions();options.intra_op_num_threads=2
        session=ort.InferenceSession(str(onnx_path),sess_options=options,providers=['CPUExecutionProvider'])
        samples=[]
        if args.data:
            manifest=catalog(args.data)
            for entry in manifest['games'][:3]:
                rows=load_game(args.data/entry['path'])['positions']
                for row in [rows[0],rows[len(rows)//2],rows[-1]]:samples.append(decode_features(row['features_hex']))
        if not samples:
            rng=np.random.default_rng(20261210)
            for _ in range(5):
                b=np.zeros((18,10,9),np.float32);kinds=rng.integers(0,18,size=(10,9))
                for channel in range(16):b[channel]=(kinds==channel)
                b[16]=np.linspace(-1,1,10)[:,None];b[17]=np.linspace(-1,1,9)[None,:]
                samples.append((b,rng.random(20,dtype=np.float32)))
        checks=[]
        for count in sorted({1,min(3,len(samples)),len(samples)}):
            b=np.stack([s[0] for s in samples[:count]]);g=np.stack([s[1] for s in samples[:count]])
            with torch.inference_mode():pv,pp=model(torch.from_numpy(b),torch.from_numpy(g))
            ov,op=session.run(None,{'board':b,'global_features':g});op=op[:,action_map()]
            dv=float(np.max(np.abs(pv.numpy().reshape(-1)-ov.reshape(-1))));dp=float(np.max(np.abs(pp.numpy()-op)))
            if dv>2e-5 or dp>2e-4 or not np.isfinite(op).all():raise ValueError(f'Export parity failed: value={dv}, logits={dp}')
            checks.append(dict(batch=count,value_max_abs=dv,policy_logits_max_abs=dp))
        original=read(ROOT/'PUBLISHED_NETWORK.json')
        bundle=dict(schema='jieqi_model_bundle_v1',id='NBT3_candidate_'+sha(checkpoint)[:12],architecture=ARCHITECTURE,
            checkpoint='checkpoint.pt',onnx='network.onnx',checkpoint_sha256=sha(checkpoint),network_sha256=sha(onnx_path),
            rulespec_sha256=original['rulespec_sha256'],inference_parameters=sum(p.numel() for p in model.parameters()),
            export_validation=dict(status='PASS',provider='CPUExecutionProvider',changed_inputs=checks),
            training_step=state.get('step'),training_epoch=state.get('epoch'),production_promoted=False)
        save(out/'bundle.json',bundle)
        print(__import__('json').dumps(bundle,indent=2))
    return bundle

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--data',type=Path)
    run(p.parse_args())
