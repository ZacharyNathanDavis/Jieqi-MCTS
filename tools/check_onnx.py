"""Compare the shipped ONNX and PT on changed observer inputs, CPU only."""
from pathlib import Path
import hashlib,json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'search/tools'))
def main():
    import numpy as np,torch,onnxruntime as ort
    from jieqi_nbt3_network import JieqiNBT3,action_map
    try:from numpy._core.multiarray import scalar
    except ImportError:from numpy.core.multiarray import scalar
    identity=json.loads((ROOT/'PUBLISHED_NETWORK.json').read_text(encoding='utf-8'))
    for key,expected in [('checkpoint','checkpoint_sha256'),('onnx','network_sha256')]:
        if hashlib.sha256((ROOT/identity[key]).read_bytes()).hexdigest()!=identity[expected]:raise ValueError('Artifact identity mismatch')
    allowed=[scalar,np.dtype]+[type(np.dtype(t)) for t in ['float16','float32','float64','int32','int64']]
    with torch.serialization.safe_globals(allowed):blob=torch.load(ROOT/identity['checkpoint'],map_location='cpu',weights_only=True)
    torch.set_num_threads(2);torch.manual_seed(20261210)
    model=JieqiNBT3().eval();model.load_state_dict(blob['state_dict'])
    opts=ort.SessionOptions();opts.intra_op_num_threads=2
    session=ort.InferenceSession(str(ROOT/identity['onnx']),sess_options=opts,providers=['CPUExecutionProvider'])
    errors=[]
    for batch in [1,3]:
        board=torch.zeros(batch,18,10,9);kinds=torch.randint(0,18,(batch,10,9))
        for i in range(16):board[:,i]=(kinds==i).float()
        board[:,16]=torch.linspace(-1,1,10)[:,None];board[:,17]=torch.linspace(-1,1,9)[None,:]
        globals=torch.rand(batch,20)
        with torch.inference_mode():value,policy=model(board,globals)
        values=session.run(None,{session.get_inputs()[0].name:board.numpy(),session.get_inputs()[1].name:globals.numpy()})
        actual_v=np.asarray(values[0]).reshape(batch);actual_p=np.asarray(values[1])[:,action_map()]
        dv=float(np.max(np.abs(actual_v-value.numpy())));dp=float(np.max(np.abs(actual_p-policy.numpy())))
        if dv>2e-5 or dp>2e-4:raise ValueError(f'ONNX/PT mismatch: value={dv} policy={dp}')
        errors.append(dict(batch=batch,value_max_abs=dv,logits_max_abs=dp))
    print(json.dumps(dict(status='PASS',provider='CPUExecutionProvider',changed_inputs=errors,weights_changed=False),indent=2))
if __name__=='__main__':main()
