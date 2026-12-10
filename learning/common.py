"""Artifact identities, durable writes and protected output paths."""
import contextlib,hashlib,json,os,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'search/tools'))

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(4*1024**2),b''):h.update(block)
    return h.hexdigest()

def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))

def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+f'.{os.getpid()}.tmp')
    with temp.open('w',encoding='utf-8',newline='\n') as f:
        json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    os.replace(temp,path)

def object_sha(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def output_path(path):
    path=Path(path).resolve()
    if path==ROOT or (path.is_relative_to(ROOT) and not any(path.is_relative_to(ROOT/name) for name in ['.runtime','runs'])):
        raise ValueError('Use runs/, .runtime/, or a new external directory for generated data; source/model/baseline paths are protected')
    if 'baselines' in path.parts:raise ValueError('Frozen baseline output is forbidden')
    return path

@contextlib.contextmanager
def lock(folder):
    """OS-held exclusive lock releases on crash; the lock file may persist."""
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    with (folder/'run.lock').open('a+b') as f:
        f.seek(0);f.write(b'0');f.flush();f.seek(0)
        try:
            if os.name=='nt':
                import msvcrt
                msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError:raise RuntimeError('Another process owns this output directory') from None
        try:yield
        finally:
            f.seek(0)
            if os.name=='nt':msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)
            else:fcntl.flock(f,fcntl.LOCK_UN)

def selected_model(bundle=None):
    from runtime.engine import identity
    meta=identity(bundle)
    for key,checksum in [('checkpoint','checkpoint_sha256'),('onnx','network_sha256')]:
        path=ROOT/meta[key]
        if sha(path)!=meta[checksum]:raise ValueError('Model identity mismatch: '+key)
    return meta

def load_checkpoint(path):
    import torch,numpy as np
    try:from numpy._core.multiarray import scalar
    except ImportError:from numpy.core.multiarray import scalar
    allowed=[scalar,np.dtype]+[type(np.dtype(t)) for t in ['float16','float32','float64','int32','int64']]
    with torch.serialization.safe_globals(allowed):return torch.load(path,map_location='cpu',weights_only=True)

def load_model(path,device='cpu'):
    from jieqi_nbt3_network import JieqiNBT3,ARCHITECTURE,CONFIG
    state=load_checkpoint(path)
    if state.get('architecture')!=ARCHITECTURE or state.get('model_config')!=CONFIG:raise ValueError('Expected the published SP1/NBT3 architecture')
    model=JieqiNBT3();model.load_state_dict(state['state_dict'],strict=True)
    return model.to(device),state

def device_name(requested):
    import torch
    if requested=='auto':return 'cuda' if torch.cuda.is_available() else 'cpu'
    if requested=='cuda' and not torch.cuda.is_available():raise ValueError('CUDA unavailable')
    return requested

def fields(line):return dict(x.split('=',1) for x in line.split()[1:] if '=' in x)
def first(lines,prefix):return next((x for x in lines if x.startswith(prefix)),None)
def now():return time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())
