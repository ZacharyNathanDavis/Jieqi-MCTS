"""Verified native SP1 launch and serialized text protocol, with explicit backends."""
from pathlib import Path
import hashlib,json,os,queue,re,shutil,subprocess,sys,threading,time
ROOT=Path(__file__).resolve().parents[1]

def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def runtime_dir():
    path=Path(os.environ.get('JIEQI_DATA_DIR',ROOT/'.runtime')).resolve()
    path.mkdir(parents=True,exist_ok=True);return path

def identity(bundle=None):
    path=Path(bundle).resolve() if bundle else ROOT/'PUBLISHED_NETWORK.json'
    meta=json.loads(path.read_text(encoding='utf-8'))
    if bundle:
        if meta.get('schema')!='jieqi_model_bundle_v1':raise ValueError('Unsupported model bundle')
        for key in ('onnx','checkpoint'):
            meta[key]=str((path.parent/meta[key]).resolve())
    return meta

def dll_paths():
    import onnxruntime
    paths=[Path(onnxruntime.__file__).parent/'capi',Path(sys.executable).parent]
    try:
        import torch
        paths.append(Path(torch.__file__).parent/'lib')
    except ImportError:pass
    import site
    for parent in site.getsitepackages():
        paths.extend(Path(parent).glob('nvidia/*/lib'))
        paths.extend(Path(parent).glob('nvidia/*/bin'))
    extra=os.environ.get('JIEQI_TENSORRT_LIB','')
    if extra:paths.append(Path(extra))
    return [str(p) for p in paths if p.is_dir()]

def launch_config(device='auto',sims=10000000,movetime=1000,bundle=None):
    if device not in {'auto','cpu','cuda','tensorrt'}:raise ValueError('Unknown device '+device)
    import onnxruntime as ort
    providers=ort.get_available_providers()
    if device=='auto':
        try:
            import torch
            device='cuda' if torch.cuda.is_available() and 'CUDAExecutionProvider' in providers else 'cpu'
        except ImportError:device='cpu'
    if device=='cuda' and 'CUDAExecutionProvider' not in providers:
        raise RuntimeError('CUDA requested but this ONNX Runtime has no CUDA provider. Install requirements-gpu.txt.')
    if device=='tensorrt' and 'TensorrtExecutionProvider' not in providers:
        raise RuntimeError('TensorRT requested but this ONNX Runtime has no TensorRT provider. Install requirements-gpu.txt and TensorRT 10 libraries.')
    meta=identity(bundle);model=ROOT/meta['onnx'];rules=ROOT/'configs/rulespec.yaml'
    for path,sha in [(model,meta['network_sha256']),(rules,meta['rulespec_sha256'])]:
        if digest(path)!=sha:raise RuntimeError('Model/rules checksum mismatch: '+str(path))
    platform='windows-x64' if os.name=='nt' else 'linux-x64'
    exe=ROOT/'bin'/platform/('jieqi_engine.exe' if os.name=='nt' else 'jieqi_engine')
    build_file=exe.parent/'build.json'
    if not exe.exists() or not build_file.exists():raise RuntimeError('Native engine missing. Run: python tools/build_engine.py')
    build=json.loads(build_file.read_text(encoding='utf-8'))
    if digest(exe)!=build['sha256']:raise RuntimeError('Engine checksum mismatch; rebuild from source')
    if os.name=='nt':
        # Windows searches System32 before PATH. An old inbox ORT DLL may
        # otherwise load even with Python's capi first in PATH. Stage the
        # wheel's exact DLL beside a private executable; never ship the DLL.
        capi=Path(ort.__file__).parent/'capi';core=capi/'onnxruntime.dll'
        if not core.exists():raise RuntimeError('ONNX Runtime wheel has no native DLL; reinstall requirements.')
        folder=runtime_dir()/'native'/(build['sha256'][:12]+'-'+digest(core)[:12])
        folder.mkdir(parents=True,exist_ok=True)
        libraries=[core]
        shared=capi/'onnxruntime_providers_shared.dll'
        if shared.exists():libraries.append(shared)
        if device!='cpu':libraries+=list(capi.glob('onnxruntime_providers_*.dll'))
        for source in [exe,*libraries]:
            target=folder/source.name
            if not target.exists():
                # A running Windows image locks every hard link to its file.
                # Keep the build output independent so rebuilding stays possible.
                if source==exe:shutil.copy2(source,target)
                else:
                    try:os.link(source,target)
                    except OSError:shutil.copy2(source,target)
        exe=folder/exe.name
    env=os.environ.copy()
    for key in list(env):
        if key.startswith('JIEQI_') and key not in {'JIEQI_DATA_DIR','JIEQI_TENSORRT_LIB'}:env.pop(key)
    paths=dll_paths()
    for variable in ['PATH','LD_LIBRARY_PATH']:
        env[variable]=os.pathsep.join(paths+[env.get(variable,'')])
    env.update(JIEQI_ROOT_RECENT='apply',JIEQI_UI_CONTINUOUS='0')
    env['JIEQI_REQUIRED_EP']=device
    args=[str(exe),'--model',str(model),'--rulespec',str(rules),'--network-v2','--graph-chance',
          '--worlds','1','--sims',str(sims),'--movetime',str(movetime),'--graph-depth','16','--batch-rounds','32',
          '--graph-recursive-q','--no-graph-transposition-stop','--graph-release-policy-logits',
          '--graph-fast-q-cache','--graph-observer-policy','--graph-arena','--graph-history-text-cache',
          '--graph-reuse-leaf-material','--graph-feedback-pipeline']
    if device=='cpu':args.append('--cpu')
    else:args.append('--ort-io-binding')
    if device=='tensorrt':
        args+=['--tensorrt-fixed-batch','32','--warmup-joint-batches']
        # Reuse an expensive device-specific plan even when game state lives
        # in a temporary smoke-test directory. Never publish generated plans.
        cache_root=Path(os.environ.get('JIEQI_TRT_CACHE_DIR',ROOT/'.runtime/tensorrt')).resolve()
        cache=cache_root/meta['network_sha256'];cache.mkdir(parents=True,exist_ok=True)
        env.update(JIEQI_TRT_ASYNC='1',JIEQI_TRT_POLICY_GATHER='1',
                   JIEQI_TRT_ENGINE_CACHE_PATH=str(cache),JIEQI_TRT_TIMING_CACHE_PATH=str(cache/'timing'))
    return args,env,device

class EngineProcess:
    def __init__(self,device=None,bundle=None,referee=False):
        self.requested_device=device or os.environ.get('JIEQI_DEVICE','auto')
        self.bundle=bundle
        self.referee=referee
        self.process=None;self.lines=queue.Queue();self.tail=[];self.startup=[];self.device=None
        self.stop_file=runtime_dir()/f'analysis_{os.getpid()}_{id(self)}.stop'
    def start(self):
        args,env,self.device=launch_config(self.requested_device,bundle=self.bundle)
        if self.referee:
            args=[args[0],'--truth-only','--rulespec',str(ROOT/'configs/rulespec.yaml')]
            self.device='cpu'
        env['JIEQI_UI_STOP_FILE']=str(self.stop_file)
        self.process=subprocess.Popen(args,cwd=ROOT,env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace',bufsize=1,
            creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        threading.Thread(target=self._read,daemon=True).start()
        try:
            startup_timeout=float(os.environ.get('JIEQI_ENGINE_START_TIMEOUT','900'))
            self.startup=self.command('uci','uciok',startup_timeout)+self.command('isready','readyok',startup_timeout)
            expected='tensorrt_ep=1' if self.device=='tensorrt' else 'cuda_ep=1'
            if self.device!='cpu' and not any(expected in line for line in self.startup):
                raise RuntimeError(self.device+' requested but provider was not active. Check GPU driver/runtime dependencies; no silent CPU fallback is accepted.')
            self.command('jqcapabilities','capabilities')
        except Exception as exc:
            details='\n'.join(self.tail[-12:])
            self.close()
            if details:raise RuntimeError(str(exc)+'\nEngine output:\n'+details) from exc
            raise
    def _read(self):
        for raw in self.process.stdout:
            line=raw.rstrip('\r\n');self.tail.append(line);del self.tail[:-100];self.lines.put(line)
        self.lines.put(None)
    def command(self,command,prefix,timeout=30,on_line=None):
        if not self.process or self.process.poll() is not None:raise RuntimeError('Engine is not running: '+'\n'.join(self.tail[-8:]))
        self.process.stdin.write(command+'\n');self.process.stdin.flush()
        deadline=time.monotonic()+timeout if timeout is not None else float('inf');lines=[]
        while time.monotonic()<deadline:
            try:line=self.lines.get(timeout=min(.2,max(.001,deadline-time.monotonic())))
            except queue.Empty:continue
            if line is None:raise RuntimeError('Engine exited: '+'\n'.join(self.tail[-12:]))
            if not line.startswith('uianalysis '):lines.append(line)
            if on_line:on_line(line)
            if line.startswith(prefix):return lines
        self.close();raise TimeoutError('Engine command timed out: '+command.split()[0])
    def close(self):
        process=self.process
        if process and process.poll() is None:
            self.stop_file.write_text('stop\n',encoding='ascii')
            try:process.stdin.write('quit\n');process.stdin.flush();process.wait(timeout=8)
            except (OSError,subprocess.TimeoutExpired):process.kill();process.wait(timeout=5)
        self.process=None;self.stop_file.unlink(missing_ok=True)
