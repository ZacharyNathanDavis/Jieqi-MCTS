"""Diagnose repository artifacts and provider availability without starting search."""
from pathlib import Path
import argparse,hashlib,json,os,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
def main():
    p=argparse.ArgumentParser();p.add_argument('--device',choices=['auto','cpu','cuda','tensorrt'],default='auto');a=p.parse_args()
    result=dict(python=sys.version.split()[0],platform=sys.platform,errors=[])
    import onnxruntime as ort
    result.update(onnxruntime=ort.__version__,providers=ort.get_available_providers())
    try:
        import torch
        result.update(torch=torch.__version__,cuda_available=torch.cuda.is_available(),torch_cuda=torch.version.cuda)
    except ImportError:result['torch']='not installed; native play works without PyTorch'
    from runtime.engine import launch_config
    try:args,env,device=launch_config(a.device);result.update(selected_device=device,engine=args[0])
    except (RuntimeError,FileNotFoundError) as e:result['errors'].append(str(e))
    if a.device in ('cuda','tensorrt') and result.get('cuda_available') is False:
        result['errors'].append('PyTorch sees no CUDA device. Check NVIDIA driver/GPU visibility before requesting the GPU backend.')
    print(json.dumps(result,ensure_ascii=False,indent=2))
    if result['errors']:raise SystemExit(1)
if __name__=='__main__':main()
