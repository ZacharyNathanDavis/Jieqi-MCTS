"""Start the local SP1 web board, analysis mode and editor."""
import argparse,os,sys,threading,webbrowser
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device',choices=['auto','cpu','cuda','tensorrt'],default='auto')
    p.add_argument('--bundle',type=Path,help='Verified exported candidate bundle.json; omitted uses original SP1')
    p.add_argument('--port',type=int,default=8765);p.add_argument('--no-browser',action='store_true')
    a=p.parse_args()
    if not 1024<=a.port<=65535:p.error('port must be 1024..65535')
    os.environ['JIEQI_DEVICE']=a.device
    if a.bundle:os.environ['JIEQI_MODEL_BUNDLE']=str(a.bundle.resolve())
    from runtime.engine import launch_config
    launch_config(a.device,bundle=a.bundle) # fail before opening a browser
    from ui.jieqi_ui import app,SESSION,DATA
    if (DATA/'resume.json').exists():
        import json
        from ui.jieqi_ui import MODEL_IDENTITY
        saved=json.loads((DATA/'resume.json').read_text(encoding='utf-8'))
        if saved.get('model_sha256')==MODEL_IDENTITY['network_sha256']:SESSION.submit('restore',{})
    if not a.no_browser:threading.Timer(1,lambda:webbrowser.open(f'http://127.0.0.1:{a.port}/')).start()
    app.run(host='127.0.0.1',port=a.port,debug=False,threaded=True)
if __name__=='__main__':main()
