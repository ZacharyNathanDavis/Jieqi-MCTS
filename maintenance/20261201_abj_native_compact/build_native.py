"""Compile isolated engine with unchanged search, native compact event sink."""
import hashlib,json
from pathlib import Path
HERE=Path(__file__).resolve().parent
def main():
 import prepare
 # No prepare.prepare(): never regenerate or touch the original producer.
 text=(HERE/'prepare.py').read_text(encoding='utf-8')
 block=text[text.index('def build():'):text.index("\nif __name__=='__main__':")]
 block=block.replace('max_workers=4','max_workers=2')
 env=dict(vars(prepare));exec(compile(block,'<bounded_native_build>','exec'),env);env['build']()
 p=HERE/'build.json';data=json.loads(p.read_text(encoding='utf-8'))
 data['sources']={str(f.relative_to(HERE/'source')).replace('\\','/'):hashlib.sha256(f.read_bytes()).hexdigest() for f in (HERE/'source').rglob('*') if f.is_file()}
 data['compact_schema']='abj_native_reduction_v1'
 p.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
if __name__=='__main__':main()
