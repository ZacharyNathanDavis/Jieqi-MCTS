"""Refresh only new reducer headers and source identity after native edits."""
from pathlib import Path
import shutil,hashlib,json
HERE=Path(__file__).resolve().parent
def main():
 source=HERE/'source'
 for name in ['reducer.h','sha256.h']:shutil.copyfile(HERE/name,source/name)
 hashes={str(p.relative_to(source)).replace('\\','/'):hashlib.sha256(p.read_bytes()).hexdigest() for p in source.rglob('*') if p.is_file() and p.name!='trace_build_id.h'}
 identity=hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()
 (source/'trace_build_id.h').write_text('#pragma once\n#define ABJ_TRACE_SOURCE_ID "'+identity+'"\n',encoding='ascii')
 (HERE/'source_identity.json').write_text(json.dumps(dict(source_identity=identity),indent=2)+'\n',encoding='utf-8')
 print(identity)
if __name__=='__main__':main()
