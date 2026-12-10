"""Connect native compact output, collection, final labels and cloud controls."""
from pathlib import Path
HERE=Path(__file__).resolve().parent
def edit(s,a,b):
 if s.count(a)!=1:raise ValueError('Unexpected runtime anchor '+a[:100])
 return s.replace(a,b)
def main():
 p=HERE/'collect.py';s=p.read_text(encoding='utf-8')
 s=edit(s," args.hash_mb=getattr(args,'hash_mb',128)"," args.storage=getattr(args,'storage','compact');args.audit_percent=getattr(args,'audit_percent',5)\n if args.storage not in ['compact','full'] or not 0<=args.audit_percent<=100:raise ValueError('Invalid storage/audit mode')\n args.hash_mb=getattr(args,'hash_mb',128)")
 s=edit(s,'  nodes=args.nodes,hash_mb=args.hash_mb,', '  storage=args.storage,audit_percent=args.audit_percent,nodes=args.nodes,hash_mb=args.hash_mb,')
 s=edit(s,"   # EvalFile is an existing UTF-8 absolute path", "   command+=f' compact {int(args.storage==\"compact\")} auditpercent {args.audit_percent}'\n   # EvalFile is an existing UTF-8 absolute path")
 s=edit(s,"for raw in sorted((folder/'traces').glob('*.jqt')):","for raw in sorted(list((folder/'traces').glob('*.jqt'))+list((folder/'traces').glob('*.jqc'))):")
 s=edit(s,"list((folder/'traces').glob('*.jqt'))+list((folder/'traces').glob('game_*.jsonl'))", "list((folder/'traces').glob('*.jqt'))+list((folder/'traces').glob('*.jqc'))+list((folder/'traces').glob('game_*.jsonl'))")
 s=edit(s,"  trace_schema='JQTRC001'", "  trace_schema='JQCOMPACT1 + optional JQTRC001 audit' if args.storage=='compact' else 'JQTRC001'")
 s=edit(s," p.add_argument('--hash-mb',type=int,default=128);", " p.add_argument('--storage',choices=['compact','full'],default='compact');p.add_argument('--audit-percent',type=int,default=5)\n p.add_argument('--hash-mb',type=int,default=128);")
 # Completed compact root is immediately compressed by this existing scan.
 # The large ordinary full trace never exists, so no deletion is required.
 p.write_text(s,encoding='utf-8',newline='\n')
 p=HERE/'make_dataset.py';s=p.read_text(encoding='utf-8')
 s=edit(s,'from tactical_targets import tactical_targets,counters','from tactical_targets import tactical_targets,counters\nfrom native_adapter import compact_decode as decode')
 s=edit(s,'sha,decode,parse_fen','sha,parse_fen')
 s=edit(s,"  data_contract_status='validated',strength_validated=False", "  storage=plan.get('storage','full'),audit_percent=plan.get('audit_percent',100),data_contract_status='validated',strength_validated=False")
 p.write_text(s,encoding='utf-8',newline='\n')
 p=HERE/'control.py';s=p.read_text(encoding='utf-8')
 s=edit(s,"    '--seed-input-first',str(allocation['input_first'])]", "    '--storage',config['storage'],'--audit-percent',str(config['audit_percent']),\n     '--seed-input-first',str(allocation['input_first'])]")
 s=edit(s,"    games=args.games,hours=args.hours,random_plies=0,extras=1,", "    games=args.games,hours=args.hours,random_plies=0,extras=1,storage=profile['storage'],audit_percent=profile['audit_percent'],")
 # Finalize small selected labels after terminal; include hashes in the
 # transaction receipt. No full original trace needed for ordinary roots.
 s=edit(s,"    published=run/'shards'/f'shard_{index:07d}'", "    dataset=run/'_pending'/f'dataset_{index:07d}'\n    finalized=subprocess.run([sys.executable,str(HERE/'make_dataset.py'),str(pending),str(dataset)],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8')\n    if finalized.returncode:raise RuntimeError('Compact finalization failed: '+finalized.stdout[-2000:])\n    data_manifest=read(dataset/'manifest.json')\n    published=run/'shards'/f'shard_{index:07d}'")
 s=edit(s,"    pending.rename(published)\n    entry=dict", "    pending.rename(published)\n    destination=published/'dataset';dataset.rename(destination)\n    entry=dict")
 s=edit(s,"manifest_sha256=sha(published/'manifest.json'),seed_allocation=allocation,", "manifest_sha256=sha(published/'manifest.json'),dataset_manifest_sha256=sha(destination/'manifest.json'),training_rows=data_manifest['rows'],seed_allocation=allocation,")
 s=edit(s,"  result.append(entry)", "  dataset=folder/'dataset';dm=read(dataset/'manifest.json')\n  if sha(dataset/'manifest.json')!=entry['dataset_manifest_sha256']:raise ValueError('Committed training manifest changed')\n  if verify:\n   for row in dm['entries']:\n    if sha(dataset/row['path'])!=row['sha256']:raise ValueError('Committed training sample changed')\n  result.append(entry)")
 # Preserve abandoned dataset outputs on interrupted finalization as well.
 s=edit(s,"for pending in (run/'_pending').glob('shard_*'):","for pending in list((run/'_pending').glob('shard_*'))+list((run/'_pending').glob('dataset_*')):")
 p.write_text(s,encoding='utf-8',newline='\n')
 p=HERE/'profile.json';import json;d=json.loads(p.read_text(encoding='utf-8'));d.update(storage='compact',audit_percent=5)
 p.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
 print('Native runtime adapters and compact profile connected')
if __name__=='__main__':main()
