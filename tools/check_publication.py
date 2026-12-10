"""Check published bytes and historical closed-game records, without search."""
import hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def main():
    manifest=json.loads((ROOT/'PUBLIC_REPOSITORY_MANIFEST.json').read_text(encoding='utf-8'))
    failures=[]
    for row in manifest['files']:
        path=ROOT/row['path']
        if not path.is_file():failures.append('missing '+row['path']);continue
        data=path.read_bytes()
        if row.get('git_text_normalized'):data=data.replace(b'\r\n',b'\n')
        if hashlib.sha256(data).hexdigest()!=row['sha256']:failures.append('hash '+row['path'])
    events=json.loads((ROOT/'records/identity.json').read_text(encoding='utf-8'))
    for event in events:
        scores=[0,0,0]
        for row in event['files']:
            raw=(ROOT/row['path']).read_bytes()
            if hashlib.sha256(raw).hexdigest()!=row['sha256']:failures.append('record '+row['path'])
            game=json.loads(raw);scores[0 if game['score']==1 else 1 if game['score']==0 else 2]+=1
            if len(game['moves'])!=game['plies']:failures.append('trace '+row['path'])
        if scores!=[event['wins'],event['losses'],event['draws']]:failures.append('score '+event['path'])
    print(json.dumps(dict(status='FAIL' if failures else 'PASS',files=len(manifest['files']),
        closed_games=sum(e['games'] for e in events),failures=failures),ensure_ascii=False,indent=2))
    if failures:raise SystemExit(1)
if __name__=='__main__':main()
