from pathlib import Path
import collections,json,re
ROOT=Path(__file__).resolve().parent
m=json.loads((ROOT/'snapshot_manifest.json').read_text(encoding='utf-8'))
names=[r['path'] for r in m['entries'] if r['kind']=='file']
folded=collections.defaultdict(list)
reserved={'CON','PRN','AUX','NUL'}|{f'{s}{i}' for s in ('COM','LPT') for i in range(1,10)}
for n in names:folded[n.casefold()].append(n)
collisions=[v for v in folded.values() if len(v)>1]
bad=[n for n in names if any(re.search(r'[<>:"|?*]',t) or t.endswith((' ','.')) or t.split('.')[0].upper() in reserved for t in n.split('/'))]
r=dict(status='PASS' if not collisions and not bad else 'FAILED',case_collisions=collisions,invalid_names=bad,max_path_chars=max(len('D:/Aurora_Cloud_Backup_20261106/mirror/'+n) for n in names))
(ROOT/'windows_path_check.json').write_text(json.dumps(r,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(r,ensure_ascii=False));assert not collisions and not bad
