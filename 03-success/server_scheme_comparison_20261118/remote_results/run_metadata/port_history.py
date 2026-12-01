import hashlib,json,re,tarfile
from pathlib import Path
ROOT=Path('/root/autodl-tmp/qwen/scheme_comparison_20261118')
SRC=ROOT/'workspace'
SRC.mkdir(exist_ok=True)
with tarfile.open(ROOT/'history_inputs.tar.gz','r:gz') as tar:tar.extractall(SRC,filter='data')
manifest=json.loads((ROOT/'history_file_manifest.json').read_text(encoding='utf-8'))
for row in manifest['files']:
    p=SRC/row['path'];assert hashlib.sha256(p.read_bytes()).hexdigest()==row['sha256'],p
pattern=re.compile(r'D:(?:\\+|/+)success(?:[^\r\n\"\']*)')
changes=[]
for p in SRC.rglob('*'):
    if not p.is_file() or p.suffix not in ['.py','.yaml','.yml','.json','.jsonl','.csv']:continue
    try:text=p.read_text(encoding='utf-8-sig')
    except UnicodeDecodeError:continue
    def remap(m):
        s=m.group(0);s=re.sub(r'^D:(?:\\+|/+)success',str(SRC),s)
        return re.sub('/+','/',s.replace('\\','/'))
    new=pattern.sub(remap,text)
    if new!=text:p.write_text(new,encoding='utf-8');changes.append(str(p.relative_to(SRC)))
for d in ['preds','reports','results','viz','viz_top1','cache']:(SRC/'predict_boxes_all_schemes'/d).mkdir(exist_ok=True)
(ROOT/'port_audit.json').write_text(json.dumps({'verified_files':len(manifest['files']),'path_remapped_files':changes,'binary_weights_unchanged':True},indent=2),encoding='utf-8')
print('Verified and ported',len(manifest['files']),'files;',len(changes),'path edits')
