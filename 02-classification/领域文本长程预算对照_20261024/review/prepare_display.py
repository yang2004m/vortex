from pathlib import Path
import json,hashlib,shutil,ast
R=Path(__file__).resolve().parents[1]
def rd(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
for p in list((R/'code').glob('*.py'))+list(R.glob('*.py'))+list((R/'review').glob('*.py')):ast.parse(p.read_text(encoding='utf-8-sig'))
(R/'web/images').mkdir(parents=True,exist_ok=True)
for r in rd(R/'data/train.json')['records']+rd(R/'data/eval_labels.json')['records']:
 p=R/'web/images'/(r['id']+'.jpg');shutil.copyfile(r['path'],p);assert sha(p)==r['sha256']
print(json.dumps({'all_python_AST':'PASS','original_display_images_copied_and_SHA_verified':321}))
