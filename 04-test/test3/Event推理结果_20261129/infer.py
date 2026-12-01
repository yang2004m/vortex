from pathlib import Path
import json, sys
from collections import Counter
from PIL import Image
run = Path(sys.argv[4])
source = Path(sys.argv[3]) / 'evaluate_dino.py'
sys.argv = sys.argv[:4]
exec(compile(source.read_text().split('\nvalidation={',1)[0], str(source), 'exec'))
evaluation = run / 'predictions'
evaluation.mkdir(exist_ok=True)
rows = {}
for path in sorted((run/'input').rglob('*.png')):
    with Image.open(path) as im:
        rows[path.stem] = dict(frame_id=path.stem, image=str(path), size_wh=im.size)
assert len(rows)==433
dates = {name.split('_')[1] for name in rows}
for manifest_name in ('split.jsonl','detection-split.jsonl'):
    by_split = Counter()
    for row in jsonl_read(strict/manifest_name):
        name = Path(row.get('image','')).name
        if any(date in name for date in dates):
            by_split[row.get('split','unknown')] += 1
    print(manifest_name,dict(by_split),flush=True)
print('images',len(rows),'dates', sorted(dates),'sizes',Counter(r['size_wh'] for r in rows.values()),flush=True)
pool=detector('epoch-2', rows, 'event')
def match_all(rows, selected):
    jsonl_dump(run/'accepted.jsonl', selected)
    return {'accepted':len(selected),'frames_with_accepted':len({r['frame_id'] for r in selected})}
with loaded(lambda:Instruct(cfg,instruct_path)) as model:
    model.model.eval()
    result=review_model(model,rows,pool,'event','epoch-2')
result.update(frames=len(rows),candidates=len(pool),dates=sorted(dates))
json_dump(run/'summary.json',result)
print(result,flush=True)
