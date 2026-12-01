"""CPU-only exposure accounting from frozen sampling plans, no checkpoints/models."""
from pathlib import Path
from collections import Counter
import argparse,csv,hashlib,json

def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main(run):
    data=read(run/'dataset_manifest.json')['rows'];train=[r for r in data if r['split']=='train']
    groups=sorted({r['group_id'] for r in train})
    easy={r['id'] for r in train if r['group_id'] in set(groups[:32]) and r['difficulty']==0}
    mid={r['id'] for r in train if r['group_id'] in set(groups[:128]) and r['difficulty']<=1}
    memberships={r['id']:('early64' if r['id'] in easy else 'added448' if r['id'] in mid else 'added1024') for r in train}
    plans={p:read(run/f'plan_{p}.json') for p in ['curriculum','full_random']}
    counts={p:Counter(i for e in plan for i in e['row_ids']) for p,plan in plans.items()}
    summary={}
    for policy,c in counts.items():
        summary[policy]={'images_drawn':len(c),'never_drawn':1536-len(c),'draws':sum(c.values()),'by_entry_pool':{}}
        for name in ['early64','added448','added1024']:
            values=[c[r['id']] for r in train if memberships[r['id']]==name]
            summary[policy]['by_entry_pool'][name]={'n_images':len(values),'mean_draws':sum(values)/len(values),
                'min_draws':min(values),'max_draws':max(values),'zero_draws':sum(v==0 for v in values)}
    out=run/'review/exposure';out.mkdir(parents=True,exist_ok=False)
    with (out/'per_image_exposure.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['id','entry_pool','difficulty','target_present','curriculum_draws','full_random_draws'])
        for r in train:w.writerow([r['id'],memberships[r['id']],r['difficulty'],bool(r['boxes']),counts['curriculum'][r['id']],counts['full_random'][r['id']]])
    receipt={'source_sha256':{p.name:sha(p) for p in [run/'dataset_manifest.json',run/'plan_curriculum.json',run/'plan_full_random.json',Path(__file__)]},
        'summary':summary,'expected_draws_per_image':{'curriculum':{'early64':87.5,'added448':12.5,'added1024':3.125},'full_random':9.375},
        'new_forwards':0,'new_optimization':0,
        'interpretation':'policy changes both data order and exposure distribution; does not isolate pure ordering effect'}
    (out/'exposure_accounting.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);main(p.parse_args().run)
