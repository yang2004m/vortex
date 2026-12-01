import importlib,json,sys,time
from pathlib import Path
import torch
root=Path(sys.argv[1]);sys.path.insert(0,str(root))
import train
torch.set_num_threads(8)
out=root/'server_reevaluation';out.mkdir(exist_ok=True)
data=train.load_data();device='cuda' if torch.cuda.is_available() else 'cpu';dim=data[0]['v'].shape[-1]
summary=[]
for ck in sorted((root/'checkpoints').glob('*.pt')):
    saved=torch.load(ck,map_location='cpu',weights_only=True)
    variant=saved['variant'];model=train.Model(dim=dim,variant=variant).to(device).eval();model.load_state_dict(saved['state']);t=time.time()
    for split in ['val','test']:
        rows=train.evaluate(model,[x for x in data if x['split']==split],device)
        (out/f'{ck.stem}_{split}.json').write_text(json.dumps(rows),encoding='utf-8')
        summary.append(dict(project=root.name,checkpoint=ck.name,variant=variant,split=split,seed=saved['seed'],**train.aggregate(rows)))
    print(ck.name,round(time.time()-t,2),flush=True)
    del model;torch.cuda.empty_cache()
frozen=train.Model(dim=dim).to(device).eval()
for split in ['val','test']:
    rows=train.evaluate(frozen,[x for x in data if x['split']==split],device,True)
    summary.append(dict(project=root.name,checkpoint=None,variant='frozen',seed=0,split=split,**train.aggregate(rows)))
(out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
print('DONE',root.name,len(summary),flush=True)
