import argparse,collections,json
import numpy as np
import torch
from new_common import *
parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['instruct','embedding']);args=parser.parse_args();torch.set_num_threads(8)
cases=json.loads((OUT/'relation_cases.json').read_text(encoding='utf-8'))
def foil(t):
    for a,b in [('内','外'),('左','右'),('上','下')]:
        if a in t or b in t:return t.replace(a,'\u0001').replace(b,a).replace('\u0001',b),a+'/'+b
    raise ValueError(t)
for c in cases:c['foil'],c['foil_rule']=foil(c['description'])
if args.stage=='instruct':
    model,processor=load_instruct();letters=[processor.tokenizer.encode(t,add_special_tokens=False) for t in ['A','B','C']];assert all(len(t)==1 for t in letters);tokens=[t[0] for t in letters]
    jobs=[]
    for c in cases:
        for view,path in c['views'].items():
            for swapped in [False,True]:
                a,b=(c['foil'],c['description']) if swapped else (c['description'],c['foil'])
                prompt=f'选择更符合当前图像可见结构的描述。A：{a}\nB：{b}\n如果图像不足以区分，选C。只输出A、B或C，不以措辞流畅性判断。'
                jobs.append({'id':c['id'],'view':view,'path':path,'swapped':swapped,'prompt':prompt})
    records=[]
    for start in range(0,len(jobs),24):
        batch=jobs[start:start+24];ims=[image(j['path']) for j in batch];inputs=batch_inputs(processor,ims,[j['prompt'] for j in batch])
        with torch.inference_mode():logits=model(**inputs,logits_to_keep=1,use_cache=False).logits[:,-1,tokens].float().cpu().numpy()
        for j,log in zip(batch,logits):
            pred=int(np.argmax(log));reference=1 if j['swapped'] else 0;choice='uncertain' if pred==2 else ('reference' if pred==reference else 'foil')
            records.append({k:j[k] for k in ['id','view','swapped']}|{'logits_ABC':log.tolist(),'choice':choice,'reference_margin':float(log[reference]-log[1-reference])})
        del inputs;print('RELATION',start+len(batch),len(jobs),flush=True)
    save('probe2_teacher_rows.json',records);metrics={}
    for view in cases[0]['views']:
        rs=[r for r in records if r['view']==view];by=collections.defaultdict(list)
        for r in rs:by[r['id']].append(r)
        metrics[view]={'n_trials':len(rs),'reference_preference_fraction':float(np.mean([r['choice']=='reference' for r in rs])),'uncertain_fraction':float(np.mean([r['choice']=='uncertain' for r in rs])),'mean_reference_margin':float(np.mean([r['reference_margin'] for r in rs])),'both_orders_reference_fraction':float(np.mean([all(r['choice']=='reference' for r in pair) for pair in by.values()])),'order_disagreement_fraction':float(np.mean([pair[0]['choice']!=pair[1]['choice'] for pair in by.values()]))}
    save('probe2_teacher_summary.json',{'scoring':'Next-token logits restricted to equal-length A/B/C; not sampled generations','counterfactual_status':'Automatically inverted direction words; not expert-verified false statements','metrics':metrics,'cases':cases})
else:
    model=load_embedder();items=[]
    for c in cases:
        items.extend([{'text':c['description']},{'text':c['foil']}]);items.extend({'image':path} for path in c['views'].values())
    vectors=encode(model,items);p=0;records=[];vector_index=[]
    for c in cases:
        vector_index.extend([{'id':c['id'],'kind':'reference_text'},{'id':c['id'],'kind':'foil_text'}])
        vector_index.extend({'id':c['id'],'kind':view} for view in c['views'])
    np.savez_compressed(OUT/'relation_view_features.npz',vectors=vectors,ids=np.array([r['id'] for r in vector_index]),kind=np.array([r['kind'] for r in vector_index]))
    save('relation_feature_rows.json',vector_index)
    for c in cases:
        good,bad=vectors[p:p+2];p+=2
        for view in c['views']:
            v=vectors[p];p+=1;records.append({'id':c['id'],'view':view,'reference_cosine':float(v@good),'foil_cosine':float(v@bad),'reference_minus_foil':float(v@(good-bad))})
    metrics={view:{'n':sum(r['view']==view for r in records),'reference_preference_fraction':float(np.mean([r['reference_minus_foil']>0 for r in records if r['view']==view])),'mean_margin':float(np.mean([r['reference_minus_foil'] for r in records if r['view']==view]))} for view in cases[0]['views']}
    save('probe2_embedding.json',{'metrics':metrics,'rows':records,'counterfactual_status':'unverified lexical inversion; this measures reference preference, not established relation accuracy'})
