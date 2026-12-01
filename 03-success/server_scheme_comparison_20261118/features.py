import argparse,time
import numpy as np
import torch
from new_common import *
torch.set_num_threads(12)
rows=dataset();parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['instruct','embedding']);args=parser.parse_args()
if args.stage=='instruct':
    dest=OUT/'instruct_features.npz'
    if dest.exists():print('CACHED',dest);raise SystemExit
    model,processor=load_instruct();n=len(language_layers(model));layers=sorted(set([3,n//4,n//2,3*n//4,n-1]));pooled={str(l):[] for l in layers};last=[]
    prompt='请观察图中的亮带形态、空间延展和局部连接关系，只依据可见图像。'
    for start in range(0,len(rows),16):
        ims=[image(r['asset']) for r in rows[start:start+16]];inputs=batch_inputs(processor,ims,[prompt]*len(ims))
        with torch.inference_mode():out=model(**inputs,output_hidden_states=True,use_cache=False,logits_to_keep=1)
        mask=(inputs.input_ids==model.config.image_token_id)
        for l in layers:
            h=out.hidden_states[l+1].float();z=(h*mask[:,:,None]).sum(1)/mask.sum(1)[:,None];pooled[str(l)].append(z.cpu().numpy())
        last.append(out.hidden_states[-1][:,-1].float().cpu().numpy())
        del inputs,out;print('INSTRUCT_FEATURES',start+len(ims),len(rows),flush=True)
        for im in ims:im.close()
    np.savez_compressed(dest,ids=np.array([r['id'] for r in rows]),layers=np.array(layers),end=np.concatenate(last),**{'layer_'+k:np.concatenate(v) for k,v in pooled.items()})
else:
    dest=OUT/'embedding_features.npz'
    if dest.exists():print('CACHED',dest);raise SystemExit
    model=load_embedder();arrays={}
    jobs={'image':[{'image':r['asset']} for r in rows],'mixed':[{'image':r['asset'],'text':r['caption']} for r in rows],'caption':[{'text':r['caption']} for r in rows],'reference':[{'text':r['description']} for r in rows]}
    for key,items in jobs.items():arrays[key]=encode(model,items);print('EMBEDDING_FEATURES',key,len(items),flush=True)
    np.savez_compressed(dest,ids=np.array([r['id'] for r in rows]),**arrays)
print('DONE',args.stage,flush=True)
