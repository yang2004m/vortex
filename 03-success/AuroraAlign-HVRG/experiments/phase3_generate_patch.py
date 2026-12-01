"""Same fold-selected proposal budget and L/C/H/H9 protocol for EVERY image."""
import argparse,sys
from pathlib import Path
import pandas as pd
from PIL import Image
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from hvrg_utils.common import ensure_dirs,load_config,save_csv,save_json,seed_everything
from hvrg_utils.protocol import cache_key,checked_crop,uniform_proposals,require_caption_table,derangement,PROTOCOL,verify_image
from models.instruct_wrapper import InstructWrapper
from prompting.prompts import prompt_for
from generation.runtime import run_requests,flatten
crop=checked_crop

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--limit',type=int);args=ap.parse_args()
    p=ensure_dirs();cfg=load_config('qwen_instruct');seed_everything(20261115)
    rho=float(load_config('caption_protocol')['context']['default_rho'])
    man=pd.read_csv(p['out_manifests']/'region_manifest.csv',usecols=['image_id','original_image','image_sha256','outer_fold','date_group']).set_index('image_id')
    inner_frame=pd.read_csv(p['out_splits']/'inner_folds.csv')
    inner={int(f):(set(g.loc[g.inner_role=='train','date_group'].astype(str)),set(g.loc[g.inner_role=='val','date_group'].astype(str))) for f,g in inner_frame.groupby('outer_fold')}
    props=uniform_proposals(pd.read_csv(p['out_proposals']/'proposals_selected.csv'))
    unique=props.drop_duplicates(['image_id','patch_id']).sort_values(['image_id','patch_id'])
    total=len(unique)*3+len(props)
    if args.limit:unique=unique.head(args.limit);props=props.head(args.limit)
    G=pd.read_csv(p['out_global']/'global_captions.csv');require_caption_table(G,'global_description');G=G.set_index('image_id')
    donors={}
    # Derange independently inside each outer fold's train/validation/test role.
    # This prevents even unlabeled validation/test images from entering train controls.
    for fold,(tr_events,va_events) in inner.items():
        groups=[man.index[(man.outer_fold!=fold)&man.date_group.astype(str).isin(tr_events)],man.index[(man.outer_fold!=fold)&man.date_group.astype(str).isin(va_events)],man.index[man.outer_fold==fold]]
        for group in groups:
            donors.update({(fold,i):d for i,d in derangement(group).items()})
    w=InstructWrapper(use_4bit=cfg['model']['quantization']=='4bit');requests=[]
    jobs=[(r,cond,-1) for _,r in unique.iterrows() for cond in ['L','C','H']]+[(r,'H9',int(r.evaluation_fold)) for _,r in props.iterrows()]
    for r,cond,scope in jobs:
        iid=r.image_id;source=man.loc[iid];box=[r.xmin,r.ymin,r.xmax,r.ymax]
        verify_image(source.original_image,source.image_sha256)
        donor=donors[(scope,iid)] if cond=='H9' else iid
        global_id=str(G.loc[donor,'global_id']) if cond in ['H','H9'] else ''
        global_desc=str(G.loc[donor,'global_description']) if cond in ['H','H9'] else ''
        prompt=prompt_for(cond,global_desc)
        key=cache_key(image_id=iid,proposal_id=str(r.patch_id)+('|outer'+str(scope) if cond=='H9' else ''),box=box,rho=rho,source_sha=source.image_sha256,model=w.identity,prompt=prompt,generation=cfg['generation'],global_id=global_id,global_description=global_desc)
        with Image.open(source.original_image) as im:
            _,pbox,pt=checked_crop(im,box);_,cbox,ct=checked_crop(im,box,rho)
        def images(path=source.original_image,box=box,cond=cond):
            with Image.open(path) as im:
                image=im.convert('RGB');patch=checked_crop(image,box)[0]
                return [patch] if cond=='L' else [patch,checked_crop(image,box,rho)[0]]
        meta=dict(key=key,kind=cond,condition=cond,evaluation_fold=scope,image_id=iid,proposal_id=r.patch_id,box=box,patch_crop=pbox,context_crop=cbox,rho=rho,edge_truncated=ct,source_sha=source.image_sha256,global_id=global_id,global_source_image=donor if global_id else '',prompt_version=cond+'_v2',prompt=prompt)
        requests.append((meta,images,prompt))
    rows=run_requests(requests,w,p['out_patch']/'patch_captions.jsonl',cfg['generation'],load_config('evaluation'))
    save_csv(p['out_patch']/'patch_captions.csv',[flatten(r) for r in rows])
    save_csv(p['out_patch']/'patch_captions_audit.csv',[{k:v for k,v in r.items() if k!='parsed'} for r in rows])
    save_json(p['out_patch']/'completion.json',dict(protocol=PROTOCOL,expected=total,actual=len(rows),complete=len(rows)==total and all(r['schema_success'] and r['parse_success'] for r in rows)))
    print('PATCH_V2',len(rows),'valid',sum(r['schema_success'] and r['parse_success'] for r in rows))
if __name__=='__main__':main()
