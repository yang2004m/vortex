"""CPU-only provenance-linked labels; never infer S/spiral attributes from filenames."""
from pathlib import Path
import argparse,collections,html,json,base64
import numpy as np
from .common import ROOT,read,write,sha,canonical,resolve_asset_root

def bridge_roi(geometry,bbox):
    with np.load(geometry,allow_pickle=False) as ar:q=ar['negative_centerline'];width=ar['core_width']
    yy,xx=np.meshgrid((np.arange(14)+.5)*440/14,(np.arange(14)+.5)*440/14,indexing='ij')
    centers=np.stack([xx.ravel(),yy.ravel()],1)
    dist=((centers[:,None]-q[None])**2).sum(-1);ix=dist.argmin(1)
    near=np.sqrt(dist[np.arange(196),ix])<=np.maximum(440/28,np.asarray(width)[ix]*2)
    inside=(centers[:,0]>=bbox[0])&(centers[:,1]>=bbox[1])&(centers[:,0]<=bbox[2])&(centers[:,1]<=bbox[3])
    valid=((xx-220)**2+(yy-220)**2<(6.9*440/14)**2).ravel()
    return (near&inside&valid).reshape(14,14)

def prepare(assets=None,provenance=None,overrides=None):
    assets=resolve_asset_root(assets);local=read(ROOT/'local_paths.json') if (ROOT/'local_paths.json').exists() else {}
    provenance=Path(provenance or local.get('synthetic_dataset',ROOT/'provenance/synthetic_dataset'))
    manifest=assets/'data/manifest.json';meta=provenance/'manifest.json'
    # Local previous manifest was named dataset/manifest.json; use copied external equivalent if configured.
    if not meta.exists() and local.get('synthetic_manifest'):meta=Path(local['synthetic_manifest'])
    prompts=read(ROOT/'prompts.json');ids=[p['id'] for p in prompts['prototypes']]
    assert len(set(ids))==len(ids) and any(p['target'] for p in prompts['prototypes']) and any(not p['target'] for p in prompts['prototypes'])
    ov=read(overrides) if overrides else {'rows':[]}
    inputs=dict(manifest=sha(manifest),metadata=sha(meta),targets=sha(assets/'data/targets.npz'),prompts=sha(ROOT/'prompts.json'),overrides=canonical(ov))
    out=ROOT/'prepared';done=out/'preparation_receipt.json'
    if done.exists():
        r=read(done);assert r['inputs']==inputs,'Preparation inputs changed. Use a separate package/revision; do not overwrite labels.'
        assert sha(out/'semantic_targets.npz')==r['targets_sha256'];return r
    out.mkdir(exist_ok=True)
    assert not (out/'semantic_targets.npz').exists(),'Incomplete preparation exists; preserve it and inspect rather than overwrite.'
    rows=read(manifest);old=read(meta);old=old['rows'] if isinstance(old,dict) else old;byid={r['id']:r for r in old}
    assert len(byid)==len(old)
    n=len(rows);k=len(ids);attr=np.full((n,k),-1,np.float32);roi=np.zeros((n,14,14),bool);ground=np.full((n,14,14),-1,np.float32)
    arrays=np.load(assets/'data/targets.npz',allow_pickle=False);parents=collections.defaultdict(set);geo_sha={};rois={};attrs=[]
    for r in rows:
        i=r['index'];assert rows[i]==r
        if r['domain']!='synthetic':continue
        m=byid[r['id']];assert m['image_sha256']==r['image_sha256'] and int(m['present'])==r['label'] and m['split']==r['split']
        assert m['parent_group_id']==r['parent_group_id'];parents[r['split']].add(r['parent_group_id'])
        assert m['family']=='local_open_fold','Unknown generator family; no automatic semantic label.'
        gid=m['group_id'];jp=provenance/'geometry'/f'{gid}.json';npz=provenance/'geometry'/f'{gid}.npz'
        info=read(jp);bbox=info['bbox_xyxy']
        if r['label']:assert np.allclose(bbox,r['boxes'][0],atol=1e-4)
        if gid not in rois:
            rois[gid]=bridge_roi(npz,bbox);geo_sha[gid]={'geometry':sha(npz),'metadata':sha(jp)}
        region=arrays['mask_curve'][i]==1 if r['label'] else rois[gid]
        roi[i]=region
        if region.any():
            ground[i,region]=float(r['label'])
            for name,value in [('local_fold',r['label']),('smooth_bridge',1-r['label'])]:
                if name in ids:attr[i,ids.index(name)]=value
        attrs.append(dict(id=r['id'],image_sha256=r['image_sha256'],split=r['split'],parent=r['parent_group_id'],family=m['family'],profile=m['profile'],
                          semantic_scope='designated synthetic neighborhood only',roi_cells=int(region.sum()),attribute_values=attr[i].tolist(),unknown_subtypes=['S_shape','spiral']))
    for a in parents:
        for b in parents:
            if a!=b:assert not parents[a]&parents[b],f'Parent leakage: {a}/{b}'
    attr_index={r['id']:r for r in rows}
    for v in ov['rows']:
        r=attr_index[v['id']];assert r['domain']=='synthetic' and r['image_sha256']==v['image_sha256']
        assert v.get('provenance'),'Attribute override requires explicit provenance.'
        for key,value in v['attributes'].items():
            assert key in ids and value in [-1,0,1];attr[r['index'],ids.index(key)]=value
    assert all((attr[r['index']]==-1).all() for r in rows if r['domain']!='synthetic')
    counts={}
    for split in ['train','validation','test']:
        ix=[r['index'] for r in rows if r['domain']=='synthetic' and r['split']==split]
        counts[split]=dict(images=len(ix),region_labeled_images=int(roi[ix].any((1,2)).sum()),known_attribute_values=int((attr[ix]>=0).sum()),positive_ground_cells=int((ground[ix]==1).sum()),negative_ground_cells=int((ground[ix]==0).sum()))
    assert counts['train']['positive_ground_cells']>0 and counts['train']['negative_ground_cells']>0
    np.savez_compressed(out/'semantic_targets.npz',attributes=attr,attribute_roi=roi,ground_target=ground)
    write(out/'attribute_provenance.json',dict(prototype_ids=ids,geometry_sha256=geo_sha,rows=attrs,overrides=ov))
    receipt=dict(status='PASS',inputs=inputs,targets_sha256=sha(out/'semantic_targets.npz'),prototype_ids=ids,counts=counts,parent_counts={x:len(v) for x,v in parents.items()},
        scope='Only generator-designated local fold / paired bridge; S/spiral labels remain unknown.',new_encoder_forwards=0,new_optimizer_updates=0,
        original_feature_cache_precision='float16',original_features_sha256=sha(assets/'data/features.npy'),manifest_rows=n,source_receipt_sha256=sha(assets/'data/assets_receipt.json'))
    write(done,receipt)
    # Fixed train-only preview, no model output is used to select examples.
    selected=[]
    for parent in sorted(parents['train']):
        for present in [0,1]:selected.append(next(r for r in rows if r['domain']=='synthetic' and r['split']=='train' and r['parent_group_id']==parent and r['label']==present))
    cards=[]
    for r in selected:
        pp=assets/r['image'];im='data:image/'+('png' if pp.suffix.lower()=='.png' else 'jpeg')+';base64,'+base64.b64encode(pp.read_bytes()).decode();values=', '.join(f'{key}: {attr[r["index"],j]:g}' for j,key in enumerate(ids))
        cards.append(f'<article><img src="{html.escape(im)}"><p>{html.escape(r["id"])}</p><p>{html.escape(values)}</p><small>来源：生成记录；非S/螺旋子类人工确认</small></article>')
    (out/'训练图文配对预览.html').write_text('<!doctype html><meta charset="utf-8"><title>训练图文配对核查</title><style>body{font:16px Arial;background:#f4f6f8;margin:24px}main{display:grid;grid-template-columns:repeat(3,1fr);gap:20px}article{background:white;padding:12px}img{width:100%;max-width:440px}</style><h1>固定六张训练预览</h1><p>仅依据原生成记录标记局部回折/桥接；-1代表未知。正式结果不能据此声称具有螺旋子类能力。</p><main>'+''.join(cards)+'</main>',encoding='utf-8')
    return receipt

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets-root');p.add_argument('--provenance');p.add_argument('--overrides');a=p.parse_args();print(json.dumps(prepare(a.assets_root,a.provenance,a.overrides),ensure_ascii=False,indent=2))
