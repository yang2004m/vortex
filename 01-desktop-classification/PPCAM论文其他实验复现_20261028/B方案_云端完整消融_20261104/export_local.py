"""CPU-only export. Reads frozen source assets; never loads a task checkpoint."""
from pathlib import Path
import sys,json,shutil,hashlib,os
import numpy as np
import torch
from PIL import Image
from scipy.ndimage import binary_erosion,binary_dilation
from safetensors import safe_open
from safetensors.torch import save_file
sys.path.insert(0,str(Path(__file__).parent/'aurora_b_cloud'))
from common import sha,write,read,utc

HERE=Path(__file__).resolve().parent
DEST=HERE/'aurora_b_cloud'
OLD=HERE.parent/'三方法全新训练_20261103'
OFFICIAL=Path('D:/classification/教师接口试测_20261023/assets/qwen3_vl_4b')
torch.set_num_threads(2)

def mask_target(a):
    a=np.asarray(a,bool)
    core=binary_erosion(a,iterations=2) if a.any() else a
    expanded=binary_dilation(a,iterations=6) if a.any() else a
    cov=torch.nn.functional.adaptive_avg_pool2d(torch.from_numpy(core.astype('float32'))[None,None],(14,14))[0,0].numpy()
    ex=torch.nn.functional.adaptive_max_pool2d(torch.from_numpy(expanded.astype('float32'))[None,None],(14,14))[0,0].numpy()>0
    yy,xx=np.mgrid[:14,:14];valid=(xx-6.5)**2+(yy-6.5)**2<6.9**2
    out=np.full((14,14),-1.,np.float32);out[(~ex)&valid]=0;out[(cov>=.05)&valid]=1
    assert (out==0).any()
    if a.any():assert (out==1).any()
    return out

def main():
    data=DEST/'data';data.mkdir(exist_ok=True);(data/'images').mkdir(exist_ok=True)
    assert not (data/'assets_receipt.json').exists(),'Export already sealed; do not overwrite'
    assert shutil.disk_usage(HERE).free>27*1024**3,'Need >27GiB free before bounded export'
    binding={str(Path(k).resolve()):v for k,v in read(OLD/'data/input_binding.json').items()}
    checked=set();provenance={}
    def verify(p,expected=None):
        p=Path(p).resolve();key=str(p)
        if key not in checked:
            h=sha(p);ref=expected or binding.get(key)
            assert ref and h==ref,('Unsigned or changed input',key)
            checked.add(key);provenance[key]={'sha256':h,'bytes':p.stat().st_size}
        return p
    def image_copy(p,expected):
        p=verify(p,expected);relative=f'images/{expected}{p.suffix.lower()}'
        target=data/relative
        if not target.exists():shutil.copyfile(p,target)
        with Image.open(target) as im:assert im.size==(440,440)
        return 'data/'+relative
    raw=[('synthetic',r) for r in read(OLD/'data/synthetic.json')]+[('real',r) for r in read(OLD/'data/real.json')]+[('target',r) for r in read(OLD/'data/targets.json')]
    count=len(raw);assert count==2989
    features=np.lib.format.open_memmap(data/'features.npy',mode='w+',dtype=np.float16,shape=(count,2560,14,14))
    masks=np.full((count,14,14),-1.,np.float32);boxmasks=masks.copy();labels=np.full(count,-1,np.int64)
    boxes=np.zeros((count,4),np.float32);positive=np.zeros(count,bool);rows=[];missing=[]
    for i,(domain,r) in enumerate(raw):
        row={'index':i,'id':r['id'],'domain':domain,'split':r.get('split','display'),
             'image':image_copy(r['image'],r['image_sha256']),'image_sha256':r['image_sha256']}
        if domain!='target':
            p=verify(r['feature']);a=np.load(p,allow_pickle=False)
            assert a.shape==(2560,14,14) and a.dtype==np.float16 and np.isfinite(a).all()
            features[i]=a;labels[i]=int(r['label']);row['label']=int(r['label'])
            if domain=='real':
                row['date']=r.get('date');assert 'boxes' not in r and 'mask' not in r
            else:
                row['parent_group_id']=r['parent_group_id'];row['boxes']=r['boxes']
                assert len(r['boxes'])<=1 and bool(r['boxes'])==bool(r['label'])
                mask=np.zeros((440,440),bool);boxmask=mask.copy()
                if r['boxes']:
                    boxes[i]=np.asarray(r['boxes'][0],np.float32)/440;positive[i]=True
                    mp=verify(r['mask'])
                    with Image.open(mp) as im:mask=np.asarray(im.convert('L'))>0
                    a,b,c,d=r['boxes'][0];boxmask[max(0,int(np.floor(b))):min(440,int(np.ceil(d))),max(0,int(np.floor(a))):min(440,int(np.ceil(c)))]=1
                masks[i]=mask_target(mask);boxmasks[i]=mask_target(boxmask)
        else:
            features[i]=np.nan;missing.append(i)
            row['frame_name_training_overlap']=r['frame_name_training_overlap']
        rows.append(row)
        if (i+1)%256==0:print(f'CPU export {i+1}/{count}',flush=True)
    features.flush();del features
    np.savez(data/'targets.npz',labels=labels,boxes=boxes,positive=positive,mask_curve=masks,mask_box=boxmasks)
    write(data/'manifest.json',rows);write(data/'missing_features.json',missing)
    expected=read(OLD/'data/official_encoder.json');assets=DEST/'assets';assets.mkdir(exist_ok=True)
    state={};digest=hashlib.sha256()
    index=read(OFFICIAL/'model.safetensors.index.json')['weight_map']
    for shard in sorted({v for k,v in index.items() if k.startswith('model.visual.')}):
        with safe_open(str(OFFICIAL/shard),framework='pt',device='cpu') as f:
            for k in f.keys():
                if not k.startswith('model.visual.'):continue
                t=f.get_tensor(k);short=k[len('model.visual.'):]
                digest.update(short.encode());digest.update(str(tuple(t.shape)).encode());digest.update(t.contiguous().view(torch.uint8).numpy().tobytes())
                state[k]=t
    assert digest.hexdigest()==expected['loaded_vision_tensor_sha256'] and len(state)==315
    save_file(state,str(assets/'vision.safetensors'));del state
    for name in ['config.json','preprocessor_config.json']:
        p=verify(OFFICIAL/name);shutil.copyfile(p,assets/name)
    write(assets/'official_encoder.json',expected)
    ref=DEST/'reference';ref.mkdir(exist_ok=True)
    for name in ['network.py','losses.py','geometry.py','spatial.py','config.json']:
        p=OLD/name;shutil.copyfile(p,ref/(name.replace('.py','_original.py') if name.endswith('.py') else name))
    write(data/'local_source_provenance.json',provenance)
    files={str(p.relative_to(DEST)).replace('\\','/'):{'sha256':sha(p),'bytes':p.stat().st_size}
           for folder in [data,assets,ref] for p in folder.rglob('*') if p.is_file()}
    receipt={'status':'PASS','utc':utc(),'rows':count,'synthetic':2304,'real':585,'display':100,
             'packaged_frozen_features':2889,'cloud_encoder_required_images':len(missing),
             'official_vision_digest':expected['loaded_vision_tensor_sha256'],
             'task_checkpoints_packaged':0,'new_gpu_forwards':0,'new_model_forwards':0,'optimizer_updates':0,'files':files}
    write(data/'assets_receipt.json',receipt)
    print('CPU EXPORT PASS; no model forward and no task checkpoint',flush=True)
if __name__=='__main__':main()
