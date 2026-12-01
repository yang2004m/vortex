"""Freeze local Event inputs and the existing 105 final checkpoints. CPU only."""
from pathlib import Path
import hashlib,json,os,datetime
ROOT=Path(__file__).resolve().parent
PROJECT=ROOT.parent
BASE=PROJECT/'B方案_云端完整消融_20261104/aurora_b_cloud'
MIRROR=Path('D:/Aurora_Cloud_Backup_20261106/mirror')
DATA=PROJECT.parent/'000/Event'
REFERENCE=PROJECT/'新正类50图全模型审查_20261106_0936'

def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def write(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');os.replace(tmp,p)
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def code_hashes():
    return {p.name:sha(p) for p in sorted(ROOT.iterdir()) if p.suffix in ('.py','.ps1','.html')}
def bindings():
    paths=[BASE/'encoder.py',BASE/'model.py',BASE/'common.py',BASE/'reference/network_original.py']
    paths+=list((BASE/'assets').glob('*'))
    return {str(p):sha(p) for p in paths if p.is_file()}

def main():
    from PIL import Image
    assert not (ROOT/'manifest.json').exists(),'Frozen preparation already exists; do not overwrite.'
    meta=read(REFERENCE/'model_reference.json');refs=read(REFERENCE/'weight_reference_manifest.json')
    idx=read('D:/Aurora_Cloud_Backup_20261106/model_index.json');core={r['job']:r for r in idx['core9']}
    models=[]
    for m in meta:
        if m['job'] in core:
            w=Path(core[m['job']]['weights']['final']['path']);relative=w.relative_to(MIRROR).as_posix()
        else:
            relative='aurora_ablation_20261104/aurora_b_cloud/runs/20261104_234002/'+m['job']+'/final.pt';w=MIRROR/relative
        assert sha(w)==refs[relative],m['job']
        models.append(dict(**m,weight=str(w),weight_sha256=refs[relative],family='core9' if m['job'] in core else 'historical96'))
    assert len(models)==105 and len({m['job'] for m in models})==105
    rows=[]
    for i,p in enumerate(sorted(DATA.rglob('*.png'),key=lambda p:p.as_posix().lower())):
        with Image.open(p) as im:
            im.load();w,h=im.size;mode=im.mode
        rows.append(dict(key=f'event_{i:04d}',filename=p.name,path=str(p),sha256=sha(p),width=w,height=h,mode=mode,label=None))
    assert len(rows)==433 and all(r['width']>0 and r['height']>0 for r in rows)
    policy=dict(input_size=[448,448],color='PIL RGB (grayscale replicated to 3 channels)',resize='whole image, PIL BICUBIC, no crop',
        brightness='unchanged',native_coordinates='continuous original-image xyxy',threshold=.3,decoder='stable score sort; first valid; <=1 box; empty allowed',
        classification='sigmoid(logit); class1 iff logit >= 0; does not gate localization',labels='unknown; Event is not automatically positive',
        historical96='original signed official FP16 encoder -> FP16 stored features -> FP32 head',
        core9='official FP16 tensors widened to FP32, apply exact saved encoder_delta; BF16 autocast only if native supported, otherwise FP32; FP32 head',
        precision_limit='Local FP32 core9 is not numerically identical to cloud BF16. Test reports fixed reference differences without retuning.',
        encoder_batch=1,head_batch=8,optimization_updates=0,test_images=4,test_models=105,automatic_retry=False)
    write(ROOT/'manifest.json',dict(dataset=str(DATA),images=rows,models=models,policy=policy,bindings=bindings(),created_utc=utc()))
    write(ROOT/'preparation_receipt.json',dict(status='PASS',utc=utc(),images=len(rows),models=len(models),manifest_sha256=sha(ROOT/'manifest.json'),new_encoder_forwards=0,new_optimizer_updates=0))
    write(ROOT/'runtime.json',dict(python=read(PROJECT/'Qwen_PPCAM_无S原生特征对照_20261103/config.json')['python']))
    print('PREPARED: 433 images, 105 fixed-final models; no inference or training.')
if __name__=='__main__':main()
