import argparse,collections,datetime,hashlib,json,os,time
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
R=Path(__file__).resolve().parent
parser=argparse.ArgumentParser();parser.add_argument('--wait',action='store_true');args=parser.parse_args()
if args.wait:
    while not (R/'all_shards_downloaded.done').exists():time.sleep(15)
assert (R/'all_shards_downloaded.done').exists()
manifest=json.loads((R/'manifest.json').read_text(encoding='utf-8'));total=manifest['count'];expected=(total+31)//32;receipts=[json.loads(p.read_text()) for p in sorted((R/'receipts').glob('shard_*.json'))];assert len(receipts)==expected
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        while b:=f.read(8*1024**2):h.update(b)
    return h.hexdigest()
whole=np.lib.format.open_memmap(R/'full_image_features.npy',mode='w+',dtype='float32',shape=(total,2048));allrows=[];featurefiles=[];filechecks=[]
for n,meta in enumerate(receipts):
    assert meta['local_verified']
    for kind in ['feature','prediction']:
        p=R/meta[kind+'_path'];assert p.is_file() and p.stat().st_size==meta[kind+'_bytes'];assert sha(p)==meta[kind+'_sha256'];filechecks.append({'path':meta[kind+'_path'],'bytes':p.stat().st_size,'sha256':meta[kind+'_sha256']})
    with np.load(R/meta['feature_path'],allow_pickle=False) as z:
        ids=z['image_indices'];assert ids.tolist()==meta['image_indices'];assert z['image_ids'].tolist()==[manifest['images'][int(i)]['id'] for i in ids];whole[ids]=z['full_image_features']
    rows=json.loads((R/meta['prediction_path']).read_text(encoding='utf-8'));assert [r['index'] for r in rows]==meta['image_indices'];allrows.extend(rows)
    featurefiles.append({'shard':meta['name'],'path':meta['feature_path'],'image_indices':meta['image_indices'],'images':meta['images'],'candidates':meta['candidate_count'],'bytes':meta['feature_bytes'],'sha256':meta['feature_sha256']})
    if n%20==0:print('VERIFY_SHARDS',n+1,len(receipts),flush=True)
whole.flush();del whole
allrows.sort(key=lambda r:r['index']);assert [r['index'] for r in allrows]==list(range(total))
palette=['#ff8b31','#f65f77','#ffe063','#59e4ed','#d29cff'];font=ImageFont.load_default(size=13)
for n,r in enumerate(allrows):
    source=manifest['images'][r['index']];path=Path(source['source_absolute_path']);assert sha(path)==source['sha256'];r['source_image']=source['source_absolute_path'];r['split']=source['split'];r['directory_group']=source['directory_group'];r['visualizations']={}
    with Image.open(path) as raw:raw=raw.convert('RGB')
    for model in ['MSP','D8']:
        im=raw.copy();d=ImageDraw.Draw(im)
        for p in reversed(r[model]):
            b=p['box_xyxy_pixels'];rank=p['rank'];assert 0<=b[0]<b[2]<=im.width and 0<=b[1]<b[3]<=im.height
            assert np.isfinite(p['score']);d.rectangle([b[0],b[1],b[2]-1,b[3]-1],outline=palette[rank-1],width=3 if rank==1 else 1)
            label=f'{rank}: {p["score"]:.3f}';x=max(0,min(im.width-90,b[0]));y=max(0,b[1]-17);d.rectangle([x,y,x+89,y+16],fill='black');d.text((x+2,y),label,font=font,fill=palette[rank-1])
        d.rectangle([0,0,160,18],fill='black');d.text((4,1),model+' | Top-5 candidates',font=font,fill='white')
        rel=Path('boxed')/model/Path(source['source_relative_path']).parent/(Path(source['source_relative_path']).stem+f'__{r["index"]:06d}.jpg');dest=R/rel;dest.parent.mkdir(parents=True,exist_ok=True);im.save(dest,quality=90);r['visualizations'][model]=rel.as_posix();im.close()
    raw.close()
    if n%250==0:print('RENDERED',n+1,total,flush=True)
def iou(a,b):
    lo=np.maximum(a[:2],b[:2]);hi=np.minimum(a[2:],b[2:]);inter=np.maximum(hi-lo,0).prod();area=lambda c:max(0,c[2]-c[0])*max(0,c[3]-c[1]);return float(inter/max(area(a)+area(b)-inter,1e-9))
for r in allrows:
    r['top1_agreement_iou']=iou(r['MSP'][0]['box_xyxy_pixels'],r['D8'][0]['box_xyxy_pixels']) if r['MSP'] and r['D8'] else None
summary={'images':total,'group_counts':manifest['group_counts'],'candidate_windows':sum(r['candidate_count'] for r in allrows),'models':['MSP A7','D8'],'box_counts':{m:sum(len(r[m]) for r in allrows) for m in ['MSP','D8']},'zero_candidate_images':sum(r['candidate_count']==0 for r in allrows),'feature_shards':len(featurefiles),'encoded_feature_dimension':2048,'feature_export_dtype':'float32','feature_bytes':sum(r['bytes'] for r in featurefiles),'annotated_images':2*total,'MSP_D8_top1_identical_fraction':float(np.mean([r['MSP'][0]['box_xyxy_pixels']==r['D8'][0]['box_xyxy_pixels'] for r in allrows if r['MSP'] and r['D8']])),'MSP_D8_top1_mean_iou':float(np.mean([r['top1_agreement_iou'] for r in allrows if r['top1_agreement_iou'] is not None])),'notes':['These are Top-5 localization proposals, not calibrated probabilities or image-level vortex verdicts','No ground-truth localization or held-out-generalization accuracy evaluated','All source directory labels are metadata only, not model inputs']}
config=json.loads((R/'inference_config.json').read_text(encoding='utf-8'))
(R/'predictions.json').write_text(json.dumps({'summary':summary,'config':config,'images':allrows},ensure_ascii=False),encoding='utf-8')
(R/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
(R/'features_index.json').write_text(json.dumps({'model':config['model'],'full_image_features':'full_image_features.npy','shape':[total,2048],'image_rows':manifest['images'],'shards':featurefiles,'shard_fields':{'full_image_features':'(images,2048)','candidate_features':'(candidate_windows,2048)','candidate_image_index':'global image index in manifest.json','boxes_xyxy':'pixel xyxy, right/bottom exclusive','scales_pixels':'64,110,176','msp_scores':'5-fold mean score','d8_scores':'5-fold mean score','msp_scores_by_fold':'candidate_windows x5','d8_scores_by_fold':'candidate_windows x5'}},ensure_ascii=False,indent=2),encoding='utf-8')
(R/'output_file_checksums.json').write_text(json.dumps({'files':filechecks},indent=2),encoding='utf-8')
(R/'local_verification.json').write_text(json.dumps({'all_images_inferred':True,'all_results_downloaded':True,'all_shard_hashes_match':True,'source_images_unchanged':True,'images':total,'shards':expected,'feature_files':expected+1,'feature_dimensions':2048,'candidate_windows':summary['candidate_windows'],'box_counts':summary['box_counts'],'verified_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()},indent=2),encoding='utf-8')
(R/'README.md').write_text(f'''# Aurora-tscam全量推理结果

共{total}张原图，使用Qwen3-VL-Embedding-2B提取2048维特征，再由已训练MSP A7和D8五折seed0模型均值打分。候选尺度64/110/176像素，步长为半个尺度，经视场过滤和IoU 0.3 NMS，最多保存Top-5。分数不是概率；本次不设置拒检阈值，不据此给所有图片判为涡旋。

- predictions.json：两模型全部输出框、分数、图片来源及可视化路径。
- features_index.json：原图全局索引、特征分片和字段定义。
- full_image_features.npy：({total},2048)，float32、L2归一化的整图特征。
- features/shard_*.npz：原图和全部候选区域特征、坐标、图片索引、两模型五折分数及均值。均为float32特征，可用allow_pickle=False读取。
- boxed/MSP、boxed/D8：两模型的Top-5框叠图，原图不修改。
- local_verification.json、output_file_checksums.json：完整性核验和每分片SHA256。

```python
import numpy as np
z = np.load('features/shard_0000.npz', allow_pickle=False)
print(z['full_image_features'].shape)
image_index = z['image_indices'][0]
mask = z['candidate_image_index'] == image_index
patch_vectors = z['candidate_features'][mask]
patch_boxes = z['boxes_xyxy'][mask]
```

5475张图片可能包含历史训练数据；本次是全量推理，不是新留测集的准确率评估。
''',encoding='utf-8')
(R/'finalization.done').touch();print('FINALIZED',json.dumps(summary),flush=True)
