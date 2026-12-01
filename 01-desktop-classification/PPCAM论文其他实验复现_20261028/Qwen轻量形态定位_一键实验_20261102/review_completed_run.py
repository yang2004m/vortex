"""Read-only CPU review of a completed run; creates a separate review directory, no model loading."""
from pathlib import Path
from datetime import datetime,timezone
import argparse
import csv
import hashlib
import json
import math
from collections import Counter
import numpy as np
from PIL import Image,ImageDraw,ImageFont

ROOT=Path(__file__).resolve().parent

def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(4*1024**2),b''): h.update(block)
    return h.hexdigest()

def overlap(a,b):
    inter=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    union=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter
    return inter/union if union>0 else 0.

def individual(row,t):
    gt=row['ground_truth']
    pred=[p for p in row['predictions'] if p['score']>=t]
    assert len(gt)<=1 and len(pred)<=1,'Review implements this trial single-instance definition only'
    iou=overlap(gt[0],pred[0]['xyxy']) if gt and pred else 0.
    tp=int(bool(gt and pred and iou>=.5))
    return {'tp':tp,'fp':len(pred)-tp,'fn':len(gt)-tp,'iou':iou,
        'predicted':bool(pred),'score':row['predictions'][0]['score'] if row['predictions'] else None}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--run')
    args=ap.parse_args()
    run=Path(args.run) if args.run else Path(read(ROOT/'latest_run.json')['run'])
    completion=read(run/'completion_receipt.json')
    assert not (run/'failure.json').exists()
    config=read(run/'resolved_config.json')
    manifest=read(run/'dataset/manifest.json')
    out=ROOT/'reviews'/f"{run.name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    out.mkdir(parents=True,exist_ok=False)
    for name,digest in completion['result_files_sha256'].items(): assert sha(run/name)==digest
    rows=manifest['rows']
    splits={s:{r['group_id'] for r in rows if r['split']==s} for s in ['train','validation','test']}
    assert not(splits['train']&splits['validation'] or splits['test']&splits['train'] or splits['test']&splits['validation'])
    by_id={r['id']:r for r in rows}
    for r in rows: assert sha(run/'dataset'/r['image'])==r['image_sha256']
    journals=[json.loads(line) for line in (run/'journal.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
    results={}
    predictions={}
    details={}
    notes=[]
    for arm in ['mobilenet','qwen']:
        p=read(run/arm/'test_predictions.json')
        predictions[arm]={r['id']:r for r in p}
        assert len({r['id'] for r in p})==len(p)
        assert {r['id'] for r in p}=={r['id'] for r in rows if r['split']=='test'}
        m=read(run/arm/'test_metrics.json')
        summary=read(run/arm/'summary.json')
        feature=read(run/arm/'feature_receipt.json')
        assert feature['manifest_sha256']==sha(run/'dataset/manifest.json')
        for rid,digest in feature['sha256_by_image'].items(): assert sha(run/arm/'features'/f'{rid}.npy')==digest
        assert sha(run/arm/'best.pt')==summary['checkpoint_sha256']
        counters=Counter()
        details[arm]={}
        for r in p:
            assert r['ground_truth']==by_id[r['id']]['boxes']
            assert all(math.isfinite(v) and 0<=v<=440 for pred in r['predictions'] for v in pred['xyxy'])
            item=individual(r,m['score_threshold'])
            details[arm][r['id']]=item
            counters.update({k:item[k] for k in ['tp','fp','fn']})
        tp,fp,fn=[counters[k] for k in ['tp','fp','fn']]
        f1=2*tp/(2*tp+fp+fn)
        assert (tp,fp,fn)==(m['tp'],m['fp'],m['fn']) and abs(f1-m['f1'])<1e-12
        updates=[v['update'] for v in journals if v['event']=='head_update' and v['arm']==arm]
        completed=[v for v in journals if v['event']=='arm_complete' and v['arm']==arm]
        assert max(updates)==summary['updates']==completed[-1]['updates']==completion['arms'][arm]['updates']
        last_validation=[v for v in journals if v['event']=='validation' and v['arm']==arm][-1]
        assert last_validation['update']==900
        history=list(csv.DictReader((run/arm/'training_history.csv').open(encoding='utf-8')))
        assert len(history)==900
        group_counts=Counter(int(r['stage']) for r in history)
        assert group_counts=={0:300,1:300,2:300}
        if summary['curriculum_state']['stopped_on_gate'] and summary['updates']==900:
            notes.append(f'{arm}: stopped_on_gate=true is a logging-state bug. An earlier gate was unmet, but advance_when_budget_exhausted=true and all 3x300 updates completed. No actual early stop.')
        val_best=max((r for r in history if r.get('validation_f1')),key=lambda r:float(r['validation_f1']))
        results[arm]={'tp':tp,'fp':fp,'fn':fn,'precision':tp/(tp+fp),'recall':tp/(tp+fn),'f1':f1,
            'updates':summary['updates'],'steps_per_stage':dict(group_counts),'best_selected_update':int(val_best['update']),
            'score_threshold':m['score_threshold'],'feature_images':feature['forward_images'],
            'encoder_peak_torch_allocated_mib':feature['peak_cuda_allocated_bytes']/1024**2,
            'negative_image_false_positives':sum(d['fp'] for rid,d in details[arm].items() if not by_id[rid]['boxes'])}
    errors=[rid for rid,d in details['qwen'].items() if d['fp'] or d['fn']]
    font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',14)
    page=Image.new('RGB',(900,80+len(errors)*340),(22,25,31))
    draw=ImageDraw.Draw(page)
    draw.text((12,10),'Qwen全部出错图：原图 / MobileNet / Qwen',font=font,fill='white')
    draw.text((12,36),'绿框=程序真框；橙框=超过固定验证阈值的预测。',font=font,fill='white')
    for row,rid in enumerate(errors):
        source=by_id[rid]
        for col,arm in enumerate([None,'mobilenet','qwen']):
            im=Image.open(run/'dataset'/source['image']).convert('RGB')
            dd=ImageDraw.Draw(im)
            if arm:
                for gt in source['boxes']: dd.rectangle(tuple(gt),outline=(65,255,126),width=3)
                for pred in predictions[arm][rid]['predictions']:
                    if pred['score']>=results[arm]['score_threshold']:
                        dd.rectangle(tuple(pred['xyxy']),outline=(255,172,60),width=3)
            x=col*300; y=80+row*340
            page.paste(im.resize((300,300)),(x,y))
            label=rid if arm is None else f"{arm}: IoU={details[arm][rid]['iou']:.3f}, score={details[arm][rid]['score']:.3f}"
            draw.text((x+5,y+304),label,font=font,fill='white')
    page.save(out/'Qwen全部错误_两模型对照.png')
    result={'utc':datetime.now(timezone.utc).isoformat(),'reviewed_run':str(run),'independent_metric_recalculation_pass':True,
        'all_input_and_feature_cache_sha_pass':True,'best_checkpoint_sha_pass':True,'split_groups_disjoint':True,
        'group_counts':{s:len(v) for s,v in splits.items()},'test_images':len(predictions['qwen']),
        'results':results,'qwen_error_image_ids':errors,'logging_notes':notes,'new_model_forward':0,'new_optimization':0,
        'scope':'single-seed procedural synthetic feasibility trial; no real aurora performance inference'}
    (out/'review.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    lines=['# 本次运行核验','',f'运行目录：{run}','',
        '| 模型 | TP | FP | FN | 定位F1 | 有效更新 |','|---|---:|---:|---:|---:|---:|']
    for arm,r in results.items(): lines.append(f"| {arm} | {r['tp']} | {r['fp']} | {r['fn']} | {r['f1']:.4%} | {r['updates']} |")
    lines+=['','独立CPU复核：原图SHA、全部特征SHA、最佳检查点SHA、分组隔离、原始预测匹配计数、journal/训练历史各阶段300次均一致。',
        'Qwen全部5张错误图的可视化见同目录PNG；其中1张错位框同时贡献FP和FN，另4张是空图误报。',
        '评价包含32个独立合成几何的192张变体、96个指定目标。不是192个独立几何，不是实际极光定位F1。',
        '目前只对这一个随机种子下的冻结预训练特征＋定位头比较，不能归因于跨模态或断言真实迁移收益。',
        '此前冒烟测试已曝光其中2个测试几何；本结果属于开发可行性试验，正式结论需另封存测试及真实整图完整标注集。','',*notes]
    (out/'本次结果核验.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps({'review':str(out),'results':results,'qwen_error_ids':errors,'notes':notes},ensure_ascii=False))

if __name__=='__main__': main()
