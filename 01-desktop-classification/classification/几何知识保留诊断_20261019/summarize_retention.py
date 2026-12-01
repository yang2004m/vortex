"""Recompute saved arithmetic and matching without importing any model."""
from pathlib import Path
import datetime
import hashlib
import json
import math
import statistics

ROOT=Path(__file__).absolute().parent
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()
def iou(a,b):
    a=[a[k] for k in ('x1','y1','x2','y2')]
    area=max(0.,min(a[2],b[2])-max(a[0],b[0]))*max(0.,min(a[3],b[3])-max(a[1],b[1]))
    return area/max(1e-12,(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-area)
def match(pred,gt):
    states={0:0}
    for p in pred:
        nxt=dict(states)
        for mask,n in states.items():
            for g,b in enumerate(gt):
                if not (mask>>g)&1 and iou(p,b)>.5:nxt[mask|(1<<g)]=max(nxt.get(mask|(1<<g),0),n+1)
        states=nxt
    tp=max(states.values())
    return dict(tp=tp,fp=len(pred)-tp,fn=len(gt)-tp,gt_count=len(gt))

s=read(ROOT/'results/summary.json');binding=read(ROOT/'results/binding.json')
assert s['status']=='complete' and s['models']==20 and s['optimizer_updates']==0 and s['real_images_evaluated']==0
assert sha(ROOT/'results/binding.json')==s['binding_sha256']
for f in binding['payload']['inputs']:assert sha(f['path'])==f['sha256']
vpath=next(r['path'] for r in binding['payload']['inputs'] if r['path'].endswith('validation\\manifest.json'))
truth={r['id']:r for r in read(vpath)['records']}
denominators=set();verified=[]
for r in s['results']:
    path=ROOT/f"results/models/{r['name']}.json";receipt=read(path.with_suffix('.complete.json'))
    assert sha(path)==receipt['sha256'] and r['sha256']==receipt['checkpoint_sha256']
    stored=read(path);assert stored['metrics']==r and len(stored['predictions'])==256 and r['model_unchanged']
    a=r['raw_sums']; expected={
        'curve_pixel_f1':2*a['curve_tp']/max(1,2*a['curve_tp']+a['curve_fp']+a['curve_fn']),
        'curve_soft_dice':2*a['soft_intersection']/(a['soft_prediction_sum']+a['soft_target_sum']),
        'curve_balanced_bce':a['foreground_bce_sum']/a['foreground_pixels']+a['background_bce_sum']/a['background_pixels'],
        'axial_mean_error_degrees':a['axial_error_degree_sum']/a['valid_direction_pixels'],
        'detection_f1':2*a['tp']/(2*a['tp']+a['fp']+a['fn'])}
    for k,n in expected.items():assert math.isfinite(n) and math.isclose(n,r[k],abs_tol=1e-12)
    totals=dict(tp=0,fp=0,fn=0,gt_count=0);seen=set()
    for p in stored['predictions']:
        assert p['id'] not in seen;seen.add(p['id'])
        counts=match(p['predictions'],truth[p['id']]['boxes'])
        for k,n in counts.items():assert p[k]==n;totals[k]+=n
    assert seen==set(truth)
    for k,n in totals.items():assert a[k]==n
    denominators.add((a['foreground_pixels'],a['background_pixels'],a['valid_direction_pixels'],a['gt_count']))
    verified.append(dict(path=str(path),sha256=sha(path)))
assert len(denominators)==1
sources={r['arm']:r for r in s['results'] if r['stage']=='source'}
post=[r for r in s['results'] if r['arm']=='geometry_pretrained' and r['stage']=='adapted']
g=sources['geometry_pretrained'];metrics={}
for key in ('curve_pixel_f1','curve_soft_dice','curve_balanced_bce','axial_mean_error_degrees','detection_f1'):
    metrics[key]=dict(source=g[key],adapted_mean=statistics.mean(r[key] for r in post),
                      adapted_min=min(r[key] for r in post),adapted_max=max(r[key] for r in post))
review=dict(status='PASS',scope='Arithmetic/provenance consistency and independent saved-box matching; not independent model re-inference',
    audited_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),models_checked=20,
    archived_predictions_checked=5120,original_inputs_sha_verified=True,
    same_target_denominators=list(next(iter(denominators))),source_and_adapted_geometry=metrics,
    model_receipts=verified,summary_sha256=sha(ROOT/'results/summary.json'),audit_script_sha256=sha(__file__),
    limitations=['Same256 synthetic validation images for every model','Nine adapted weights are fold/seed repetitions of one source, not independent pretrained models',
                 'Pixel-F1 threshold fixed0.5; softDice and balancedBCE also reported','Cannot establish why realF1 is lower or prove all geometric knowledge is lost'])
(ROOT/'results/numeric_check.json').write_text(json.dumps(review,ensure_ascii=False,allow_nan=False,indent=2)+'\n',encoding='utf-8')
lines=['# 几何知识保留诊断与下一步','',
       '已只读评估2个源模型和18个真实框微调final，共20份固定权重，每份使用同一组既有256张合成验证图。未更新权重，未增加真实图推理，也未重启旧实验。',
       '','几何组的9份微调权重均出现曲线输出退化，方向误差均增加。以下均值只是同一源权重的折/种子描述，不是9个独立预训练实验。','',
       '| 合成验证指标 | 几何源模型 | 真实微调后9份权重平均 |','|---|---:|---:|']
names={'curve_pixel_f1':'曲线像素F1（固定0.5）','curve_soft_dice':'曲线soft Dice','curve_balanced_bce':'曲线平衡BCE（越低越好）','axial_mean_error_degrees':'无向方向角误差/度（越低越好）','detection_f1':'合成目标框F1'}
for k,m in metrics.items():lines.append(f"| {names[k]} | {m['source']:.4f} | {m['adapted_mean']:.4f} |")
lines += ['', '这支持“真实框微调后，原几何输出的语义发生明显漂移”的描述；固定阈值以外，soft Dice及BCE也退化。方向仍保留部分能力，不能声称几何知识全部丢失；也不能单凭该诊断断言真实定位失败的唯一原因。',
          '', '建议先做单因素的几何保留对照：使用同一源初始化、真实样本顺序和微调步数，比较有无原合成几何任务回放/教师保留约束。首先检查几何是否保住，再检查真实OOF F1是否提高；几何恢复而真实F1未提高同样要报告。',
          '', '之后再处理完整270度合成目标与真实局部卷曲之间的语义差距。真实曲线检查应从独立训练队列开始，请人工/专家确认主弧和普通弧负例；未审图不能当负图，开发/测试继续隔离。',
          '', '数据与权重SHA见results/binding.json，20份完整指标及原始计数见results/summary.json与metrics.csv；保存框独立匹配和算术核对见results/numeric_check.json。']
(ROOT/'诊断结果与下一步.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
print(json.dumps({'status':'PASS','geometry_retention':metrics,'optimizer_updates':0,'report':'诊断结果与下一步.md'},ensure_ascii=True))
