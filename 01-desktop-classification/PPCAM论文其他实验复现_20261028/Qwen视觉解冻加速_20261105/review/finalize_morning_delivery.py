"""Verify CPU review delivery against sealed predictions and record actual visual inspection."""
from pathlib import Path
import concurrent.futures, datetime, hashlib, io, json, math, statistics, urllib.request
import numpy as np, cv2
from PIL import Image
ROOT=Path(__file__).resolve().parent.parent
OUT=ROOT/'review/100图冻结解冻对照_20261106_0600'
OLD=ROOT.parent/'B方案_云端完整消融_20261104/review/32配置同图推理对比_20261105'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def get(path):
    with urllib.request.urlopen('http://127.0.0.1:8076'+path,timeout=10) as r:return r.read()

def main():
    d=read(OUT/'review_data.json');new=[m for m in d['models_data'] if m['origin']=='本次核心9次'];assert len(new)==9
    a=read(ROOT/'downloaded_results/audit_verified/audit.json');assert a['status']=='PASS'
    assert read(ROOT/'downloaded_results/audit_verified/coordinator_exit.json')['exit_code']==0
    assert len(a['jobs'])==9 and sum(j['completion']['counts']['optimizer_updates'] for j in a['jobs'])==63180
    for j in a['jobs']:assert j['worker_exit']['exit_code']==0
    for n,h in read(ROOT/'fast_code_manifest.json').items():assert sha(ROOT/n)==h
    # Original image bytes must be identical through HTTP, not merely point at a similar filename.
    def check_image(im):
        b=get('/image/'+im['key']);assert hashlib.sha256(b).hexdigest()==im['image_sha256'];assert sha(im['original_path'])==im['image_sha256'];return im['key']
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:checked=list(pool.map(check_image,d['images']))
    assert len(checked)==100
    source=read(ROOT/'downloaded_results/verified/predictions.json');ar=np.load(ROOT/'downloaded_results/verified/heatmaps.npz',allow_pickle=False)
    grids=np.load(OUT/'compact_outputs/compact_heatmaps.npz',allow_pickle=False);yy,xx=np.mgrid[:14,:14];valid=((xx-6.5)**2+(yy-6.5)**2<6.9**2)
    for m in new:
        si=next(i for i,s in enumerate(source) if s['job']==m['job'] and s['phase']=='final');lookup={r['key']:(i,r) for i,r in enumerate(source[si]['records'])}
        for r in m['records']:
            oi,s=lookup[r['key']];mi,ri=r['heat_grid_index'];assert r['classification_logit']==s['classification_logit'] and r['predictions']==s['predictions']
            for name,src in [('objectness_uint8','objectness'),('P_uint8','P')]:assert np.array_equal(grids[name][mi,ri],ar[src][si,oi]*valid)
    health=json.loads(get('/api/health'));assert health['images']==100 and health['models']==105
    api=json.loads(get('/api/data'));assert api==d
    assert json.loads(get('/api/reviews'))=={} and list((OUT/'state/current').glob('*.json'))==[]
    assert b'<title>' in get('/report.html')
    # Compare both returned heat overlays with independent CPU rendering from the compressed source grids.
    samples=[]
    for m in new:
        for r in m['records'][:4]:
            im=next(x for x in d['images'] if x['key']==r['key']);mi,ri=r['heat_grid_index']
            for kind,arr,url in [('objectness','objectness_uint8','heat'),('P','P_uint8','pattern')]:
                grid=grids[arr][mi,ri];h=np.asarray(Image.fromarray(grid).resize((440,440),Image.Resampling.BILINEAR));rgb=cv2.cvtColor(cv2.applyColorMap(h,cv2.COLORMAP_TURBO),cv2.COLOR_BGR2RGB)
                original=np.asarray(Image.open(im['original_path']).convert('RGB'));buf=io.BytesIO();Image.fromarray(np.uint8(.55*original+.45*rgb)).save(buf,format='JPEG',quality=90)
                response=get(f'/{url}/{m["job"]}/{r["key"]}');assert response==buf.getvalue();samples.append([m['job'],r['key'],kind,hashlib.sha256(response).hexdigest()])
    for m in d['models_data']:
        assert len(m['records'])==100
        for r in m['records']:assert len(r['predictions'])<=1 and math.isfinite(r['classification_logit'])
    # Append concrete, bounded conclusions. Target predictions are not scored as if their truth were known.
    stats=read(OUT/'定位与分类描述统计.json');summary=read(ROOT/'downloaded_results/verified/summary.json')
    lines=['','## 本次读数的直接解释','',
      '在这100张图上，U0三个种子分别输出95/95/96个框，U3为95/95/97，U6为99/100/99。U6更倾向输出涡旋与框；这描述的是模型倾向，不能直接称召回率提高。',
      '三种子都存在框的图片中，最大中心差的中位数：U0约11.55像素，U3约7.16像素，U6约5.84像素；面积变异系数中位数约0.102、0.076、0.071。它们是在各配置自身“全部种子有框”子集上的统计，子集图数分别91、94、99，不是严格相同子集的因果比较；逐图表保留全部变化。',
      '另有93张真实验证图的图像级标签，可用于分类准确率；这不是当前100图的准确率，也不是定位指标。以下仅转录各组固定final的已有metrics，不重新前向：','',
      '|配置|seed26 正确/93|seed27 正确/93|seed28 正确/93|三种子平均准确率±样本标准差|','|---|---:|---:|---:|---:|']
    groups=[]
    for mode in ('U0','U3','U6'):
        rr=[next(r for r in summary['records'] if r['job']==f'{mode}_seed{s}') for s in (26,27,28)];val=[r['metrics']['real_validation']['classification_accuracy'] for r in rr];correct=[r['metrics']['real_validation']['classification_correct'] for r in rr]
        lines.append('|'+ '|'.join(map(str,[mode,*correct,f'{statistics.mean(val)*100:.2f}% ± {statistics.stdev(val)*100:.2f}%']))+'|');groups.append(dict(id=mode,correct=correct,denominator=93,mean_accuracy=statistics.mean(val),sample_std=statistics.stdev(val)))
    lines+=['','这些记录支持“当前真实验证集上U6分类更好、100图输出更一致”的初步判断；它们尚未证明真实涡旋框边界更准。先逐图看是否仍追随亮带、框是否遗漏目标部分，再决定使用哪一配置。U3的分类收益也存在种子波动，不能只用seed26作结论。',
      '实际技术读图：固定001–004原图＋旧B11/U0/U3/U6，共20面板，框都显示在同一原图坐标；003/004中解冻模型部分框更宽，但不据此判定真伪。004的Objectness集中在中部亮曲线周围，而P范围更宽，延及周边亮带；两种图按实际不同数据展示。',
      '另看固定排序首个空框病例020：旧B11与U3为空，U0在左上亮区有框、U6在右上弯折处有框；页面保留全部差异。首个“分类非涡旋但有框”病例024：旧B11/U0/U3分类为非涡旋但仍各有框，U6分类为涡旋且有框，符合独立分类和定位读出。以上是展示核验和局部观察，不是对全100张的人工正确性审查。']
    with (OUT/'对照分析报告.md').open('a',encoding='utf-8') as f:f.write('\n'.join(lines)+'\n')
    # Insert the compact findings before the full audit table in the web report.
    report=(OUT/'report.html').read_text(encoding='utf-8');fragment='<h2>本次读数</h2><p>U0/U3/U6三种子框中心最大差的中位数约11.55 / 7.16 / 5.84像素（不同有框子集，稳定不等于正确）。U6每个种子在100张中判98–99张为涡旋，输出99–100个框，需人工检查是否过于积极。</p><p>固定final在93张真实验证图上的分类准确率，三种子均值±样本标准差：'+ '；'.join(f'{g["id"]} {g["mean_accuracy"]*100:.2f}% ± {g["sample_std"]*100:.2f}%' for g in groups)+'。这是图像分类结果，不是当前100图的定位准确率。</p>'
    report=report.replace('<h2>每个模型',fragment+'<h2>每个模型',1);(OUT/'report.html').write_text(report,encoding='utf-8')
    save(OUT/'真实验证93图分类三种子汇总.json',groups)
    visual=dict(status='TECHNICAL_VISUAL_PASS',actual_browser_view=True,browser_url='http://127.0.0.1:8076/',checked_fixed_images=['target_T0001','target_T0002','target_T0003','target_T0004'],checked_models=['B11_seed26','U0_seed26','U3_seed26','U6_seed26'],original_plus_box_panels=20,
        objectness_and_P_actual_view='target_T0004',empty_case='target_T0020',class_negative_with_box_case='target_T0024',
        observations=['001–004 show the same originals with each models own orange box; no manual box selected.', '003/004 unfreezing changes box width/extent, without assigning ground-truth correctness.', '004 Objectness is more concentrated; P extends to neighboring bright band regions.', '020 preserves B11/U3 empty outputs and U0/U6 different bright-region boxes.', '024 preserves negative image class with a box for B11/U0/U3; U6 image class positive with a box.', 'Old P is explicitly unavailable, with original-plus-box fallback label, not fabricated heat.'],
        semantic_accuracy_review='pending_user',all100_semantically_reviewed=False,old_human_reviews_untouched=True,
        image_sha256={im['key']:im['image_sha256'] for im in d['images'] if im['key'] in ['target_T0001','target_T0002','target_T0003','target_T0004','target_T0020','target_T0024']})
    save(OUT/'technical_visual_acceptance.json',visual)
    files=[p for p in OUT.rglob('*') if p.is_file() and not any(part in ('state','logs','__pycache__') for part in p.relative_to(OUT).parts) and p.name!='completion_receipt.json']
    receipt=dict(status='PASS',training_completed_china='2026-11-06T05:21:38+08:00',core_jobs=9,new_jobs=8,reused=['U0_seed26'],core_updates=63180,new_formal_updates=56160,
        audit_archive_sha256=sha(ROOT/'downloaded_results/audit_bundle.tar.gz'),results_archive_sha256=sha(ROOT/'downloaded_results/results_compact.tar.gz'),
        current_images_sha_verified=100,http_original_bytes_sha_verified=100,all_900_new_final_rows_match_original=True,all_1800_new_heat_grids_match_source=True,http_heat_overlay_samples_verified=len(samples),
        models_shown=105,new_models=9,historical_models=96,predictions=10500,source_and_final_new_predictions_retained=3186,
        new_encoder_forwards_for_this_delivery=0,new_task_forwards_for_this_delivery=0,new_optimizer_updates_for_this_delivery=0,
        real_localization_metrics_computed=False,technical_visual_acceptance=sha(OUT/'technical_visual_acceptance.json'),human_truth_created_by_agent=False,
        old_result_and_annotation_files_modified=False,url='http://127.0.0.1:8076/',report=str(OUT/'对照分析报告.md'),remote_raw='/root/autodl-tmp/qwen_unfreeze_fast_v2_20261105/run/<job>/final/raw',
        code_sha256={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),ROOT/'review/build_morning_review.py',OUT/'review_server.py',OUT/'launch_review.py']},
        files_sha256={str(p.relative_to(OUT)):sha(p) for p in files},
        limitations=['Target100 has incomplete/unverified localization truth; no real localization F1/IoU computed.', 'Only fixed first4 plus defined empty/conflicting cases visually inspected, not all100 semantic review.', 'Historical96 P grids were not downloaded; UI marks absence; new9 both P and Objectness included.', 'U0_seed26 reused old arithmetic implementation, other8 use numerically qualified accelerated execution.', 'Historical B11 is a historical reference, not an isolated unfreezing control.'],
        local_transfer_history='One manually transcribed receipt hash had an extra digit and was rejected before extraction; erroneous receipt preserved, corrected receipt verified against remote audit-bundle copy. No inference or training repeated.')
    save(OUT/'completion_receipt.json',receipt)
    status=dict(status='DELIVERED',core_completed=9,core_total=9,core_formal_updates=63180,all_workers_exit0=True,coordinator_exit0=True,
        url=receipt['url'],report=receipt['report'],completion_receipt=str(OUT/'completion_receipt.json'),completion_receipt_sha256=sha(OUT/'completion_receipt.json'),new_delivery_forwards=0,new_delivery_updates=0,
        checked_china=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),automation_id='100',automation_should_pause=True)
    (ROOT/'deployment/followup_history').mkdir(exist_ok=True)
    save(ROOT/'deployment/followup_history/20261106_morning_delivery.json',status);save(ROOT/'deployment/followup_status.json',status)
    print(json.dumps(dict(status='PASS',images=100,models=105,heat_http_checks=len(samples),new_updates=0,groups=groups,url=status['url']),ensure_ascii=False))

if __name__=='__main__':main()
