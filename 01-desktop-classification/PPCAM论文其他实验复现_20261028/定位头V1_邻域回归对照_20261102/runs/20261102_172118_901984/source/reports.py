"""CPU audit and static, offline-readable report. No model inference or metric selection."""
from pathlib import Path
import argparse,csv,hashlib,html,json,math,shutil
import numpy as np
from PIL import Image,ImageDraw
from common import ROOT,SOURCE_RUN,REAL_SOURCE,read,write,sha,verify_own_source,verify_bound_inputs,utc,Budget
from vendor.metrics import iou_matrix,evaluate

def diagnostic(predictions):
    known=sum(len(r['known_boxes']) for r in predictions);matches=0;raw_matches=0;outputs=0;areas=[];distances=[];ious=[]
    for r in predictions:
        p=r['candidate'];outputs+=int(r['output_present'])
        if not r['known_boxes']:continue
        assert len(r['known_boxes'])==1
        a=np.array(p['xyxy']);b=np.array(r['known_boxes'][0]);iou=float(iou_matrix([a],[b])[0,0])
        raw_matches+=int(iou>=.5);matches+=int(r['output_present'] and iou>=.5)
        areas.append(float(np.prod(a[2:]-a[:2])/np.prod(b[2:]-b[:2])))
        distances.append(float(np.linalg.norm((a[:2]+a[2:]-b[:2]-b[2:])/2)));ious.append(iou)
    return {'images':len(predictions),'known_boxes':known,'matched_known_boxes_at_frozen_threshold':matches,'known_annotation_recall':matches/known if known else None,
            'top1_matches_ignoring_score_diagnostic_only':raw_matches,'median_top1_area_divided_by_known_box_area':float(np.median(areas)),
            'median_top1_center_error_pixels':float(np.median(distances)),'median_top1_iou':float(np.median(ious)),
            'output_images':outputs,'unmatched_outputs_pending_review':outputs-matches,'precision':None,'f1':None,
            'label_completeness':'possible missing labels; unmatched output not confirmed FP'}

def decoded_np(logits,raw,variant):
    idx=int(logits.argmax());y,x=divmod(idx,14)
    offset=np.tanh(raw[:2,y,x])*.5 if variant=='baseline' else raw[:2,y,x]
    center=(np.array([x+.5,y+.5])+offset)/14
    wh=1/(1+np.exp(-raw[2:,y,x].astype(np.float64)))
    box=np.clip(np.r_[center-wh/2,center+wh/2],0,1)*440
    return float(1/(1+np.exp(-float(logits[y,x])))),box

def build(run):
    import torch
    verify_own_source(run);verify_bound_inputs(run)
    c=read(run/'resolved_config.json');Budget(run,c).check(True)
    names=[f'{a}_{v}' for a in c['encoders'] for v in c['training_variants']]
    summaries={n:read(run/n/'summary.json') for n in names}
    initial={n:read(run/n/'initialization.json') for n in names}
    assert len({s['sample_order_sha256'] for s in summaries.values()})==1
    assert len({v['shared_head_sha256'] for v in initial.values()})==1
    for arm in c['encoders']:assert initial[f'{arm}_baseline']['head_sha256']==initial[f'{arm}_v1']['head_sha256']
    check_receipt={}
    for name,s in summaries.items():
        assert s['updates']==900 and s['attempts_started']==900 and s['status']=='completed'
        events=[json.loads(line) for line in (run/name/'journal.jsonl').read_text(encoding='utf-8').splitlines()]
        completed=[e['update'] for e in events if e['event']=='update_completed'];started=[e['attempt'] for e in events if e['event']=='batch_started']
        assert completed==started==list(range(1,901))
        latest=torch.load(run/name/'latest.pt',map_location='cpu',weights_only=False)
        assert latest['state']['updates']==900 and latest['manifest_sha256']=='e83266d0e6da601d4aa4b3d42c4e1dbd88e0e33f163c66be848caaeacfe1c61e'
        steps={int(v['step']) for v in latest['optimizer']['state'].values()}
        assert steps=={900}
        best=torch.load(run/name/'best.pt',map_location='cpu',weights_only=False)
        assert best['state']['updates']==s['best_update'] and best['state']['variant']==s['variant']
        assert sha(run/name/'best.pt')==s['best_checkpoint_sha256']
        for k in ['torch_rng','cuda_rng','numpy_rng','python_rng']:assert k in best and k in latest
        predictions=read(run/name/'test_predictions.json')
        assert len(predictions)==384
        metric=evaluate(predictions,s['threshold'],.5)
        assert metric==read(run/name/'test_metrics.json')
        ctr=s['counters'];assert ctr['train_head_forward_images']==14400 and ctr['validation_head_forward_images']==6912 and ctr['test_head_forward_images']==384 and ctr['new_encoder_forward_images']==0
        check_receipt[name]={'updates':900,'attempts':900,'optimizer_step':900,'checkpoint_and_rng':'PASS','sampling_order_sha256':s['sample_order_sha256']}
    for label in names+['real_qwen','real_mobilenet','cpu_selftest']:
        exit=read(run/f'{label}_process_exit.json');assert exit['exit_code']==0 and exit['durable_process_wait']
    real={};realpred={};decoded_checks=0
    expected_ids=[r['id'] for r in read(run/'real_selection_manifest.json')['records']]
    for arm in c['encoders']:
        comp=read(run/'real_readout'/arm/'completion.json');assert comp['new_real_encoder_forward_images']==30 and comp['new_real_head_forward_images']==60 and comp['new_real_optimization']==0
        for variant in c['training_variants']:
            name=f'{arm}_{variant}';preds=read(run/'real_readout'/arm/f'predictions_{variant}.json')
            assert [r['id'] for r in preds]==expected_ids
            assert read(run/'real_readout'/arm/f'receipt_{variant}.json')['checkpoint_sha256']==summaries[name]['best_checkpoint_sha256']
            for r in preds:
                assert r['threshold']==summaries[name]['threshold'] and r['output_present']==(r['candidate']['score']>=r['threshold'])
                with np.load(run/'real_readout'/arm/'raw'/f"{r['id']}_{variant}.npz",allow_pickle=False) as z:score,box=decoded_np(z['objectness_logits'],z['raw_boxes'],variant)
                assert abs(score-r['candidate']['score'])<1e-6 and np.allclose(box,r['candidate']['xyxy'],atol=2e-4,rtol=0)
                decoded_checks+=1
            real[name]=diagnostic(preds);realpred[name]=preds
    write(run/'real_diagnostics.json',real)
    fields=['model','variant','formal_updates','best_update','threshold','synthetic_test_f1','synthetic_test_precision','synthetic_test_recall','real_matched_known_boxes','real_known_annotation_recall','real_top1_matches_ignoring_score','real_median_area_ratio','real_median_center_error_pixels','real_median_iou','real_f1']
    with (run/'comparison.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(fields)
        for name,s in summaries.items():
            d=real[name];t=s['test'];w.writerow([s['arm'],s['variant'],900,s['best_update'],s['threshold'],t['f1'],t['precision'],t['recall'],d['matched_known_boxes_at_frozen_threshold'],d['known_annotation_recall'],d['top1_matches_ignoring_score_diagnostic_only'],d['median_top1_area_divided_by_known_box_area'],d['median_top1_center_error_pixels'],d['median_top1_iou'],'not_identifiable_with_incomplete_labels'])
    (run/'gallery').mkdir(exist_ok=False);(run/'gallery/images').mkdir()
    selected=read(run/'real_selection_manifest.json')['records'];cards=[]
    for i,r in enumerate(selected):
        src=REAL_SOURCE/r['input_copy'];assert sha(src)==r['sha256']
        dest=run/'gallery/images'/f"{r['id']}_original.jpg";shutil.copy2(src,dest)
        figures=[]
        for name in names:
            p=realpred[name][i];im=Image.open(src).convert('RGB');d=ImageDraw.Draw(im)
            for b in r['known_boxes']:d.rectangle(b,outline='#00e5ff',width=2)
            d.rectangle(p['candidate']['xyxy'],outline='#ffe04b',width=3)
            rel=f"gallery/images/{r['id']}_{name}.png";im.save(run/rel)
            figures.append(f'<figure><img loading="lazy" src="{rel}"><figcaption>{name} · 分数{p["candidate"]["score"]:.4f} / 阈值{p["threshold"]:.2f} · {"已输出" if p["output_present"] else "低分候选，原阈值下无输出"}</figcaption></figure>')
        cards.append(f'<article><h2>{i+1:02d} · {html.escape(r["filename"])}</h2><p>青色＝已有人工框；黄色＝最高分候选（含低分），不是所有候选中按人工框挑出的最好框。可能漏标。</p><details><summary>查看未画框原图</summary><img style="max-width:440px" src="gallery/images/{r["id"]}_original.jpg"></details><div class="panels">'+''.join(figures)+'</div></article>')
    synth=[];realrows=[]
    for name,s in summaries.items():
        t=s['test'];d=real[name]
        synth.append(f'<tr><td>{name}</td><td>900</td><td>{s["best_update"]}</td><td>{s["threshold"]:.2f}</td><td>{t["f1"]:.4f}</td><td>{t["precision"]:.4f}</td><td>{t["recall"]:.4f}</td></tr>')
        realrows.append(f'<tr><td>{name}</td><td>{d["matched_known_boxes_at_frozen_threshold"]}/20</td><td>{d["top1_matches_ignoring_score_diagnostic_only"]}/20</td><td>{d["median_top1_area_divided_by_known_box_area"]:.2f}</td><td>{d["median_top1_center_error_pixels"]:.1f}</td><td>{d["median_top1_iou"]:.3f}</td></tr>')
    page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>定位头V1对照结果</title><style>body{background:#111820;color:#edf1f5;font:16px system-ui;max-width:1400px;margin:auto;padding:20px}p{line-height:1.7}table{border-collapse:collapse;width:100%}td,th{padding:10px;border-bottom:1px solid #53697b}article{background:#1d2a37;margin:24px 0;padding:15px}.panels{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px}figure{margin:0}img{width:100%}a{color:#a5d9ff}figcaption{padding:9px;line-height:1.6}@media(max-width:550px){.panels{grid-template-columns:1fr}}</style><h1>定位头V1：邻域回归＋跨网格中心偏移</h1><p>四组定位头均从头训练900次，编码器冻结；同一合成数据、同一采样顺序。合成特征受签复用，无新合成编码器前向。没有真实标注训练、没有根据真实结果选择阈值或权重。V1宽高参数化、目标分数损失和5×SmoothL1＋GIoU系数保持不变；V1训练时取消框裁剪以保留越界梯度。</p><h2>合成留出测试：每组最佳权重仅评估一次</h2><table><tr><th>组别</th><th>更新</th><th>最佳更新</th><th>验证阈值</th><th>定位F1</th><th>Precision</th><th>Recall</th></tr>'''+''.join(synth)+'''</table><h2>真实30张：开发诊断</h2><p>20张已有单框、10张旧记录无目标；可能漏标，不计算完整真实Precision或定位F1。忽略分数的Top1匹配仅为诊断。面积比、中心偏差、IoU中位数都使用20张有已有框的图片，包含低分最高候选。</p><table><tr><th>组别</th><th>原阈值匹配</th><th>忽略分数Top1匹配</th><th>面积比中位数</th><th>中心偏差px</th><th>IoU中位数</th></tr>'''+''.join(realrows)+'''</table><p>这不是新盲测集。旧合成测试集也已在前一实验中查看，不声称独立盲测或论文性能重现。固定预算课程与前一实验相同；不是掌握后自动晋级。未启动教师蒸馏或视觉编码器微调。</p><p><a href="comparison.csv">下载结果表</a> · <a href="integrity_audit.json">技术完整性核验</a> · <a href="real_diagnostics.json">真实诊断数值</a></p><h2>全部真实30张：旧头与修复头对照</h2>'''+''.join(cards)+'</html>'
    (run/'结果总览.html').write_text(page,encoding='utf-8')
    note=['# 定位头V1对照结果','', '该程序只修改定位头，V1为中心邻域加权回归、跨格线性中心偏移、训练框不裁剪。原头基线使用受签旧源码。', '', '四组各900次更新，真实图片不参与优化或选择。真实标注可能漏标，真实完整F1不计算。', '', '|组别|合成测试F1|真实已有框匹配|真实忽略分数Top1匹配|', '|---|---:|---:|---:|']
    for name,s in summaries.items():note.append(f'|{name}|{s["test"]["f1"]:.4f}|{real[name]["matched_known_boxes_at_frozen_threshold"]}/20|{real[name]["top1_matches_ignoring_score_diagnostic_only"]}/20|')
    note+=['','结果不能自动证明某模型理解了涡旋；CPU完整性PASS不等于定位能力PASS。请实际查看30张对照。','', '下一步只有在本修改显示有效后，才考虑质量分支、局部精修或教师学习。本程序不自动启动这些额外实验。']
    (run/'结果说明.md').write_text('\n'.join(note)+'\n',encoding='utf-8')
    write(run/'integrity_audit.json',{'utc':utc(),'status':'PASS','training':check_receipt,'same_schedule':True,'same_initial_head_within_encoder':True,'same_shared_head_across_encoders':True,'real_raw_decode_checks':decoded_checks,'real_labels_used_for_training_or_selection':False,'real_complete_f1_computed':False,'new_audit_model_forwards':0,'new_audit_optimization':0,'semantic_review':'pending human; generated gallery is not semantic acceptance','outputs_sha256':{p.name:sha(p) for p in [run/'comparison.csv',run/'结果总览.html',run/'real_diagnostics.json']}})
    print('CPU AUDIT PASS; report: '+str(run/'结果总览.html'),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);build(Path(p.parse_args().run))
