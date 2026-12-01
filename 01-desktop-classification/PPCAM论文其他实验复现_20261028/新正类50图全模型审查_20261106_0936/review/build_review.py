"""Verify downloaded50-positive inference and create a separate explicit-human review store."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,collections,csv,hashlib,json,math,shutil,tarfile
import numpy as np
ROOT=Path(__file__).resolve().parent
TEMPLATE=ROOT.parent/'Qwen视觉解冻加速_20261105/review/100图冻结解冻对照_20261106_0600'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def save(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8388608),b''):h.update(b)
    return h.hexdigest()
def extract(archive,dest):
    dest.mkdir(exist_ok=False)
    with tarfile.open(archive,'r:*') as t:
        seen=set()
        for m in t:
            assert m.isfile() and not m.name.startswith('/') and '..' not in Path(m.name).parts and m.name not in seen
            seen.add(m.name);p=(dest/m.name).resolve();assert p.is_relative_to(dest.resolve());p.parent.mkdir(parents=True,exist_ok=True)
            with t.extractfile(m) as a,p.open('xb') as b:shutil.copyfileobj(a,b)

def main(a):
    archive=ROOT/'downloaded/positive_delivery.tar';assert sha(archive)==a.sha
    extract(archive,ROOT/'downloaded/delivery');dl=ROOT/'downloaded/delivery'
    assert read(dl/'worker_exit.json')['exit_code']==read(dl/'process_exit.json')['exit_code']==0
    assert sha(dl/'positive_results.tar.gz')==read(dl/'archive_receipt.json')['sha256']
    extract(dl/'positive_results.tar.gz',ROOT/'verified_remote');remote=ROOT/'verified_remote';receipt=read(remote/'completion_receipt.json')
    assert receipt['status']=='PASS' and receipt['models']==105 and receipt['positive_images']==50 and receipt['positive_prediction_rows']==5250
    assert receipt['new_optimizer_updates']==0 and receipt['new_encoder_forwards']==644
    assert receipt['counts']['head_images_started']==receipt['counts']['head_images_completed']==6930
    for key,count in [('shared_frozen_encoder',50),('own_encoder',594)]:assert receipt['counts'][key+'_images_started']==receipt['counts'][key+'_images_completed']==count
    assert sha(ROOT/'positive_infer.py')==receipt['code_sha256']
    assert sha(ROOT/'positive_manifest.json')==sha(remote/'positive_manifest.json')==receipt['positive_manifest_sha256']
    assert sha(ROOT/'frozen_evaluation_policy.json')==receipt['policy_sha256']
    for n,h in receipt['files_sha256'].items():assert sha(remote/n)==h,n
    out=ROOT/'review';out.mkdir(exist_ok=False);(out/'compact_outputs').mkdir();(out/'data/images').mkdir(parents=True)
    meta=read(ROOT/'positive_manifest.json');models=read(ROOT/'model_reference.json');models_data=[];images=[];objects=[];patterns=[];flat=[];summaries=[]
    yy,xx=np.mgrid[:14,:14];valid=((xx-6.5)**2+(yy-6.5)**2<6.9**2)
    for r in meta:
        im=dict(key=r['key'],id=r['id'],filename=r['filename'],width=440,height=440,image_sha256=r['image_sha256'],
                original_path=r['original_path'],image='data/images/'+r['image_sha256']+'.jpg',
                frame_name_training_overlap=r['frame_name_training_overlap'],frame_identifier=r['frame_identifier'],
                frame_identifier_matches_existing_real_data=r['frame_identifier_matches_existing_real_data'],
                user_image_label=1,domain='new_positive',localization_status='PENDING_HUMAN_REVIEW')
        p=ROOT/r['image'];assert sha(p)==r['image_sha256'];shutil.copyfile(p,out/im['image']);images.append(im)
    keys=[r['key'] for r in meta]
    for mi,m in enumerate(models):
        folder=remote/'results'/m['job'];records=read(folder/'predictions.json');ir=read(folder/'inference_receipt.json')
        assert ir['status']=='PASS' and ir['parity']['status']=='PASS' and ir['classifier_trained']==m['classifier_trained']
        assert [r['key'] for r in records]==keys and len(records)==50
        with np.load(folder/'raw_maps.npz',allow_pickle=False) as raw:
            obj=np.array(raw['objectness']);pat=np.array(raw['P']);boxes=np.array(raw['boxes_normalized_xyxy'])
        assert obj.shape==pat.shape==(50,14,14) and boxes.shape==(50,196,4)
        assert np.isfinite(obj).all() and np.isfinite(pat).all() and np.isfinite(boxes).all()
        objects.append(np.uint8(np.clip(obj,0,1)*255)*valid);patterns.append(np.uint8(np.clip(pat,0,1)*255)*valid)
        rows=[]
        for ri,(r,im) in enumerate(zip(records,images)):
            assert r['image_sha256']==im['image_sha256'] and r['label']==1 and math.isfinite(r['classification_logit']) and len(r['predictions'])<=1
            if r['predictions']:
                p=r['predictions'][0];b=p['xyxy'];assert 0<=b[0]<b[2]<=440 and 0<=b[1]<b[3]<=440 and p['score']>=.3
                np.testing.assert_allclose(np.array(b),boxes[ri,p['grid_index']]*440,rtol=0,atol=.0001)
            rows.append(dict(key=r['key'],classification_logit=r['classification_logit'],predictions=r['predictions'],heat_grid_index=[mi,ri]))
            flat.append(dict(configuration=m['id'],job=m['job'],seed=m['seed'],image_key=im['key'],filename=im['filename'],
                classifier_trained=m['classifier_trained'],classification_logit=r['classification_logit'],predicted_label=int(r['classification_logit']>=0),
                prediction_box=json.dumps(r['predictions'][0]['xyxy'] if r['predictions'] else None),objectness_score=r['predictions'][0]['score'] if r['predictions'] else None,
                human_box_status='PENDING',frame_name_training_overlap=im['frame_name_training_overlap']))
        models_data.append(dict(**m,records=rows,has_pattern=True,phase='final',origin='本次9次解冻对照' if m['id'].startswith('U') else '历史96次消融',
                                inference_receipt=ir,predictions_sha256=sha(folder/'predictions.json')))
        summaries.append(dict(job=m['job'],configuration=m['id'],seed=m['seed'],classifier_trained=m['classifier_trained'],
                              predicted_positive=ir['predicted_positive'],boxes=50-ir['empty_boxes'],empty_boxes=ir['empty_boxes']))
    assert len(flat)==5250 and len(models_data)==105
    np.savez_compressed(out/'compact_outputs/compact_heatmaps.npz',objectness_uint8=np.array(objects),P_uint8=np.array(patterns))
    data=dict(images=images,models_data=models_data,dataset_path=str(ROOT.parent.parent/'000/11'),configurations=35,models=105,seeds=[26,27,28],
              image_rows=50,prediction_rows=5250,phase='fixed final',scope_note='New50 positives, all localization candidates pending explicit human selection',
              new_optimizer_updates=0,new_inference_forwards=5250)
    save(out/'review_data.json',data);save(out/'定位与分类输出统计.json',summaries)
    with (out/'全部5250条预测.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(flat[0]));w.writeheader();w.writerows(flat)
    server=(TEMPLATE/'review_server.py').read_text(encoding='utf-8')
    server=server.replace("Image.open(self.images[key]['original_path'])","Image.open(self.root/self.images[key]['image'])")
    server=server.replace("self.file(store.images[key]['original_path'])","self.file(store.root/store.images[key]['image'])")
    # Keep both original-image provenance and frozen image bytes; never write originals.
    (out/'review_server.py').write_text(server,encoding='utf-8')
    page=(TEMPLATE/'index.html').read_text(encoding='utf-8')
    page=page.replace('100张真实极光 · 冻结与解冻对照','新正类50张 · 全105模型选框')
    page=page.replace('冻结与解冻 · 100张真实图同图对照','新正类50张 · 全105模型人工选框')
    page=page.replace('classification\\1 · 100张原图','classification\\000\\11 · 50张新正类')
    page=page.replace('9/9已完成 · 05:21结束','105/105模型推理已完成 · 所有框待人工确认')
    page=page.replace('${rr.length}/100','${rr.length}/${data.images.length}')
    page=page.replace('P结构热图＋预测框（本次9模型）','P结构热图＋预测框（全部模型）')
    page=page.replace('此帧有训练版本','此帧有训练/验证版本')
    page=page.replace('旧P未下载','P未下载')
    # A user-designated image class is a hint, never an automatically saved box.
    page=page.replace('分数未作校准，请以目标形态和范围判断。','目录类别为正类；最终框仍须你确认。分数未作校准，请以目标形态和范围判断。')
    (out/'index.html').write_text(page,encoding='utf-8')
    launch=(TEMPLATE/'launch_review.py').read_text(encoding='utf-8').replace('images=100,models=105','images=50,models=105')
    (out/'launch_review.py').write_text(launch,encoding='utf-8')
    for p in (out/'review_server.py',out/'launch_review.py'):compile(p.read_text(encoding='utf-8'),str(p),'exec')
    test=ROOT.parent/'B方案_云端完整消融_20261104/review/32配置同图推理对比_20261105/test_review_store.py'
    shutil.copyfile(test,out/'test_review_store.py')
    save(out/'scope_receipt.json',dict(status='PASS',images=50,models=105,historical_models=96,new_models=9,predictions=5250,
        review_data_sha256=sha(out/'review_data.json'),input_archive_sha256=a.sha,new_optimizer_updates=0,
        encoder_images=644,head_images=6930,parity_head_images=1680,human_reviews_initial=0,
        all_P_maps_available=True,heatmap_display='absolute0..1 uint8, original circular valid-grid mask, bilinear, turbo, .55 original+.45 heat',
        source_seals_unchanged=True,model_results_are_not_human_annotations=True,
        full_precision_raw=str(remote/'results/<job>/raw_maps.npz')))
    info=read(ROOT/'preparation_receipt.json')
    notes='''# 新正类50张：全部105模型审查\n\n这50张来自 classification/000/11，全部35配置×3种子均使用原固定final权重和原阈值0.3，只推理，不训练。\n\n## 如何选框\n1. 右侧查看各模型候选；点击“采用此框”只放入左侧草稿。\n2. 左侧拖动框或四角调整，也可以重新画框。\n3. 点击“保存这张”或“保存并下一张”，才写入人工标注。\n4. “全部35配置”＋种子“全部三个种子”，可同时查看105模型。\n5. 可以切换objectness或P热图，也可放大查看。空输出不隐藏，无法直接采用空框；你仍可手动画框。\n\n标注自动保存到本新目录state/current，修改历史在state/history。页面提供JSON/CSV导出。旧100张标注和旧审查页不修改。\n\n## 范围与限制\n- 新50张尚无人工确认定位框，本次不计算定位F1或自动判定哪个候选正确。\n- CLASS0分类头未训练，界面明确标记；分类概率与objectness定位分独立、均未校准。\n- 18张对应训练帧、3张对应验证帧，页面显示提示；另3张对应原test_unboxed帧。\n- 以原图连续xyxy保存坐标，每张最多选一个主要目标框；候选来源、人工修改和版本都会记录。\n- 新增编码器前向644、任务头前向6930（其中1680为旧输出复核），新增优化0。\n'''
    (out/'使用说明.md').write_text(notes,encoding='utf-8')
    report=['<!doctype html><meta charset="utf-8"><title>新50张推理说明</title><style>body{font:17px system-ui;max-width:1000px;margin:35px auto;line-height:1.7}td,th{padding:8px;border-bottom:1px solid #ddd}table{border-collapse:collapse}</style><h1>新正类50张：全105模型推理</h1><p><a href="/">返回人工选框页面</a></p><p>全部5250条预测已完成。所有最终框由你确认，不自动采用任何模型候选。</p><p>18张对应训练帧、3张对应验证帧；界面逐图提示。旧100张人工标注未修改。</p><p>分类为独立图像分类输出；定位分为objectness。阈值保持0.3，空框保留，CLASS0分类头未训练。</p><table><tr><th>模型</th><th>预测正类/50</th><th>有框/50</th><th>空框</th></tr>']
    for s in summaries:
        report.append(f"<tr><td>{s['job']}</td><td>{s['predicted_positive'] if s['classifier_trained'] else '分类头未训练'}</td><td>{s['boxes']}</td><td>{s['empty_boxes']}</td></tr>")
    report.append('</table>');(out/'report.html').write_text(''.join(report),encoding='utf-8')
    (out/'打开审查页面.ps1').write_text('& "D:/CodexEnvs/classification/python.exe" -B "$PSScriptRoot/launch_review.py"\n',encoding='utf-8-sig')
    shutil.copyfile(__file__,out/Path(__file__).name)
    assert not (out/'state/current').exists()
    save(out/'build_receipt.json',dict(status='PASS',utc=datetime.now(timezone.utc).isoformat(),images=50,models=105,predictions=5250,
        old_results_and_human_labels_untouched=True,human_reviews_initial=0,source_worker_exit=0,source_process_exit=0,
        all_parity_passed=True,new_optimizer_updates=0,encoder_images=644,head_images=6930,
        files_sha256={p.relative_to(out).as_posix():sha(p) for p in out.rglob('*') if p.is_file()}))
    print(json.dumps(dict(status='PASS',review=str(out),core=[s for s in summaries if s['configuration'] in ('B11','U0','U3','U6')]),ensure_ascii=False,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--sha',required=True);main(p.parse_args())
