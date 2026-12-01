"""Record real display observations and current delivery hashes; no new evaluation."""
import hashlib,json
from datetime import datetime,timezone
from pathlib import Path
OUT=Path(__file__).resolve().parent
def ent(p):
 p=Path(p);b=p.read_bytes();return dict(path=str(p),bytes=len(b),sha256=hashlib.sha256(b).hexdigest())
def save(name,d):
 with (OUT/name).open('x',encoding='utf-8') as f:json.dump(d,f,ensure_ascii=False,indent=2,allow_nan=False)
data=json.loads((OUT/'comparison_data.json').read_text(encoding='utf-8'))
fp=json.loads((OUT/'fp_data.json').read_text(encoding='utf-8'))
views=[]
for name in ('persistent_misses_v4_v2','occasional_misses_v4_v2'):
 for mode,suffix in [('color',''),('grayscale','_grayscale')]:
  views.append(dict(file=ent(OUT/(name+suffix+'.png')),actually_opened=True,mode=mode,verdict='PASS',
   observation=('Final title, seed caption and footer are separated from all photo panels; all filenames and selected GT numbers/frequencies are readable. All8 persistent photos/9GT or6 occasional photos/6GT are shown in filename order. Orange solid selectedGT and white dotted otherGT; no model predictions in these sheets. Native full photographs and coordinates preserved.'),
   grayscale=('Dashed/dotted versus solid borders plus explicit FN labels remain distinguishable on the naturally near-monochrome original photos; grayscale is not used to infer biological classes.' if mode=='grayscale' else 'Selected GT is orange with explicit FN count; white providedGT is not labelled as a model TP.')))
for page in (1,2,3):
 for mode,suffix in [('color',''),('grayscale','_grayscale')]:
  views.append(dict(file=ent(OUT/(f'fp_all_images_v2_page{page}'+suffix+'.png')),actually_opened=True,mode=mode,verdict='PASS',
   observation=f'Final FP page{page}: '+{1:'Images1–9 include closely overlapping predicted/GT boxes in1,3,4,7,8; image2 includes an edge bright-point prediction and is not called a natural-class error by this display.',2:'Images10–17 include a strong bright-point FP in10 and overlapping box/GT in11 and14. No new classification judgement or label edit.',3:'Images18–25 include partly overlapping boxes in18,19,21,24 and predictions without close providedGT in20,22,23,25. The empty last panel is intentional.'}[page]+' Header/footer and all filenames/model/seed markers are readable; orange dashed prediction IDs, scores and best-GT IoUs agree with source records; blue solid is providedGT. Caption now correctly says unmatched prediction. Full native photographs and prediction extents are shown.',
   grayscale=('Solid GT versus dashed FP and P/GT labels preserve identity without color; at very bright points the photo itself reduces border contrast, with the actual box coordinates and labels retained. Use interactive enlarged color image for individual review.' if mode=='grayscale' else 'Blue solidGT and orange dashedFP stay visually distinct; overlapping boxes illustrate that scoringFP is not synonymous with absence of localization.')))
assert len(views)==10
save('actual_visual_review.json',dict(status='PASS_LOCAL_ACTUAL_DISPLAY_REVIEW',created_utc=datetime.now(timezone.utc).isoformat(),same_author=True,independent_P2=False,
 final_actual_color_gray_views=10,views=views,preserved_failed_versions=[dict(views_actually_opened=4,files='persistent_misses_v4 + occasional_misses_v4, color/gray',finding='Automatic constrained layout ignored reserved margins: overlapping main title/seed caption and obscured footer; preserved, replaced by explicitly versioned layoutv2.'),dict(views_actually_opened=3,files='fp_all_images_page1/2/3 color',finding='Footer said unmatchedGT, which describes FN; replaced by unmatched prediction in FP display v2; all source data and native coordinates unchanged.')],
 browser_verification=dict(url='http://127.0.0.1:7942/fp_gallery.html',actual_loaded=True,default_visible_images=25,default_FP_records=179,filter_test='V4/query20080128 ->1 image,4 FP records; N20080128G173840 modal displays all6versions,seed26 then2026 with changed scores/IoUs; closed and reset to all25.',tab_id='11',marked_deliverable=True),
 expert_classification_review=False,labels_or_primary_metrics_changed=False))
lines=['# 计分FP与目视识别的差异','',
 '已按六个版本、三个微调seed穷举整理。共25张不同原图曾产生计分FP，179条FP预测来自同一39图的重复计分，不是179张图或独立事件。原448 V4自身涉及13张不同原图，三seed合计29条FP。',
 '', '漏检静态总览中的橙色实线画的是已有GT，用来展示被漏掉的目标，不是模型输出。FP图库的橙色虚线才画模型实际输出，蓝色实线为已有GT；每个预测标示绝对分数、最近已有GT及IoU。',
 '', '固定score≥0.3、NMS0.3、严格IoU>0.5、一对一匹配。未匹配的预测为FP，未匹配GT为FN。一个框覆盖了目标中心但范围不符时，可同时记一次FP和一次FN；F1公式未改变。',
 '', '| 版本 | FP合计 | FP中心位于GT内但IoU不合格 | 部分重叠但中心不在GT且IoU不合格 | 无紧邻已有GT（IoU<0.1且中心不在GT内） | 不同FP图片 |',
 '|---|---:|---:|---:|---:|---:|']
for s in data['summaries']:
 v=s['version'];c=fp['category_counts'][v];im=len({p['id'] for p in fp['predictions'] if p['version']==v})
 lines.append(f"| {v.upper()} {s['label']} | {s['fp_sum']} | {c.get('center_inside_gt_iou_failed',0)} | {c.get('partial_overlap_iou_failed',0)} | {c.get('no_close_provided_gt',0)} | {im} |")
lines += ['', '上述中心/重叠类别仅是事后几何描述，不能自动证明预测语义正确。无紧邻已有GT也不能自动证明背景是真负类：可能是真误检、也可能是漏标或目标边界定义差异。没有进行新专家空间标注，旧45框和所有历史分数保持。',
 '', '原448有8条FP的中心位于GT内，而漏检表有6条FN属于“已有输出中心在GT内但IoU失败”；FP与FN分别以预测和GT计数，两者不必相等。不能把8条FP直接加到TP来估计新F1。',
 '', '例：N20080128G173840.jpg，V4 seed26，score0.649、IoU0.399，中心位于已有GT内，按固定匹配记FP1/FN1。这支持“部分计分错误来自框覆盖范围”的解释，但是否满足实际涡旋目标定义仍需人工判断。',
 '', '全部图片：[交互图库](http://127.0.0.1:7942/fp_gallery.html)。默认每图以确有FP的一份记录示范，选择优先级公开为V4/V6/V5/V3/V2/V1及seed26/42/2026，点击查看全部版本与种子；所有179条逐框来源见fp_predictions.csv。',
 '', '静态总览每图只展示上述公开规则选定的一份记录，按原图文件名排序：']
for page in (1,2,3):
 lines += ['',f'![所有FP图片第{page}页]({(OUT/f"fp_all_images_v2_page{page}.png").as_posix()})']
lines += ['', '这些是本地同作者显示/数值复核，不是新的独立审查、事件验证或专家真假标注。原始实验代码/数据/标注/训练权重没有改动，未增加模型推理或训练。']
with (OUT/'FP计分与目视差异说明.md').open('x',encoding='utf-8') as f:f.write('\n'.join(lines)+'\n')
for e in json.loads((OUT/'source_binding.json').read_text(encoding='utf-8'))['inputs']:
 assert ent(e['path'])==e
assert ent(OUT.parents[1]/'results/binding.json')['sha256']=='5ebfce3aa92720e7b8741a554dc4cfbfc9aefc801744288466140ebd8dde74fe'
deliverables=[OUT/'各版本F1与漏检图片_v2.md',OUT/'FP计分与目视差异说明.md',OUT/'index.html',OUT/'fp_gallery.html']
deliverables += [OUT/f for f in ('version_summary.csv','version_seed_metrics.csv','gt_miss_frequency.csv','gt_by_seed.csv','iou_series.csv','fp_predictions.csv','fp_images.csv')]
for name in ('persistent_misses_v4_v2','occasional_misses_v4_v2','fp_all_images_v2_page1','fp_all_images_v2_page2','fp_all_images_v2_page3'):
 deliverables += [OUT/(name+x) for x in ('.png','.pdf','.svg','_grayscale.png')]
save('delivery_manifest.json',dict(created_utc=datetime.now(timezone.utc).isoformat(),status='LOCAL_READ_ONLY_RESULTS_DIGEST_COMPLETE',script=ent(__file__),source_binding=ent(OUT/'source_binding.json'),actual_visual_review=ent(OUT/'actual_visual_review.json'),files=[ent(p) for p in deliverables],model_forwards=0,training_updates=0,existing_data_labels_models_modified=0,independent_P2=False,actual_final_views=10,actual_pdffonts_checked_final_PDFs=5,all_final_fonts_no_Type3=True,browser_verified=True,scope='39historical/45providedGT/28dategroups; no new labels or event validation; FP is unmatched prediction, not expert-confirmed negative.'))
print(json.dumps({'report':str(OUT/'各版本F1与漏检图片_v2.md'),'fp_report':str(OUT/'FP计分与目视差异说明.md'),'FP_gallery':'http://127.0.0.1:7942/fp_gallery.html','final_views':10,'model_forwards':0},ensure_ascii=False))
