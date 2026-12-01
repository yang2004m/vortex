from pathlib import Path
import json,hashlib,collections,csv,datetime
root=Path(__file__).resolve().parent.parent;src=Path('C:/Users/DeepLearningGroup/Desktop/classification/classification/形态到极光定位桥梁_20261018/data');out=root/'review/data_readiness';out.mkdir(exist_ok=True)
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
candidates=read(src/'candidates.json')['records'];annotations={r['id']:r for r in read(src/'annotations.json')['records']};legacy=read(root/'data/legacy39.json')['records'];legacy_groups={r['group_id'] for r in legacy};legacy_sha={r['sha256'] for r in legacy};rows=[];template=[]
for r in candidates:
 assert sha(Path(r['path']))==r['sha256'];a=annotations[r['id']];assert a['image_sha256']==r['sha256'];ready=bool(a.get('human_confirmation') and a.get('full_image_review') and a.get('status') not in ['unreviewed','unknown'])
 rows.append({'id':r['id'],'filename':r['filename'],'path':r['path'],'width':r['width'],'height':r['height'],'image_sha256':r['sha256'],'date_group':r['group_id'],'original_candidate_partition_preserved':r['partition'],'overlaps_legacy39_date_group':r['group_id'] in legacy_groups,'exact_duplicate_of_legacy39':r['sha256'] in legacy_sha,'annotation_status':a['status'],'human_full_review_ready':ready})
 template.append({'id':r['id'],'image_sha256':r['sha256'],'status':'unreviewed','human_confirmation':False,'full_image_review':False,'boxes_original_xyxy':None,'uncertain_regions':None,'reviewer':'','notes':'Unknown is not negative. Do not populate from model predictions.'})
with (out/'待人工完整标注清单.csv').open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
dump(out/'annotations_blank_template.json',{'coordinate_system':'original pixels, xyxy','review_protocol':'preserve existing target definition; full image review, include all objects; explicit uncertain status; no automatic semantic exclusion of rings/arcs','records':template})
summary={'candidate_images':len(rows),'human_full_review_ready':sum(r['human_full_review_ready'] for r in rows),'status_counts':dict(collections.Counter(r['annotation_status'] for r in rows)),'original_partition_counts':dict(collections.Counter(r['original_candidate_partition_preserved'] for r in rows)),'same_legacy_date_images':sum(r['overlaps_legacy39_date_group'] for r in rows),'different_legacy_date_images':sum(not r['overlaps_legacy39_date_group'] for r in rows),'exact_legacy_duplicates':sum(r['exact_duplicate_of_legacy39'] for r in rows),'no_candidate_used_in_current_training':True,'unknown_is_not_negative':True,'not_fresh_or_external_blind_data':'Existing20261018 candidate pool from original train4380; may have prior unsupervised exposure/selection and same events. Date-disjoint from39 is not independence.','source_candidates_sha256':sha(src/'candidates.json'),'source_annotations_sha256':sha(src/'annotations.json'),'time':datetime.datetime.now(datetime.timezone.utc).isoformat()};dump(out/'readiness_summary.json',summary)
text='''# 后续标注与项目验收准备

这份清单沿用2026-10-18已经选出的48图候选队列，原分区不改，不导出新的预测图库。所有图片只读引用原路径，文件SHA已核对。图片的原图级0/1标签不向标注模板提供，不能当空间真值或无目标证明。

待人工完整标注清单.csv列出已有候选、日期、原分区及是否与历史39图日期重叠。annotations_blank_template.json中boxes=null明确表示未知，不表示无目标。未经逐图人工完整审核的空列表也不能作为负图。

标注时：

1. 继续现有目标定义，框住每一个可确认的涡旋结构，保留完整范围；相邻或S形结构归属不确定时单独写uncertain，不凭固定一圈或圆环规则自动修改定义。
2. 从整张图找全目标，记录遮挡/模糊/归属不确定；不能只确认模型已经画出的框。模型预测不填入模板，避免确认偏差。
3. 只有明确完成整图审核且确认无目标，才记录reviewed_negative和空boxes；所有未审核图继续unreviewed/null。
4. 先固定标注与分组方案，再训练和评估。原train/dev/test候选分区保留；本清单不自动投入训练或挑阈值。
5. 若要检验真正的新事件泛化，还需原有候选池之外的新日期/事件，核对同源内容及专家定义。当前48图来自原train4380与历史候选选择，不能改称外部盲测。

本地自动工作可完成训练、来源/数值/读图审计与结果报告；新的专家确认和新独立事件数据不能由程序虚构。现阶段不能把“运行结束”写成整个科研项目已经完成。
'''
(out/'标注与验收说明.md').write_text(text,encoding='utf-8');print(json.dumps(summary,ensure_ascii=True))
