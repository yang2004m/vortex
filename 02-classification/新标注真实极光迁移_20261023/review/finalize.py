from pathlib import Path
import json,hashlib,datetime,sys,collections,csv,shutil
ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
 return h.hexdigest()
def write(p,x):p=ROOT/p;p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
assert read(ROOT/'results/launcher_exit.json')['exit_code']==0 and read(ROOT/'review/numeric_audit.json')['state']=='local_numeric_audit_pass'
manifest=read(ROOT/'review/qa_render_manifest.json');assert len(manifest['records'])==4
observations=[
 {'id':'B0026de8b08767b6','file':'N20080228G042020.jpg','observation':'中央细亮弧局部被人工竖向框标出；三模型均输出偏右的较扁横框，均与该局部相邻/重叠，但TP0、计分FP1、FN1。框范围不匹配清晰可见，不能将计分FP一概称为自然对象画错。'},
 {'id':'B062b83f93f63e98','file':'N20041228G055720.jpg','observation':'人工将中间相邻的两个卷曲分别标框；三模型各只输出一框，源与新标注模型跨两区的部分范围，旧回放偏左，均TP0/FP1/FN2。多目标归属和框范围同时存在问题。'},
 {'id':'B2c2fa596c6c6509','file':'N20081224G003500.jpg','observation':'人工已确认无目标，图像中央仍有两个暗灰弯曲/斑块结构。共同源与新标注模型各框两处，旧回放框右侧一处，FP分别2/1/2。新增负图没有解决此例误报。'},
 {'id':'B7ccbb3269a79c99','file':'N20050103G015730.jpg','observation':'人工有3个框，G0在左上、G1在中上、G2在中下。三模型都只给中下附近一条较扁横框，两个上侧目标无对应输出，中下框覆盖范围也不合格，均TP0/FP1/FN3。'}
]
for o,entry in zip(observations,manifest['records']):
 assert o['id']==entry['id'] and sha(entry['path'])==entry['sha256'];o.update(path=entry['path'],sha256=entry['sha256'],viewed_original_RGB=True,width=1760,height=600,panels=4,headers_legends_counts_readable=True,original_scale_same_440=True,numeric_counters_match_scored_JSON=True)
write('review/visual_observations.json',{'state':'four_actual_debug_views_read','records':observations,'is_programmatic_check_only':False,'grayscale_view_claimed':False,'publication_PDF_font_audit_claimed':False,'independent_P2':False,'time':datetime.datetime.now(datetime.timezone.utc).isoformat()})
sys.path.insert(0,str(ROOT/'code'));from metrics import iou
rows=read(ROOT/'results/scored_predictions.json')['records'];decomposition=[]
for split in ['dev','test']:
 for arm in ['frozen_source_fold0','legacy_replay','new_label_replay']:
  ss=[r for r in rows if r['split']==split and r['arm']==arm];bins=collections.Counter()
  for r in ss:
   for j in r['primary_match']['missed_gt']:
    v=max((iou(p,r['gt_boxes'][j]) for p in r['strict_prediction']['boxes']),default=0)
    key='best_final_box_IoU_le_0.1' if v<=.1 else 'best_final_box_IoU_0.1_to_0.3' if v<=.3 else 'best_final_box_IoU_0.3_to_0.5' if v<=.5 else 'one_to_one_assignment_conflict_gt_0.5';bins[key]+=1
  decomposition.append({'split':split,'arm':arm,'FN':sum(r['primary_match']['fn'] for r in ss),'bins':dict(bins),'counts_refer_to_final_output_boxes_not_unobserved_internal_proposals':True})
write('results/fn_overlap_decomposition.json',{'records':decomposition,'diagnostic_only_no_threshold_selection':True})
ms=read(ROOT/'results/metrics.json')['records'];table='|版本|IoU>0.3 F1|IoU>0.5 F1|IoU>0.7 F1|\n|---|---:|---:|---:|\n';names={'frozen_source_fold0':'既有共同源','legacy_replay':'旧数据回放','new_label_replay':'新标注回放'}
for arm in names:
 vals=[next(x['f1'] for x in ms if x['split']=='test' and x['arm']==arm and x['subset']=='all' and x['mode']=='strict' and x['iou_strict_gt']==t) for t in [.3,.5,.7]];table+='|'+names[arm]+'|'+'|'.join(f'{100*x:.2f}%' for x in vals)+'|\n'
report=ROOT/'reports/新完整标注对照报告.md';text=report.read_text(encoding='utf-8')
text+='\n## 实际读图后的解释\n\n'+table+'\n以上0.3/0.7是事先固定的补充口径，主指标始终为严格IoU>0.5。新标注与旧回放在测试IoU>0.3下都是TP7/FP5/FN7，F1=53.85%；在0.5下新标注TP3对旧回放TP1，说明本轮主指标增益未增加宽松匹配下的目标数量，涉及匹配质量变化。不能据此宣称真正漏检已稳定下降，也不把53.85%改作主成绩。\n\n新标注组0.5口径FN11中，4个GT与最佳最终框IoU在(0.3,0.5]，2个在(0.1,0.3]，5个不超过0.1。后者只表明最终输出重叠很低，不声称观察到了模型内部全部候选。另有框找到局部却未满足范围要求，实际图中可见。\n\n多目标测试4图9目标，新标注仅TP1/FN8，共同源TP2/FN7，尚未改善多目标完整性。两张确认负图的新标注模型共3个FP，等同共同源，且多于旧回放2个FP；唯一的空输出发生在有目标的多目标图，并不是正确拒绝负图。模型输出JSON均合法，没有token截断或90秒中止，低F1无法归因于输出格式失败。\n\n'
for o in observations:text+='- '+o['file']+'：'+o['observation']+'\n'
text+='\n实际打开4张RGB核对图、共16个同尺度面板，检查了文字/计分/框的位置。它们是诊断PNG，不是已做灰度、PDF/SVG字体审计的投稿科学图，不作该类完成声明。样例在训练推理前按人工标签类别及ID固定选择，未根据模型得分挑图。\n\n新增标注确实为本轮单目标定位带来一些改善，但证据不足以解决真实泛化、多目标分离和负图拒识。整个研究项目仍未完成；此处仅结束一个有上限的新增标签对照，所有正负结果保留。当前11测试图已消费；将来如果据此修改方法，它们应作为已知开发数据，不能再次宣称新鲜盲测。\n\n补充：checkpoint中沿用的fold字段0/1是本轮两个训练arm的保存槽位，不是新做了两折CV。共同初始化始终固定为旧视觉投影模型fold0。\n'
report.write_text(text,encoding='utf-8')
write('review/local_acceptance.json',{'state':'bounded_trial_complete_local_audit','annotation_snapshot_sha256':sha(ROOT/'data/snapshot/annotations.json'),'binding_sha256':sha(ROOT/'binding.json'),'final_lock_sha256':sha(ROOT/'results/finals.lock.json'),'numeric_audit_sha256':sha(ROOT/'review/numeric_audit.json'),'visual_review_sha256':sha(ROOT/'review/visual_observations.json'),'actual_formal_updates':120,'actual_artificial_updates':3,'actual_generations':60,'actual_debug_RGB_views':4,'actual_debug_panels':16,'training_eval_audit_exit_codes':[read(ROOT/('results/'+s+'_exit.json'))['exit_code'] for s in ['train','evaluate','audit']],'no_independent_P2':True,'whole_research_project_complete':False,'no_automatic_third_arm_or_further_trial':True,'test_is_now_consumed':True,'time':datetime.datetime.now(datetime.timezone.utc).isoformat()})
write('review/work_status.json',{'state':'bounded_trial_complete_local_numeric_and_four_view_QA_pass','whole_research_project_complete':False,'new_training_running':False,'new_test_primary_F1':3/13,'test_TP':3,'test_FP':9,'test_FN':11,'main_bottlenecks':['multi-target incompleteness','box extent and adjacency errors','verified negative false positives'],'independent_P2':False,'no_further_auto_training':True})
write('results/pipeline_status.json',{'state':'bounded_trial_complete_local_numeric_visual_audit','entire_research_project_complete':False,'driver_completed_exit0':True,'actual_updates':120,'actual_artificial_updates':3,'actual_predictions':60,'time':datetime.datetime.now(datetime.timezone.utc).isoformat()})
m=read(ROOT/'review/milestones.json');m['records'] += [{'event':'training_complete','reported':True,'actual_updates':120},{'event':'real_results_and_numeric_audit','reported':True,'test_new_F1':3/13},{'event':'bounded_trial_complete','reported_in_final':True,'whole_project_complete':False}];write('review/milestones.json',m)
# Include all stable local products and source references; no frozen source edited.
binding=read(ROOT/'binding.json')
for e in binding['files']:p=Path(e['path']);assert p.stat().st_size==e['bytes'] and sha(p)==e['sha256'],str(p)
entries=[]
for p in sorted(ROOT.rglob('*')):
 if p.is_file() and p.name not in ['reproduction_manifest.json'] and '.writing' not in p.name:entries.append({'path':str(p.relative_to(ROOT)),'bytes':p.stat().st_size,'sha256':sha(p)})
write('reproduction_manifest.json',{'state':'complete_for_bounded_trial','root':str(ROOT),'local_entries':entries,'external_read_only_entries':[e for e in binding['files'] if e['scope']=='external_read_only'],'actual_formal_updates':120,'actual_artificial_updates':3,'actual_generate_calls':60,'source_model_revision':read(ROOT/'protocol.json')['revision'],'frozen_source_checkpoint':read(ROOT/'protocol.json')['source_adapter'],'annotation_snapshot_sha256':sha(ROOT/'data/snapshot/annotations.json'),'source_training_and_data_not_modified':True,'four_actual_RGB_debug_views_only':True,'no_publication_PDF_font_or_grayscale_claim':True,'independent_P2':False,'whole_research_project_complete':False,'time':datetime.datetime.now(datetime.timezone.utc).isoformat()})
print(json.dumps({'event':'bounded_trial_local_acceptance','manifest_entries':len(entries),'manifest_sha256':sha(ROOT/'reproduction_manifest.json'),'source_binding_still_PASS':True,'test_primary_F1':3/13,'disk_free_GiB':shutil.disk_usage(ROOT).free/2**30},ensure_ascii=False))
