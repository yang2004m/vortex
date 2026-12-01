from pathlib import Path
import json,sys,math,hashlib,shutil,csv,datetime
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'code'));from metrics import iou

def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def dump(p,x):(ROOT/p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
assert read(ROOT/'results/launcher_exit.json')['exit_code']==0 and read(ROOT/'review/numeric_audit.json')['state']=='local_numeric_audit_pass'
rows=read(ROOT/'results/scored_predictions.json')['records'];out=[]
for r in rows:
 if r['split']!='new_test_single':continue
 g=r['gt_boxes'][0];pred=r['strict_prediction']['boxes'];assert len(pred)==1;p=pred[0];pc=[(p[0]+p[2])/2,(p[1]+p[3])/2];gc=[(g[0]+g[2])/2,(g[1]+g[3])/2];out.append({'filename':r['filename'],'iou':iou(p,g),'center_inside_GT':g[0]<=pc[0]<=g[2] and g[1]<=pc[1]<=g[3],'prediction_fully_inside_GT':g[0]<=p[0] and g[1]<=p[1] and p[2]<=g[2] and p[3]<=g[3],'prediction_area_over_GT':((p[2]-p[0])*(p[3]-p[1]))/((g[2]-g[0])*(g[3]-g[1])),'center_distance_pixels':math.dist(pc,gc),'gt_box':g,'pred_box':p})
assert len(out)==5 and sum(x['iou']>.3 for x in out)==3 and sum(x['iou']>.5 for x in out)==0;inside_small=[x for x in out if x['prediction_fully_inside_GT'] and x['prediction_area_over_GT']<.5];assert len(inside_small)==2
snapshot=ROOT/'review/reproduction_manifest_before_geometry_check.json';assert not snapshot.exists();shutil.copyfile(ROOT/'reproduction_manifest.json',snapshot)
dump('review/new_test_box_geometry.json',{'records':out,'center_inside_count':sum(x['center_inside_GT'] for x in out),'fully_inside_but_area_below_half':len(inside_small),'iou_0.3_to_0.5_count':3,'GT_not_used_to_change_predictions':True,'no_new_generations':True,'note':'center inclusion is a geometric diagnostic, not replacement F1 or proof of semantic recognition'})
report=ROOT/'reports/单目标复核报告.md';text=report.read_text(encoding='utf-8');text+='\n## 新5张图为何严格F1为0\n\n这5张都输出了合法的一框，3张的IoU在0.3至0.5之间，另两张分别约0.298和0.235。4张预测框中心位于人工框内，但该中心指标不是F1，也不能证明语义识别完全正确。\n\n其中N20071227G161530和N20060207G030840的预测框完全在人工框内部，面积分别约为人工框的47.32%和38.82%，故IoU分别仅0.473和0.388。严格门槛下都同时形成计分FP和FN，不能笼统说成完全没有找到附近结构。其他样例还存在明显偏移；需要解决框范围及定位一致性，而不能靠结果后扩大框或放宽主指标来报高分。\n\n|新测试图片|原预测与人工框IoU|预测面积/人工框面积|\n|---|---:|---:|\n'
for x in out:text+='|'+x['filename']+'|'+f"{x['iou']:.4f}"+'|'+f"{100*x['prediction_area_over_GT']:.2f}%"+'|\n'
text+='\n旧34张新输出34/34逐字复现，说明原模型在原测试条件下的单目标73.53%仍可复现。新数据严格分数低，包含框范围与偏移问题；本次是原权重重新推理，未进行单目标专训。\n';report.write_text(text,encoding='utf-8')
dump('review/local_acceptance.json',{'state':'inference_only_rerun_complete_local_numeric_audit','optimizer_updates':0,'new_generation_calls':46,'old_raw_exact_reproduction':34,'legacy_single_F1':25/34,'new_dev_single_F1':0.,'new_test_single_F1':0.,'new_test_auxiliary_IoU0_3_F1':.6,'primary_strict_IoU_gt':.5,'new_single_target_only_training_claimed':False,'source_checkpoints_preserved':True,'posthoc_coordinate_adjustment':False,'no_independent_P2':True,'whole_project_complete':False,'time':datetime.datetime.now(datetime.timezone.utc).isoformat()})
for e in read(ROOT/'binding.json')['files']:
 p=Path(e['path'])
 if p.is_relative_to(ROOT):assert p.stat().st_size==e['bytes'] and sha(p)==e['sha256']
entries=[{'path':str(p.relative_to(ROOT)),'bytes':p.stat().st_size,'sha256':sha(p)} for p in sorted(ROOT.rglob('*')) if p.is_file() and p.name!='reproduction_manifest.json' and '.writing.' not in p.name];old=read(snapshot);dump('reproduction_manifest.json',{'revision':2,'previous_manifest_path':str(snapshot),'previous_manifest_sha256':sha(snapshot),'local_entries':entries,'external_read_only_entries':old['external_read_only_entries'],'actual_optimizer_updates':0,'actual_generation_calls':46,'independent_P2':False,'entire_research_complete':False,'time':datetime.datetime.now(datetime.timezone.utc).isoformat()})
print(json.dumps({'event':'geometry_check_and_manifest_v2_complete','local_entries':len(entries),'source_local_frozen_files_unchanged':True,'old_single_F1':25/34,'new_test_F1':0.,'new_test_IoU0_3_F1':.6,'two_fully_inside_small_boxes':[x['filename'] for x in inside_small]},ensure_ascii=False))
