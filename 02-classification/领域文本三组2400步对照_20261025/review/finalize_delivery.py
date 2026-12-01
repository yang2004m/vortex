from pathlib import Path
import json,hashlib,csv,os,sys,math
from datetime import datetime,timezone
R=Path("D:/classification/领域文本三组2400步对照_20261025")
def rd(p):return json.loads(Path(p).read_text(encoding="utf-8-sig"))
def sha(p):
 h=hashlib.sha256()
 with Path(p).open("rb") as f:
  for b in iter(lambda:f.read(8*1024*1024),b""):h.update(b)
 return h.hexdigest()
def put(p,x):
 p=Path(p);t=p.with_suffix(p.suffix+".writing");t.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8");os.replace(t,p)
def csvout(p,rows,fields=None):
 with Path(p).open("w",encoding="utf-8-sig",newline="") as f:
  w=csv.DictWriter(f,fieldnames=fields or list(rows[0]));w.writeheader();w.writerows(rows)
assert sha(R/"binding.json")=="1937ab900b960a4b27a8da2086fc548782dae525365c1bb1cbbf52e9d7df8339"
assert sha(R/"protocol.json")=="fbe44cdea2f46a60cc9c12a5724e7f9d8f99c7096aa50585277d6f7f820fa9d4"
assert not (R/"review/completion_receipt.json").exists()
assert rd(R/"results/launcher_exit_92536.json")["exit_code"]==0
assert rd(R/"review/audit_background_exit.json")["exit_code"]==0
audit=rd(R/"review/numeric_audit.json");dev_audit=rd(R/"review/development_loss_audit.json")
assert audit["state"]==dev_audit["state"]=="PASS"
assert audit["new_update_starts"]==audit["new_update_completions"]==audit["new_unique_updates"]==3600
assert audit["new_generations"]==276 and audit["reused_generations"]==690 and audit["replayed_completed_steps"]==0 and not audit["unmatched_start_keys"]
P=rd(R/"protocol.json");summary=rd(R/"results/summary.json");lossdoc=rd(R/"results/development_loss.json")
gallery=rd(R/"results/gallery_data.json");cases=rd(R/"review/pilot_visual_cases.json")["records"]
selected={z["id"]:z for z in gallery["records"] if z["step"]==2400 and z["id"] in {c["id"] for c in cases}}
# These narratives were written by the root after actual CUA browser screenshots, not generated from coordinates.
observations={
"I5c984b3f2cc209382987":{
 "human":"暗图中可见一条左上至右下的斜向亮带；人工面板无框、0目标。",
 "A_basic":"金色小框位于亮带左中部局部弯折附近，人工面板没有对应目标；页面计FP1。",
 "B_knowledge":"仍在左中部亮带局部画框，框比A更靠左、略大；页面计FP1。",
 "C_unrelated_length_control":"小框位置接近A，仍是人工负图上的预测框；页面计FP1。"},
"I03213011218af88d6273":{
 "human":"人工两框分别位于左下中部亮带和右中部结构；图像上方另有大块明亮结构。",
 "A_basic":"框住右侧人工目标，左侧目标没有输出；普通逐框TP1/FN1，多框任意命中为成功。",
 "B_knowledge":"框位于更靠上的中部明亮结构，偏离两个人工框；页面TP0/FP1/FN2。",
 "C_unrelated_length_control":"整个面板没有预测框，原始回答[]；两个人工目标均漏检。"},
"I019f477d2b690128ab7c":{
 "human":"人工框位于斜向细亮带中央偏下的一处局部结构。",
 "A_basic":"小框覆盖人工目标位置，稍向右偏；页面TP1。",
 "B_knowledge":"同一目标，框略高、较高瘦，仍覆盖目标；页面TP1。",
 "C_unrelated_length_control":"框与A相近，落在同一局部结构；页面TP1。"},
"I07bf7733773fd5750948":{
 "human":"图像上方有较大高亮区域；人工小框在下方斜向亮带的局部结构。",
 "A_basic":"小框紧贴下方人工目标，未转移至上方大亮区；页面TP1。",
 "B_knowledge":"同样框在下方目标，框向上及两侧扩展，仍命中；页面TP1。",
 "C_unrelated_length_control":"较小框位于相同下方目标，页面TP1。"}
}
now=datetime.now(timezone.utc).isoformat()
visual_records=[]
for c in cases:
 r=selected[c["id"]]
 assert sha(R/"web/images"/(c["id"]+".jpg"))==c["sha256"]
 sources={}
 for arm in P["arms"]:
  p=R/"results/predictions/step_2400"/arm/(c["id"]+".json")
  out=rd(p);assert out["raw_output"]==r["models"][arm]["raw_output"]
  sources[arm]={"path":str(p),"sha256":sha(p),"boxes_original_xyxy":r["models"][arm]["boxes"],"raw_output":out["raw_output"]}
 visual_records.append({**c,"actual_observations":observations[c["id"]],"image_source_sha256":c["sha256"],"prediction_sources":sources,"actual_views":"Two actual CUA screenshots per case covering human+A and B+C panels at stage2400"})
visual={"state":"PASS","time":now,"kind":"Actual root browser screenshot review, same-author local visual acceptance","independent_reviewer":False,"url":"http://127.0.0.1:7955/review/index.html","browser_tab":"11","stage":2400,"actual_source_images_viewed":4,"actual_gt_panels_viewed":4,"actual_model_panels_viewed":12,"actual_total_panels_viewed":16,"actual_screenshot_captures":9,"full_panel_evidence_views":8,"screenshot_evidence_location":"Actual image outputs of mcp__cua_repl.js in this conversation; no synthetic screenshot files created","all46_visually_read":False,"pass_means":"Rendered sources, box placement and displayed values agree; not that all predictions are correct","filter_counts_observed":{"all":46,"single":36,"multi":6,"negative":4},"table_verified":{"all_target_F1_2400":{"A_basic":51.61,"B_knowledge":52.63,"C_unrelated_length_control":55.32}},"original_coordinate_DOM_spotcheck":{"id":"I07bf7733773fd5750948","all_svg_viewBoxes":"0 0 440 440","human_xyxy":[191.84,298.76,228.36,329.12],"A_xyxy":[193.16,297.0,228.36,330.0],"B_xyxy":[189.64,287.76,232.76,332.64],"C_xyxy":[193.16,298.32,223.96,333.96],"continuous_pixels_preserved":True},"gallery_sha256":sha(R/"results/gallery_data.json"),"records":visual_records}
put(R/"review/visual_acceptance.json",visual)
# Export aggregate model-only coordinates with explicit empty-image rows.
preds=[]
for row in gallery["records"]:
 for arm in P["arms"]:
  z=row["models"][arm]
  preds.append({"step":row["step"],"arm":arm,"id":row["id"],"filename":row["filename"],"width":440,"height":440,"boxes_xyxy":z["boxes"],"raw_output":z["raw_output"],"human_truth":False})
assert len(preds)==966 and len({(z["step"],z["arm"],z["id"]) for z in preds})==966
flat={}
for r in preds:
 for i,b in enumerate(r["boxes_xyxy"],1):
  assert len(b)==4 and all(math.isfinite(v) for v in b) and 0<=b[0]<b[2]<=440 and 0<=b[1]<b[3]<=440
  flat[(r["step"],r["arm"],r["id"],i)]=b
coords=list(csv.DictReader((R/"results/prediction_coordinates.csv").open(encoding="utf-8-sig")))
tab={(int(r["step"]),r["arm"],r["id"],int(r["box_index"])):[float(r[k]) for k in ["x1","y1","x2","y2"]] for r in coords}
assert len(tab)==len(coords) and flat==tab
put(R/"results/predictions_original_coordinates.json",{"coordinate_system":"Original440x440 continuous pixel xyxy; no title offset; no rounding","scope":"Model predictions, not human annotations or new training ground truth","records":preds,"records_count":966,"new_predictions":276,"strict_cached_predictions":690,"empty_predictions_retained":True})
names={"A_basic":"基础提示","B_knowledge":"极光知识","C_unrelated_length_control":"等长无关文本"}
def ar(a,t):return next(z for z in summary["all_target_curve"] if z["arm"]==a and z["step"]==t and z["iou"]==.5)
def gr(a,t,m):return next(z for z in summary["grouped_curve"] if z["arm"]==a and z["step"]==t and z["iou"]==.5 and z["metric"]==m)
def tl(a,t):return next(z["mean_last50_loss"] for z in summary["training_loss"] if z["arm"]==a and z["step"]==t)
def dl(a,t):return next(z["image_mean_loss"] for z in lossdoc["summary"] if z["arm"]==a and z["step"]==t and z["group"]=="all")
comparison=[]
for a in P["arms"]:
 b=ar(a,1200);e=ar(a,2400);s=gr(a,1200,"single_box_F1");se=gr(a,2400,"single_box_F1");m=gr(a,1200,"multiple_any_hit_F1");me=gr(a,2400,"multiple_any_hit_F1")
 comparison.append({"arm":a,"all_F1_1200":b["f1"],"all_F1_2400":e["f1"],"all_F1_change_pp":100*(e["f1"]-b["f1"]),"single_F1_1200":s["f1"],"single_F1_2400":se["f1"],"single_F1_change_pp":100*(se["f1"]-s["f1"]),"multi_any_F1_1200":m["f1"],"multi_any_F1_2400":me["f1"],"multi_hits_1200":m["tp"],"multi_hits_2400":me["tp"],"FP_1200":b["fp"],"FP_2400":e["fp"],"FN_1200":b["fn"],"FN_2400":e["fn"],"train_loss_1200":tl(a,1200),"train_loss_2400":tl(a,2400),"development_loss_1200":dl(a,1200),"development_loss_2400":dl(a,2400)})
csvout(R/"results/fixed_endpoint_comparison.csv",comparison)
analysis=["# 2400步实验的实证结论","","固定终点2400已完整完成。延长训练没有带来三组一致改善；A/B定位下降、C小幅提高。三组训练损失下降而验证答案损失上升，是本配置出现过拟合的明显证据。它不证明所有训练策略或所有知识方法都无效。","","训练275图、开发46图（36单框/6多框/4负图），来自321张人工确认图338框。开发图已反复使用，不是新的盲测。阈值strictIoU>.5，单框和多框F1分别报告，不平均。","","|组别|全目标F1：1200→2400|单框F1：1200→2400|多框任意命中F1：1200→2400|多框命中图数|FP：1200→2400|FN：1200→2400|","|---|---:|---:|---:|---:|---:|---:|"]
for c in comparison:
 analysis.append("|%s|%.2f%%→%.2f%%|%.2f%%→%.2f%%|%.2f%%→%.2f%%|%d→%d /6|%d→%d|%d→%d|"%(names[c["arm"]],100*c["all_F1_1200"],100*c["all_F1_2400"],100*c["single_F1_1200"],100*c["single_F1_2400"],100*c["multi_any_F1_1200"],100*c["multi_any_F1_2400"],c["multi_hits_1200"],c["multi_hits_2400"],c["FP_1200"],c["FP_2400"],c["FN_1200"],c["FN_2400"]))
analysis+=["","A全目标下降3.12个百分点、单框下降6.68个百分点；多框命中由2/6变3/6，未抵消单框下降。B全目标下降5.43个百分点、单框下降6.39个百分点，多框仍3/6；FP由18增至22、FN由21增至23。C全目标提高2.13个百分点、单框提高3.55个百分点，多框命中仍3/6，不能概括为三组均退化。多框只有6张，单张变化影响很大。","","|组别|步数|训练末50步平均CE|验证46图平均CE|","|---|---:|---:|---:|"]
for a in P["arms"]:
 for t in [1200,1800,2400]:analysis.append("|%s|%d|%.6f|%.6f|"%(names[a],t,tl(a,t),dl(a,t)))
analysis+=["","验证损失使用同一套答案token CE、模型eval状态与无梯度前向，三组1200/1800/2400在本轮统一测量。训练损失是末50步的训练样本平均，验证损失是全部46图的图像平均，二者不应作为严格同一分布的数值直接相减。更有说服力的是各自随步数变化的方向：三组训练下降，验证均在1200→1800→2400连续升高。逐框坐标token CE并不等于IoU，因此C的F1小幅上升并不与验证CE上升矛盾。","","2400时B全目标F1为52.63%，A为51.61%，C为55.32%。B−A为+1.02个百分点、B−C为−2.69个百分点；按日期组bootstrap的描述性95%区间分别约[-12.21,+15.92]和[-8.75,+5.85]个百分点，均跨0。本轮没有证明固定知识提示带来稳定优势。区间来自已使用开发集，不是独立新测试或多重比较校正结论。","","最终三组负图误检均3框/4图，即0.75框/图，与1200相同；只有4张负图，不能外推部署误报率。276条新预测均为有效格式；空回答仍保留并按真实预测计分，不能算处理失败。1800阶段A/B/C各有3/1/2张空回答、50/50/48框；2400分别3/1/2张空回答、45/47/46框。没有追问补框。","","四个预选病例已实际在浏览器逐图读过人工+A+B+C共16面板：负图三组仍有误检；双框例A命中右框、B偏向上方明亮结构、C无框；两张单框例三组均命中。此为渲染和来源验收，不是全46图专家真值复审。","","原约64%来自旧39图45框，且64.29%版本更新视觉投影，不能与当前46图直接排名。当前最终2400按预定终点报告，不将中间最高分替代终点。旧1200来源的13次恢复重放、已取消4800的312次完成和1次不确定开始仍保留在各自历史目录，未用于本次续训状态。","","本轮至此停止，保持暂停。现有数据不支持在相同学习率与训练方式下仅继续堆叠步数作为优先方向；任何下一实验等待用户新指示。"]
(R/"实证分析.md").write_text("\n".join(analysis)+"\n",encoding="utf-8")
delivery=["# 2400步训练结果交付","","三组均从各自正式1200完整状态继续到固定2400；本轮3600唯一新增更新，实际开始/完成均3600，重放0，不确定开始0。新生成276、严格缓存690；验证损失414次无梯度前向。合成预检3次更新，真实预检0、生成0。","","训练275图，开发46图，来自321图338框；原图、标签、旧模型及旧实验均未改动。训练与模型生成耗时约4.50小时。","","- 查看页：http://127.0.0.1:7955/review/index.html","- 实证结论：实证分析.md；完整阶段报告：2400步验证报告.md","- 固定终点对比：results/fixed_endpoint_comparison.csv","- 单框/多框曲线：results/grouped_learning_curve.csv","- 全目标曲线：results/learning_curve.csv","- 训练损失：results/training_loss_curve.csv；验证损失：results/development_loss_curve.csv","- 逐图误检漏检：results/per_image_metrics.csv、missed_targets.csv、scoring_false_positives.csv","- 原图坐标：results/prediction_coordinates.csv、predictions_original_coordinates.json","- 原始新回答：results/predictions/；690缓存来源：data/baseline_stage_outputs.json","- 同作者数值核验：review/numeric_audit.json、development_loss_audit.json；实际读图：review/visual_acceptance.json","- 模型检查点：results/checkpoint_index.json；完整144键adapter、optimizer、scaler、RNG共18份。","","JSON包含全部966个模型×图片×阶段结果，包含空框；CSV每行一个框。坐标为原440×440图像连续像素xyxy，不取整、不加标题偏移。模型预测与人工标签分开保存，不能将模型输出自动当作新训练真值。","","结论：A/B在2400步的单框和全目标F1下降，C小幅上升；三组验证损失均升高，存在明显过拟合迹象。本轮是开发曲线而非新盲测，不能据此承诺论文水平或部署性能。全部可行核验完成后暂停跟进，等待用户新安排。"]
(R/"交付说明.md").write_text("\n".join(delivery)+"\n",encoding="utf-8")
# Save this same-author delivery source separately from frozen training.
shutil=__import__("shutil");shutil.copy2(Path(__file__),R/"review/finalize_delivery.py")
put(R/"review/delivery_source_binding.json",{"scope":"Post-compute same-author delivery/actual-visual record; no training modification","files":[{"path":"review/finalize_delivery.py","sha256":sha(R/"review/finalize_delivery.py")}]})
checks={"state":"PASS","time":now,"numeric_audit_sha256":sha(R/"review/numeric_audit.json"),"development_loss_audit_sha256":sha(R/"review/development_loss_audit.json"),"visual_acceptance_sha256":sha(R/"review/visual_acceptance.json"),"aggregate_prediction_records":966,"new_records":276,"cached_records":690,"aggregate_box_rows":len(coords),"all_aggregate_JSON_CSV_coordinates_exact":True,"all_empty_images_retained":True,"frozen_binding_unchanged":True,"same_author_local_audit":True,"independent_reviewer":False}
put(R/"review/final_delivery_audit.json",checks)
source=rd(R/"data/continuation_sources.json")
manifest={"schema":1,"scope":"Completed fixed2400 development continuation, not fresh blind test","time":now,"root":str(R),"binding_sha256":sha(R/"binding.json"),"binding_items":2426,"protocol_sha256":sha(R/"protocol.json"),"source1200_root":P["source_long_root"],"source1200_binding_sha256":P["source_long_binding_sha256"],"source1200_checkpoints":source["sources"],"new_checkpoints_index_sha256":sha(R/"results/checkpoint_index.json"),"new_checkpoint_count":18,"training":{"images":275,"human_annotation_images":321,"human_boxes":338,"development_images":46,"seed":26,"batch":4,"lr":.0001,"schedule":"constant","language_qv_LoRA_only":True,"vision_frozen":True,"fixed_start":1200,"fixed_end":2400,"unique_new_updates":3600,"actual_starts":3600,"actual_completions":3600,"replays":0},"evaluation":{"new_greedy_generations":276,"cached_raw_reuses":690,"development_loss_forwards":414,"development_loss_updates":0,"strict_IoU":">0.5","single_and_multi_F1_separate":True,"select_best_checkpoint":False},"preflight":{"synthetic_updates":3,"real_updates":0,"generations":0,"old_inputs":963,"new_development_supervised_inputs":138},"history_excluded":{"source1200_replays":13,"cancelled4800_completed_updates":312,"cancelled4800_uncertain_start":1,"cancelled4800_state_used":False},"command_provenance":["code/supervise_preflight.py","code/freeze_2400.py","code/supervise_long.py","review/audit_2400.py --wait"],"safety":"Do not run commands against this completed root; all actual outputs are committed. Reproduction requires a separate authorized root.","checks":checks}
put(R/"reproduction_manifest.json",manifest)
# Inventory all stable files in this new root. Live HTTP access logs are listed without a fixed SHA.
inventory=[]
for p in sorted(R.rglob("*")):
 if not p.is_file() or "__pycache__" in p.parts or p.suffix==".pyc" or p.name.endswith(".writing"):continue
 rel=p.relative_to(R).as_posix()
 if rel in ["review/output_files.csv","review/completion_receipt.json","review/completion_manifest_seal.json","review/work_status.json","review/milestones.json","review/audit_status.json"]:continue
 live=rel.startswith("logs/server_")
 inventory.append({"path":rel,"bytes":p.stat().st_size,"sha256":"" if live else sha(p),"role":"live_HTTP_access_log" if live else "stable_artifact"})
csvout(R/"review/output_files.csv",inventory)
receipt={"state":"已完成","status_code":"COMPLETE_FIXED2400_NUMERIC_AND_ACTUAL_VISUAL","time":now,"same_author_local_audit":True,"independent_reviewer":False,"binding_sha256":sha(R/"binding.json"),"protocol_sha256":sha(R/"protocol.json"),"new_unique_updates":3600,"actual_new_update_starts":3600,"actual_new_update_completions":3600,"new_update_replays":0,"new_generations":276,"cached_raw_reuses":690,"development_loss_forwards":414,"preflight_synthetic_updates":3,"preflight_real_updates":0,"preflight_generations":0,"source1200_unique_trajectory_updates_reused":3600,"actual_visual_source_images":4,"actual_visual_panels":16,"all46_visually_read":False,"numeric_audit_sha256":sha(R/"review/numeric_audit.json"),"development_loss_audit_sha256":sha(R/"review/development_loss_audit.json"),"visual_acceptance_sha256":sha(R/"review/visual_acceptance.json"),"delivery_audit_sha256":sha(R/"review/final_delivery_audit.json"),"reproduction_manifest_sha256":sha(R/"reproduction_manifest.json"),"output_inventory_sha256":sha(R/"review/output_files.csv"),"report_sha256":sha(R/"2400步验证报告.md"),"empirical_analysis_sha256":sha(R/"实证分析.md"),"results_url":"http://127.0.0.1:7955/review/index.html","automatic_further_training":False,"cancelled4800_remains_cancelled":True,"remaining_required_work":[]}
put(R/"review/completion_receipt.json",receipt)
put(R/"review/completion_manifest_seal.json",{"completion_receipt_sha256":sha(R/"review/completion_receipt.json"),"inventory_sha256":sha(R/"review/output_files.csv"),"reproduction_manifest_sha256":sha(R/"reproduction_manifest.json"),"excluded_from_stable_inventory":"Mutable lifecycle records and live HTTP log hashes; completion files bound by this seal","time":now})
work=rd(R/"review/work_status.json");work.update(state="COMPLETE_FIXED2400_WAITING_FOR_USER",finished_utc=now,completion_receipt="review/completion_receipt.json",remaining_required_work=[],automatic_further_training=False)
put(R/"review/work_status.json",work)
ms=rd(R/"review/milestones.json");ms.update(numeric_results_notified=True,final_delivery_notified=True,final_delivery_notice_time=now,no_automatic_beyond2400=True)
put(R/"review/milestones.json",ms)
put(R/"review/audit_status.json",{"state":"complete_numeric_and_actual_visual","time":now,"completion_receipt":"review/completion_receipt.json"})
# Freeze/recheck immutable critical bindings after all new artifacts are saved.
assert sha(R/"binding.json")==receipt["binding_sha256"]
assert sha(R/"protocol.json")==receipt["protocol_sha256"]
print(json.dumps({"state":receipt["status_code"],"numeric":"PASS","visual":"PASS","new_updates":3600,"new_generations":276,"cache_reuses":690,"development_forwards":414,"prediction_records":966,"coordinate_rows":len(coords),"inventory_files":len(inventory),"comparison":comparison,"completion_receipt_sha256":sha(R/"review/completion_receipt.json")},ensure_ascii=True))

