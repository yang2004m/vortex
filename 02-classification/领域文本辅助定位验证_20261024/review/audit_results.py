import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"code"))
from common import *
from metrics import parse,match,aggregate
import csv,html,sys,traceback
def read(p):return json.loads(Path(p).read_text(encoding="utf-8-sig"))
def independent_boxes(raw,w,h):
 try:v=json.loads(raw.strip())
 except Exception:return [],False
 if not isinstance(v,list):return [],False
 boxes=[];ok=True
 for b in v:
  good=isinstance(b,list) and len(b)==4 and all(type(t) in (float,int) and math.isfinite(t) for t in b)
  good=good and 0<=b[0]<b[2]<=1000 and 0<=b[1]<b[3]<=1000
  if good:boxes.append([b[0]*w/1000,b[1]*h/1000,b[2]*w/1000,b[3]*h/1000])
  else:ok=False
 return boxes,ok
def independent_match(pred,gt,t):
 p=np.asarray(pred,dtype=np.float64).reshape(-1,4);g=np.asarray(gt,dtype=np.float64).reshape(-1,4)
 if len(p) and len(g):
  left=np.maximum(p[:,None,:2],g[None,:,:2]);right=np.minimum(p[:,None,2:],g[None,:,2:])
  inter=np.maximum(right-left,0).prod(axis=2);pa=(p[:,2:]-p[:,:2]).prod(axis=1);ga=(g[:,2:]-g[:,:2]).prod(axis=1)
  mat=inter/(pa[:,None]+ga[None,:]-inter)
  pairs=sorted(((-float(mat[i,j]),i,j) for i in range(len(p)) for j in range(len(g))))
 else:mat=np.zeros((len(p),len(g)));pairs=[]
 ps=set();gs=set();hits=[]
 for nv,i,j in pairs:
  if -nv>t and i not in ps and j not in gs:ps.add(i);gs.add(j);hits.append({"prediction":i,"gt":j,"iou":-nv})
 return {"tp":len(hits),"fp":len(p)-len(hits),"fn":len(g)-len(hits),"matches":hits,"missed_gt":[j for j in range(len(g)) if j not in gs],"unmatched_pred":[i for i in range(len(p)) if i not in ps]},mat
def f1(tp,fp,fn):return 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None
def csvwrite(path,rows,fields):
 with Path(path).open("w",encoding="utf-8-sig",newline="") as f:
  w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
def audit():
 bind=verify_binding(full=True);s=read(ROOT/"results/pipeline_status.json");assert s["state"]=="computations_complete_pending_local_audit"
 exits=list((ROOT/"results").glob("launcher_exit_*.json"));assert len(exits)==1 and read(exits[0])["exit_code"]==0
 lock=read(ROOT/"results/finals.lock.json");assert lock["generation_calls_before_lock"]==0 and lock["optimizer_updates"]==360 and lock["binding_sha256"]==bind
 pre=read(ROOT/"review/preflight.json");assert pre["state"]=="PASS" and pre["artificial_optimizer_updates_completed"]==3 and pre["real_optimizer_updates"]==0
 initial=torch.load(ROOT/"results/initial_adapter.pt",map_location="cpu",weights_only=True)
 assert state_sha(initial)==pre["initial_adapter_sha256"] and len(initial)==144
 plan=read(ROOT/"data/order.json")["ids_by_update"];refs=read(ROOT/"data/input_manifest.json")["arms"]
 train=read(ROOT/"data/train.json")["records"];evalr=read(ROOT/"data/eval_labels.json")["records"];inputs=read(ROOT/"data/eval_inputs.json")["records"]
 assert set(r["id"] for r in evalr)==set(r["id"] for r in inputs) and all("boxes" not in r for r in inputs)
 assert set(d for r in train for d in r["dates"]).isdisjoint(d for r in evalr for d in r["dates"])
 assert not any(r["historical_date"] for r in evalr)
 for r in train+evalr:assert sha(r["path"])==r["sha256"]
 journal=[json.loads(x) for x in (ROOT/"results/optimizer_journal.jsonl").read_text(encoding="utf-8").splitlines()]
 started=[x for x in journal if x["event"]=="started"];completed=[x for x in journal if x["event"]=="completed"];assert len(started)==len(completed)==360
 for ai,arm in enumerate(P["arms"]):
  final=next(f for f in lock["finals"] if f["arm"]==arm);assert sha(final["path"])==final["file_sha256"]
  ck=torch.load(final["path"],map_location="cpu",weights_only=False)
  assert ck["step"]==120 and ck["fold"]==ai and set(ck["adapter"])==set(initial)
  assert all(v.shape==initial[k].shape and v.dtype==initial[k].dtype and bool(torch.isfinite(v).all()) for k,v in ck["adapter"].items())
  assert state_sha(ck["adapter"])==final["adapter_state_sha256"] and ck["initial_adapter_sha256"]==pre["initial_adapter_sha256"]
  assert ck["order_sha256"]==sha(ROOT/"data/order.json") and ck["protocol_sha256"]==sha(ROOT/"protocol.json")
  terminal=read(ROOT/"results"/("terminal_"+arm+".json"));assert terminal["adapter_state_sha256"]==final["adapter_state_sha256"] and terminal["frozen_numeric_sha256"]==pre["frozen_numeric_sha256"] and not terminal["any_grad_present"]
  ar=[x for x in started if x["arm"]==arm];ac=[x for x in completed if x["arm"]==arm];assert len(ar)==len(ac)==120
  reference={x["id"]:x for x in refs[arm] if x["split"]=="train"}
  for step,row in enumerate(ar,1):
   assert row["step"]==step and row["ids"]==plan[step-1]
   assert row["input_sha256"]==[reference[i]["input_sha256"] for i in row["ids"]]
   assert ac[step-1]["step"]==step and ac[step-1]["ids"]==row["ids"] and math.isfinite(ac[step-1]["loss"])
  for r in train:
   expected=sorted([[round(b[0]*1000/r["width"]),round(b[1]*1000/r["height"]),round(b[2]*1000/r["width"]),round(b[3]*1000/r["height"])] for b in r["boxes"]])
   assert json.loads(reference[r["id"]]["target"])==expected
  del ck
 byid={r["id"]:r for r in evalr};arms={};rawrows={};gallery={};rows=[];miss=[];fp=[];boxrows=[];summaries=[]
 for arm in P["arms"]:
  final=next(f for f in lock["finals"] if f["arm"]==arm);ref={x["id"]:x for x in refs[arm] if x["split"]=="evaluation"}
  files=sorted((ROOT/"results/predictions"/arm).glob("*.json"));assert len(files)==46
  rawrows[arm]=[read(p) for p in files];arms[arm]=[]
  for out in rawrows[arm]:
   r=byid[out["id"]];assert out["image_sha256"]==r["sha256"] and out["input_sha256"]==ref[r["id"]]["input_sha256"]
   assert out["final_file_sha256"]==final["file_sha256"] and out["binding_sha256"]==bind and out["finals_lock_sha256"]==sha(ROOT/"results/finals.lock.json")
   pred,valid=independent_boxes(out["raw_output"],r["width"],r["height"]);parsed=parse(out["raw_output"],r["width"],r["height"],repair=False)
   assert pred==parsed["boxes"] and valid==parsed["schema_ok"]
   primary=None
   for threshold in (.3,.5,.7):
    m,mat=independent_match(pred,r["boxes"],threshold);other=match(pred,r["boxes"],threshold)
    for k in ("tp","fp","fn","missed_gt","unmatched_pred"):assert m[k]==other[k]
    assert all(abs(a["iou"]-b["iou"])<1e-12 for a,b in zip(m["matches"],other["matches"]))
    row={"arm":arm,"id":r["id"],"filename":r["filename"],"group_id":r["group_id"],"iou_threshold":threshold,"gt_count":len(r["boxes"]),"pred_count":len(pred),"tp":m["tp"],"fp":m["fp"],"fn":m["fn"],"format_valid":valid,"token_cap_hit":out["token_cap_hit"],"wall_stop_hit":out["wall_stop_hit"],"seconds":out["seconds"]};rows.append(row)
    if threshold==.5:primary=row;arms[arm].append(row)
   gallery.setdefault(r["id"],{"id":r["id"],"filename":r["filename"],"gt":r["boxes"],"models":{}})["models"][arm]={"boxes":pred,"metrics":primary,"raw_output":out["raw_output"]}
   m,mat=independent_match(pred,r["boxes"],.5)
   for j in m["missed_gt"]:
    b=r["boxes"][j];miss.append({"arm":arm,"id":r["id"],"filename":r["filename"],"gt_index":j+1,"x1":b[0],"y1":b[1],"x2":b[2],"y2":b[3],"best_prediction_iou":float(mat[:,j].max()) if len(pred) else 0})
   for i in m["unmatched_pred"]:
    b=pred[i];fp.append({"arm":arm,"id":r["id"],"filename":r["filename"],"prediction_index":i+1,"x1":b[0],"y1":b[1],"x2":b[2],"y2":b[3],"best_gt_iou":float(mat[i].max()) if len(r["boxes"]) else 0})
   for i,b in enumerate(pred,1):boxrows.append({"arm":arm,"id":r["id"],"filename":r["filename"],"box_index":i,"x1":b[0],"y1":b[1],"x2":b[2],"y2":b[3]})
  for threshold in (.3,.5,.7):
   rr=[r for r in rows if r["arm"]==arm and r["iou_threshold"]==threshold];ag=aggregate(rr)
   neg=[r for r in rr if r["gt_count"]==0];multi=[r for r in rr if r["gt_count"]>1]
   ag.update(arm=arm,iou_threshold=threshold,invalid_format_images=sum(not r["format_valid"] for r in rr),token_cap_images=sum(r["token_cap_hit"] for r in rr),wall_cap_images=sum(r["wall_stop_hit"] for r in rr),negative_images=len(neg),negative_FP_per_image=sum(r["fp"] for r in neg)/len(neg) if neg else None,multi_target_recall=sum(r["tp"] for r in multi)/sum(r["gt_count"] for r in multi) if multi else None,mean_generation_seconds=sum(r["seconds"] for r in rr)/len(rr))
   summaries.append(ag)
 # Paired bootstrap samples entire date components, recomputing pooled F1 each draw.
 comparisons={};groups=sorted({r["group_id"] for r in evalr});rng=np.random.default_rng(20261024)
 counts={a:np.array([[sum(r[k] for r in arms[a] if r["group_id"]==g) for k in ("tp","fp","fn")] for g in groups],dtype=np.int64) for a in P["arms"]}
 for other in ("A_basic","C_unrelated_length_control"):
  deltas=[]
  br=np.random.default_rng(20261024)
  for _ in range(2000):
   indices=br.integers(0,len(groups),size=len(groups));bc=counts["B_knowledge"][indices].sum(axis=0);oc=counts[other][indices].sum(axis=0)
   bf=f1(*bc);of=f1(*oc)
   if bf is not None and of is not None:deltas.append(bf-of)
  comparisons["B_minus_"+other]={"unit":"paired whole date component","groups":len(groups),"resamples":len(deltas),"CI95":[float(v) for v in np.quantile(deltas,[.025,.975])]}
 primary={x["arm"]:x for x in summaries if x["iou_threshold"]==.5};A=primary["A_basic"];B=primary["B_knowledge"];C=primary["C_unrelated_length_control"]
 promising=B["f1"]-A["f1"]>=.02 and B["f1"]>C["f1"] and B["fn"]<=A["fn"] and B["fp"]<=A["fp"]+1
 decision={"screen_promising":promising,"delta_B_A":B["f1"]-A["f1"],"delta_B_C":B["f1"]-C["f1"],"paired_date_CI":comparisons,"both_CI_lower_above_zero":all(x["CI95"][0]>0 for x in comparisons.values()),"automatic_further_training":False,"interpretation":"combined training-and-inference text treatment, not separate stage attribution; one seed/split, no new mechanism proven"}
 # Historical already-generated outputs on identical evaluation images are contextual references, never substitute core equal-budget arms.
 prior=read(ROOT/"data/prior_predictions.json")["records"];prior_summaries=[]
 for modelname in ("qwen","detector"):
  rr=[]
  for out in prior:
   r=byid[out["id"]];assert out["image_sha256"]==r["sha256"]
   pp=[[b[k] for k in ("x1","y1","x2","y2")] for b in out["models"][modelname]["boxes"]]
   mm,_=independent_match(pp,r["boxes"],.5);rr.append(mm)
  prior_summaries.append({"reference":modelname,**aggregate(rr),"same_training_budget":False,"model_assisted_label_bias_possible":True})
 csvwrite(ROOT/"results/summary.csv",summaries,list(summaries[0]))
 csvwrite(ROOT/"results/per_image_metrics.csv",rows,list(rows[0]))
 csvwrite(ROOT/"results/prediction_coordinates.csv",boxrows,["arm","id","filename","box_index","x1","y1","x2","y2"])
 csvwrite(ROOT/"results/missed_targets.csv",miss,["arm","id","filename","gt_index","x1","y1","x2","y2","best_prediction_iou"])
 csvwrite(ROOT/"results/scoring_false_positives.csv",fp,["arm","id","filename","prediction_index","x1","y1","x2","y2","best_gt_iou"])
 dump(ROOT/"results/summary.json",{"primary":primary,"all_iou":summaries,"historical_context_references":prior_summaries,"decision":decision})
 dump(ROOT/"review/decision.json",decision)
 dump(ROOT/"results/gallery_data.json",{"records":list(gallery.values()),"arms":P["arms"],"scope":"46 fixed date-heldout internally reviewed images; predictions remain distinct from human labels"})
 receipt={"state":"PASS","time":utc(),"same_author_local_audit":True,"independent_reviewer":False,"binding_sha256":bind,"real_updates":360,"synthetic_updates":3,"synthetic_generation":1,"real_generations":138,"all_input_pixels_source_hashes_checked":True,"all360_paired_update_orders_checked":True,"all_three_144_key_final_checkpoints_checked":True,"worker_strict_final_reload_before_inference_recorded":True,"all138_raw_outputs_independent_numpy_decoded_and_matched":True,"finite_values_and_strict_iou_checked":True,"bootstrap_unit":"21 whole date groups","primary":primary,"historical_context_references":prior_summaries,"decision":decision}
 dump(ROOT/"review/numeric_audit.json",receipt)
 # Plain data report; no model outputs chosen for checkpoint or prompt tuning.
 names={"A_basic":"基础指令","B_knowledge":"极光知识","C_unrelated_length_control":"等长度无关文字"}
 lines=["# 文本知识辅助极光定位：一次有界验证","",f"数据：固定321张人工审核快照；训练275张/290框，评估46张/48框（21日期组、4无目标图）。旧39及既有48候选日期仅进入训练侧。","",
 "三组同原始Qwen3-VL-4B初始化、同语言q/v LoRA、同480训练样本顺序、各120步，固定final120。视觉编码器冻结。B与C输入长度相等，A更短；未声称等FLOPs。训练与推理都使用各组文本，因此是整体策略验证。","",
 "|组别|TP|FP|FN|Precision|Recall|F1|","|---|---:|---:|---:|---:|---:|---:|"]
 for a in P["arms"]:
  x=primary[a];lines.append("|%s|%d|%d|%d|%.4f|%.4f|%.4f|"%(names[a],x["tp"],x["fp"],x["fn"],x["precision"] or 0,x["recall"] or 0,x["f1"]))
 lines+=["",f"B-A F1差：{decision['delta_B_A']:+.4f}；B-C差：{decision['delta_B_C']:+.4f}。预先固定的探索性门槛是否达到：{promising}。","",
 "按日期成组的配对bootstrap95%区间："+json.dumps(comparisons,ensure_ascii=False),"",
 "## 解释范围","只验证一种事先固定、文献启发的形态提示。正结果不等于新颖机制或顶刊录用证据；负结果不否定所有领域知识方法。单个微调种子和单次划分，仅适合内部可行性。标注由用户审核模型候选，可能有锚定/选择偏差，不宣称独立专家真值或部署负图泛化。","",
 "## 可复查文件","summary.csv：各IoU和主指标；per_image_metrics.csv：逐图统计；missed_targets.csv：漏标注目标的预测；scoring_false_positives.csv：计分未匹配框，不等同专家确认自然误检；prediction_coordinates.csv：原图xyxy。raw responses、checkpoint、所有optimizer和输入SHA日志保留。","",
 "训练360次真实更新；预检3次合成更新和1次合成生成；真实生成138次。未进行阈值/权重/提示词搜索，不自动加轮次。","",
 "资料：[Li2024](https://doi.org/10.1029/2023GL107889)、[Maetschke2023](https://doi.org/10.3389/fspas.2023.1240081)、[Ivchenko2005](https://doi.org/10.1029/2005GL022650)。文献支持与研究者操作性提示的区别见data/knowledge_sources.json。"]
 (ROOT/"验证报告.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
 manifest={"time":utc(),"binding_sha256":bind,"artifacts":[{"path":p.relative_to(ROOT).as_posix(),"sha256":sha(p),"bytes":p.stat().st_size} for d in ("results","review") for p in sorted((ROOT/d).rglob("*")) if p.is_file() and p.name not in ("reproduction_manifest.json","audit_status.json")]}
 dump(ROOT/"review/reproduction_manifest.json",manifest)
 dump(ROOT/"review/audit_status.json",{"state":"numeric_audit_complete_visual_pending","time":utc()})
 print(json.dumps({"event":"numeric_audit_PASS","primary":primary,"decision":decision}),flush=True)
def wait_and_audit():
 while True:
  exits=list((ROOT/"results").glob("launcher_exit_*.json"))
  if exits:
   assert len(exits)==1 and read(exits[0])["exit_code"]==0,"Formal worker failed; preserve all errors and do not score partial run"
   return audit()
  time.sleep(20)
if __name__=="__main__":
 try:
  wait_and_audit() if "--wait" in sys.argv else audit()
 except BaseException as e:
  dump(ROOT/"review/audit_failure.json",{"error":repr(e),"traceback":traceback.format_exc(),"time":utc()});traceback.print_exc();sys.exit(1)
