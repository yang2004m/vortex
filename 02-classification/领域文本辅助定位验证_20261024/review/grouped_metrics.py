"""User-requested single/multiple-target supplemental metrics; no training changes."""
import sys,time,json,hashlib,math,csv
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"review"))
from audit_results import independent_boxes,independent_match
sys.path.insert(0,str(ROOT/"code"))
from common import dump,utc
from metrics import aggregate
def read(p):return json.loads(Path(p).read_text(encoding="utf-8-sig"))
def any_target_localization(pred,gt,threshold=.5):
 assert len(gt)>=2
 m,_=independent_match(pred,gt,threshold);hit=m["tp"]>0
 return {"tp":int(hit),"fp":int(bool(pred) and not hit),"fn":int(not hit),"hit":hit,"ignored_extra_predictions":max(0,len(pred)-1) if hit else max(0,len(pred)-1)}
def test():
 gt=[[0,0,1,1],[3,3,4,4]]
 assert any_target_localization([[3,3,4,4]],gt)["tp"]==1
 assert any_target_localization([[3,3,4,4],[8,8,9,9]],gt)["fp"]==0
 assert any_target_localization([[0,0,1,1],[3,3,4,4]],gt)["tp"]==1
 assert any_target_localization([[8,8,9,9]],gt)["fp"]==1 and any_target_localization([[8,8,9,9]],gt)["fn"]==1
 assert any_target_localization([],gt)["fp"]==0 and any_target_localization([],gt)["fn"]==1
 assert any_target_localization([[0,0,2,1]],gt)["tp"]==0
 try:any_target_localization([],[[0,0,1,1]])
 except AssertionError:pass
 else:raise AssertionError("Single-target must not enter multi-target metric")
 return {"state":"PASS","fixtures":7,"strict_iou_boundary":True,"grouping_uses_human_GT_not_prediction_count":True}
def csvwrite(path,rows):
 with Path(path).open("w",encoding="utf-8-sig",newline="") as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
 for x in read(ROOT/"review/grouped_metric_source_binding.json")["files"]:
  assert hashlib.sha256((ROOT/x["path"]).read_bytes()).hexdigest()==x["sha256"]
 if "--wait" in sys.argv:
  while not (ROOT/"review/audit_status.json").exists():
   if (ROOT/"review/audit_failure.json").exists():raise RuntimeError("Core audit failed; do not compute grouped results")
   time.sleep(15)
 assert read(ROOT/"review/numeric_audit.json")["state"]=="PASS"
 labels=read(ROOT/"data/eval_labels.json")["records"]
 result=[];perimage=[];labelsbyid={r["id"]:r for r in labels}
 for arm in read(ROOT/"protocol.json")["arms"]:
  for threshold in (.3,.5,.7):
   single=[];multi_full=[];multi_any=[];neg=[];valids=[]
   for r in labels:
    row=read(ROOT/"results/predictions"/arm/(r["id"]+".json"));pred,valid=independent_boxes(row["raw_output"],r["width"],r["height"])
    n=len(r["boxes"]);m,_=independent_match(pred,r["boxes"],threshold)
    if n==1:single.append(m);kind="single_target"
    elif n>=2:
     multi_full.append(m);mm=any_target_localization(pred,r["boxes"],threshold);multi_any.append(mm);kind="multiple_targets"
    else:neg.append({"fp":len(pred),"valid_empty":valid and not pred,"valid":valid});kind="negative"
    entry={"arm":arm,"id":r["id"],"filename":r["filename"],"group_id":r["group_id"],"group":kind,"iou":threshold,"human_gt_count":n,"prediction_count":len(pred),"box_tp":m["tp"],"box_fp":m["fp"],"box_fn":m["fn"],"any_target_tp":mm["tp"] if n>=2 else None,"any_target_fp":mm["fp"] if n>=2 else None,"any_target_fn":mm["fn"] if n>=2 else None,"format_valid":valid}
    perimage.append(entry)
   for name,rr in (("single_target_box_F1",single),("multiple_target_any_hit_localization_F1",multi_any),("multiple_target_all_box_F1",multi_full)):
    stats=aggregate(rr)
    result.append({"arm":arm,"metric":name,"iou":threshold,**stats,"hit_rate":sum(x["tp"] for x in rr)/len(rr) if name=="multiple_target_any_hit_localization_F1" and rr else None,"negative_FP_per_image":None,"negative_correct_empty_rate":None})
   result.append({"arm":arm,"metric":"negative_images","iou":threshold,"images":len(neg),"tp":None,"fp":sum(x["fp"] for x in neg),"fn":None,"gt":0,"precision":None,"recall":None,"f1":None,"hit_rate":None,"negative_FP_per_image":sum(x["fp"] for x in neg)/len(neg) if neg else None,"negative_correct_empty_rate":sum(x["valid_empty"] for x in neg)/len(neg) if neg else None})
 csvwrite(ROOT/"results/grouped_metrics.csv",result);csvwrite(ROOT/"results/grouped_per_image.csv",perimage)
 output={"scope":"user requested supplemental scoring after formal training; original preregistered full-instance metrics retained","group_definition":"human-confirmed boxes: 1 single; >=2 multiple; 0 negative; independent of model output count","single_images":sum(len(r["boxes"])==1 for r in labels),"multiple_images":sum(len(r["boxes"])>=2 for r in labels),"negative_images":sum(not r["boxes"] for r in labels),"any_hit_definition":"at least one prediction-to-GT strict IoU>threshold; per image TP1 when hit; otherwise FN1 and FP1 if any valid prediction; extra boxes ignored after a hit","cannot_claim":"Finding every target, reliable suppression of extra boxes, or comparable numerical scales to ordinary box-level F1","all_metrics":result,"fixtures":test()}
 dump(ROOT/"results/grouped_metrics.json",output)
 names={"A_basic":"基础指令","B_knowledge":"极光知识","C_unrelated_length_control":"等长度无关文字"}
 lines=["# 按用户要求补充：单目标与多目标分别评估","",f"评估图固定46张：单目标{output['single_images']}张、多目标{output['multiple_images']}张、无目标{output['negative_images']}张。按人工标注数分组，不按模型输出框数分组。","",
 "多目标宽松规则：只要任意预测框与任意真实框达到严格IoU>0.5，该图TP记1，其他框不扣分；完全未命中FN记1，若有预测但全部错误再记FP1。该指标衡量至少找到一个，不代表找全所有目标。原始全目标F1保留。","",
 "|组别|单目标框级F1|多目标至少一框定位F1|多目标命中图数|多目标全框F1|无目标FP/图|","|---|---:|---:|---:|---:|---:|"]
 def fmt(x):return "—" if x is None else "%.2f%%"%(x*100)
 for arm in names:
  rr={x["metric"]:x for x in result if x["arm"]==arm and x["iou"]==.5}
  a=rr["single_target_box_F1"];b=rr["multiple_target_any_hit_localization_F1"];c=rr["multiple_target_all_box_F1"];n=rr["negative_images"]
  lines.append("|%s|%s|%s|%d/%d|%s|%.2f|"%(names[arm],fmt(a["f1"]),fmt(b["f1"]),b["tp"],b["images"],fmt(c["f1"]),n["negative_FP_per_image"]))
 lines+=["","多目标仅6张，1张图就会改变命中率约16.7个百分点；这是同一固定样本上的内部比较。单目标框级F1与多目标宽松定位F1定义不同，分别比较三组，不把二者平均成一个分数。",
 "本补充口径由用户在本轮推理阶段提出；未重训、未改提示词、未改IoU阈值、未选择检查点。原先全目标主指标和原始预测均保留。",
 "明细见results/grouped_metrics.csv和results/grouped_per_image.csv。"]
 (ROOT/"review/分组评估报告.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
 dump(ROOT/"review/grouped_metric_audit.json",{"state":"PASS","time":utc(),"supplemental_source_binding":str(ROOT/"review/grouped_metric_source_binding.json"),"fixtures":test(),"all_138_outputs_reused_no_generation":True,"original_training_binding_unchanged":True,"group_counts":[output["single_images"],output["multiple_images"],output["negative_images"]]})
 print(json.dumps({"event":"grouped_metrics_PASS","primary":[x for x in result if x["iou"]==.5]}),flush=True)
if __name__=="__main__":
 try:main()
 except BaseException as e:
  import traceback
  dump(ROOT/"review/grouped_metric_failure.json",{"error":repr(e),"traceback":traceback.format_exc(),"time":utc()});raise
