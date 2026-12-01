from pathlib import Path
import collections,hashlib,json,math,random,re,shutil,sys
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parent
def sha(p):
 h=hashlib.sha256()
 with Path(p).open("rb") as f:
  for b in iter(lambda:f.read(4*1024*1024),b""):h.update(b)
 return h.hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding="utf-8-sig"))
def dump(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
exp=Path(r"D:\classification\双模型人工审核标注_20261024\state\exports\20261024_182733_bca4052b")
src=Path(r"D:\classification\大模型少样本定位后训练_20261023")
old=Path(r"D:\classification\新标注真实极光迁移_20261023")
assert not (ROOT/"protocol.json").exists()
manifest=read(exp/"manifest.json")
for f in manifest["files"]:assert sha(exp/f["path"])==f["sha256"],f["path"]
ann=read(exp/"annotations.json")["images"];assert len(ann)==321 and sum(len(a["boxes"]) for a in ann)==338
for n in ("annotations.json","manifest.json","images.csv","boxes.csv","source_aliases.csv"):
 shutil.copyfile(exp/n,ROOT/"data"/("source_"+n))
(ROOT/"data/images").mkdir()
prior_candidates=read(old/"data/snapshot/candidates.json")["records"]
prior_dates={r["date"] for r in prior_candidates}
legacy_dates={d for a in ann if a["legacy39_id"] for d in a["dates"]}
forced=prior_dates|legacy_dates
records=[]
for a in ann:
 assert a["status"] in ("accepted","negative_confirmed") and a["full_image_reviewed"]
 dates=a["dates"];assert dates
 srcim=exp/"images"/(a["image_id"]+".jpg")
 assert sha(srcim)==a["image_sha256"]
 dest=ROOT/"data/images"/srcim.name;shutil.copyfile(srcim,dest);assert sha(dest)==a["image_sha256"]
 boxes=[[float(b[k]) for k in ("x1","y1","x2","y2")] for b in a["boxes"]]
 assert all(all(math.isfinite(v) for v in b) and 0<=b[0]<b[2]<=a["width"] and 0<=b[1]<b[3]<=a["height"] for b in boxes)
 records.append({"id":a["image_id"],"path":str(dest),"filename":a["filename"],"sha256":a["image_sha256"],"width":a["width"],"height":a["height"],"dates":dates,"group_id":None,"boxes":boxes,"annotation_revision":a["revision"],"status":a["status"],"annotation_origin":a["annotation_origin"],"legacy39_id":a["legacy39_id"],"historical_date":bool(set(dates)&forced)})
# Connected components join aliases spanning multiple dates before date-based splitting.
parent={d:d for r in records for d in r["dates"]}
def find(x):
 while parent[x]!=x:parent[x]=parent[parent[x]];x=parent[x]
 return x
for r in records:
 for d in r["dates"][1:]:parent[find(d)]=find(r["dates"][0])
components=collections.defaultdict(list)
for r in records:
 r["group_id"]="DATE_COMPONENT_"+find(r["dates"][0]);components[r["group_id"]].append(r)
historical_groups={g for g,rs in components.items() if any(r["historical_date"] for r in rs)}
eligible=sorted(set(components)-historical_groups)
# One deterministic, unstratified whole-date holdout. No label-count optimization or reroll.
rank=lambda g:hashlib.sha256(("knowledge-pilot-split-20261024-v1|"+g).encode()).hexdigest()
heldout=set(sorted(eligible,key=rank)[:math.ceil(.25*len(eligible))])
train=[r for r in records if r["group_id"] not in heldout]
evals=[r for r in records if r["group_id"] in heldout]
assert set(r["sha256"] for r in train).isdisjoint(r["sha256"] for r in evals)
assert set(d for r in train for d in r["dates"]).isdisjoint(d for r in evals for d in r["dates"])
assert not any(r["historical_date"] for r in evals)
def stats(rs):return {"images":len(rs),"targets":sum(len(r["boxes"]) for r in rs),"negative_images":sum(not r["boxes"] for r in rs),"multi_target_images":sum(len(r["boxes"])>1 for r in rs),"date_groups":len({r["group_id"] for r in rs})}
assert 20<=len(evals)<=100
dump(ROOT/"data/train.json",{"records":train})
dump(ROOT/"data/eval_labels.json",{"records":evals})
dump(ROOT/"data/eval_inputs.json",{"records":[{k:v for k,v in r.items() if k not in ("boxes","status","annotation_revision","annotation_origin")} for r in evals]})
dump(ROOT/"data/split.json",{"method":"SHA256-ranked connected whole-date groups, ceil25% of nonhistorical groups held out once; no rerolls or label balancing","seed_namespace":"knowledge-pilot-split-20261024-v1","historical_groups_forced_train":sorted(historical_groups),"all_prior48_dates":sorted(prior_dates),"legacy39_dates":sorted(legacy_dates),"holdout_groups":sorted(heldout),"train":stats(train),"evaluation":stats(evals),"date_disjoint":True,"image_sha_disjoint":True,"source_export_sha256":sha(exp/"manifest.json")})
order=[];rng=random.Random(26)
while len(order)<480:
 ids=sorted(r["id"] for r in train);rng.shuffle(ids);order.extend(ids)
dump(ROOT/"data/order.json",{"ids_by_update":[order[n:n+4] for n in range(0,480,4)],"paired_across_all_arms":True})
base=read(src/"protocol.json")
P={k:base[k] for k in ("model_id","revision","model_path","source_smoke_root","runtime_python","quantization","input","adapter","generation","scoring")}
P.update({"date":"2026-10-24","experiment":"bounded literature-informed text augmentation SFT pilot","authorization":"User approved one validation of current text-knowledge-plus-box proposal; GPU and D storage previously authorized; no automatic additional round.","arms":["A_basic","B_knowledge","C_unrelated_length_control"],"prompt":base["prompt"],"training":{"seed":26,"updates_each":120,"effective_batch":4,"micro_batch":1,"optimizer":"AdamW","lr":0.0001,"weight_decay":0.01,"betas":[0.9,0.999],"grad_clip":1.0,"final_step":120,"checkpoints":[40,80,120],"schedule":"constant","source":"same original pretrained Qwen, fresh identical language q/v LoRA; no historical finetuned adapter initialization","paired_order":"data/order.json"},"supervision":{"kind":"uniform answer-only causal token CE, image means then batch mean","target":"all user-confirmed boxes -> normalized0..1000 nearest integer sorted; [] only confirmed negatives","augmentation":"none","vision_encoder":"frozen","other_changes":"none"},"evaluation":{"inputs":"data/eval_inputs.json","labels_after_all_finals_lock":"data/eval_labels.json","same_arm_text_train_and_inference":True,"whole_image_once":True,"max_calls":3*len(evals),"all_three_final120_locked_before_any_heldout_generation":True,"no_prompt_or_threshold_selection":True,"primary":"paired pooled F1 at strict IoU>.5","secondary":["IoU>.3","IoU>.7","TP/FP/FN","negative_FP_per_image","invalid_format","multi_target_recall","paired date-group bootstrap CI for B-A and B-C"],"bootstrap_repeats":2000,"bootstrap_seed":20261024},"budget":{"formal_optimizer_updates_max":360,"artificial_preflight_updates_max":3,"real_preflight_updates":0,"training_wall_seconds_max":7200,"evaluation_wall_seconds_max":10800,"generation_calls_max":3*len(evals),"new_disk_GiB":3,"disk_free_floor_GiB":20,"no_automatic_additional_trial":True,"no_hidden_replay":True},"decision":{"promising_screen":"B pooledF1 minusA >=.02, B better thanC, B FN<=A FN and FP<=A FP+1; all checks pass","stronger_evidence":"date-group paired bootstrap lower95% bound above0 for both differences","meaning":"single split and single finetuning seed; feasibility only, not a novel mechanism or publication acceptance claim"},"limitations":["321 human-reviewed samples selected from model-assisted gallery, not independently expert verified; possible anchoring and selection bias","39 legacy plus all known48 historical dates forced training; heldout dates not used in prior local finetuning, not external blind events","pretrained internet exposure unknown; original sources may include unsupervised historical image-level exposure","14 confirmed negatives in full export; no deployment/background false-positive guarantee","Fixed curated literature-informed guidance tests one operationalization; a null result does not refute all knowledge-guided methods","B/C equal text token length and paired image/label/update budgets; A shorter prompt, FLOPs not equal","No per-image attribute labels, no explanatory text target or physical-vorticity supervision","No text-only localization arm because it lacks the test image; no further threshold, checkpoint or seed search"]})
dump(ROOT/"protocol.json",P)
dump(ROOT/"review/setup_receipt.json",{"created_utc":datetime.now(timezone.utc).isoformat(),"source_export":str(exp),"source_manifest_sha256":sha(exp/"manifest.json"),"source_annotations_sha256":sha(exp/"annotations.json"),"train":stats(train),"evaluation":stats(evals),"old39_images":sum(bool(a["legacy39_id"]) for a in ann),"prior48_dates_forced_train":len(prior_dates),"all_originals_copied_and_verified":True,"real_optimizer_updates":0,"artificial_optimizer_updates":0,"source_common_sha256":sha(src/"code/common.py"),"signed_original_assets_manifest":str(Path(P["source_smoke_root"])/"asset_manifest.json")})
print(json.dumps({"train":stats(train),"eval":stats(evals),"max_generations":3*len(evals),"formal_updates":360}))
