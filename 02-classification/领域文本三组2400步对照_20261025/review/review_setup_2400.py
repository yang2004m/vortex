from pathlib import Path
import json,hashlib,shutil,random,ast,difflib
from datetime import datetime,timezone
N=Path("D:/classification/领域文本三组2400步对照_20261025")
S=N.parent/"领域文本长程预算对照_20261024"
T=N.parent/"领域文本三组4800步对照_20261025"
def rd(p):return json.loads(Path(p).read_text(encoding="utf-8-sig"))
def sha(p):
 h=hashlib.sha256()
 with Path(p).open("rb") as f:
  for b in iter(lambda:f.read(8*1024*1024),b""):h.update(b)
 return h.hexdigest()
def put(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
def txt(p,v):Path(p).write_text(v,encoding="utf-8")
assert not N.exists(),"Never overwrite an existing run"
assert sha(S/"binding.json")=="bab14f7c9b8f4a322e0212ed635c6a09eb11cb5924ac45d82226d3d9956dd20b"
assert sha(T/"binding.json")=="094aeefb26431a4e00bdf8796ce89425ced11d5217364aae5190207b388aa815"
assert rd(S/"review/numeric_audit.json")["state"]=="PASS"
assert rd(S/"review/visual_acceptance.json")["state"]=="PASS"
for tree in ("code","data","deps","web"):
 shutil.copytree(S/tree,N/tree,ignore=shutil.ignore_patterns("__pycache__","*.pyc"))
for tree in ("review","results","logs","cache/hf","cache/torch","tmp"):(N/tree).mkdir(parents=True,exist_ok=True)
P=rd(S/"protocol.json")
P.update(date="2026-10-25",experiment="User-authorized three-arm continuation on the321-image human annotation dataset to fixed2400",authorization="User: 我不是有300多张标记好的图片嘛？用那个数据集，跑2400步. Continue the established three-arm comparison; 275 train and46 development remain date-disjoint.",source_long_root=str(S),source_pilot_root=str(S),original_pilot_root=str(N.parent/"领域文本辅助定位验证_20261024"),source_long_binding_sha256=sha(S/"binding.json"))
P["training"].update(updates_each=2400,final_step=2400,checkpoints=[1400,1600,1800,2000,2200,2400],source="Each signed1200 full adapter/optimizer/scaler/RNG, not cancelled4800 partial states",paired_order="data/order.json")
P["evaluation"].update(stages=[120,300,600,900,1200,1800,2400],new_stages=[1800,2400],max_calls=276,previous_cached_predictions=690,checkpoint_selection="Fixed final2400. All6 new evaluation states locked before any development measurement. No best-stage, prompt, seed or threshold selection.",teacher_forced_development_loss={"stages":[1200,1800,2400],"images_each":46,"forward_calls":414,"optimizer_updates":0,"objective":"Same answer-only image-mean token CE as training; no gradient/backprop/optimizer step","phase":"After all training completes and all6 states are locked; before fixed greedy generation"})
P["evaluation"].pop("pilot120_cached_predictions",None)
P["budget"].update(nominal_new_optimizer_updates=3600,new_optimizer_start_limit_including_manual_recovery=3840,continuation_start=1200,new_generation_max=276,wall_seconds_max=43200,new_disk_GiB=4,disk_free_floor_GiB=20,no_automatic_further_experiment=True,wall_includes_all_recovery_attempts=True,development_loss_forward_calls=414)
P["decision"].update(endpoint="fixed final2400; stop after this run without recursive extension",analysis="Compare fixed1200/1800/2400 using train loss, development answer loss, single F1, multi-any F1, all-target F1 and FP/FN; never blend single and multi F1")
P["limitations"]=[z for z in P["limitations"] if "Nominal long trajectory" not in z]
P["limitations"]+=["Duration continuation proposed after prior development results. Same known46 images, no fresh-test claim.","Cancelled4800 remains cancelled/read-only; its312 completed A updates and one uncertain start are not used as checkpoints or hidden in this run's counts.","Reuses3600 prior unique trajectory steps and adds3600 unique updates. Source1200's13 replayed updates remain in its provenance.","Development CE is teacher-forced coordinate/string loss, not IoU or evidence of physical understanding."]
put(N/"protocol.json",P)
train=rd(N/"data/train.json")["records"];ev=rd(N/"data/eval_labels.json")["records"];inputs=rd(N/"data/eval_inputs.json")["records"]
assert len(train)==275 and len(ev)==46 and sum(len(r["boxes"]) for r in train+ev)==338
assert {r["sha256"] for r in train}.isdisjoint(r["sha256"] for r in ev)
assert {d for r in train for d in r["dates"]}.isdisjoint(d for r in ev for d in r["dates"])
assert all("boxes" not in r for r in inputs)
rng=random.Random(26);pool=[]
while len(pool)<9600:
 epoch=list(range(len(train)));rng.shuffle(epoch);pool.extend(epoch)
plan=[[train[j]["id"] for j in pool[i:i+4]] for i in range(0,9600,4)]
assert plan[:1200]==rd(S/"data/order.json")["ids_by_update"]
shutil.copy2(S/"data/order.json",N/"data/source_order_1200.json")
put(N/"data/order.json",{"ids_by_update":plan,"first1200_exactly_equal_to_source":True,"all_arms_paired":True,"fixed_total_updates_each":2400,"algorithm":"Unchanged repeated random.Random(26).shuffle over original275-record order"})
for f in ("continuation_sources.json","baseline_stage_outputs.json"):shutil.copy2(T/"data"/f,N/"data"/f)
sources=rd(N/"data/continuation_sources.json")["sources"]
for z in sources:assert sha(z["path"])==z["sha256"] and sha(z["source_receipt_path"])==z["source_receipt_sha256"]
baselines=rd(N/"data/baseline_stage_outputs.json")["records"];assert len(baselines)==690
for z in baselines:assert sha(z["path"])==z["sha256"] and sha(z["checkpoint_path"])==z["checkpoint_sha256"]
for f in ("pilot_visual_cases.json","historical_metric_reconciliation.json"):shutil.copy2(S/"review"/f,N/"review"/f)
shutil.copy2(S/"review/preflight.json",N/"review/source_preflight.json")
assert sha(N/"code/common.py")==sha(S/"code/common.py")
run=(T/"code/run_long.py").read_text(encoding="utf-8-sig")
for old,new in [("4800","2400"),("4801","2401"),("10800","3600"),("414","276"),("all9_development","all6_development"),("'new_unique_updates':3600","'new_unique_updates':1200"),("wall bound24h","wall bound12h")]:run=run.replace(old,new)
run=run.replace("from status_io import publish","from status_io import publish\nfrom development_loss import evaluate_development_loss")
needle="assert not genledger.exists(),'Do not silently resume a partially generated curve; preserve raw calls and audit before generation recovery'"
assert needle in run
run=run.replace(needle,needle+"\n  assert not (ROOT/'results/development_loss_journal.jsonl').exists(),'Preserve partial development forwards for explicit audit before recovery'")
needle="model.gradient_checkpointing_disable();model.zero_grad(set_to_none=True);model.eval()";assert needle in run
run=run.replace(needle,needle+"\n evaluate_development_loss(model,proc,locked,sources,base_numeric)")
assert "range(begin+1,2401)" in run and "'new_unique_updates':1200" in run
txt(N/"code/run_long.py",run)
txt(N/"review/runner_diff_from_signed4800.txt","".join(difflib.unified_diff((T/"code/run_long.py").read_text(encoding="utf-8-sig").splitlines(True),run.splitlines(True),fromfile="signed_runner_template",tofile="new2400_runner")))
for f in ("supervise_long.py","supervise_preflight.py","status_io.py"):shutil.copy2(T/"code"/f,N/"code"/f)
pre=(T/"code/preflight_long.py").read_text(encoding="utf-8-sig").replace("len(plan)==4800","len(plan)==2400").replace("all19200_training_presentations_date_excluded","all9600_training_presentations_date_excluded")
needle="del proc\n select_arm";assert needle in pre
pre=pre.replace(needle,"from development_loss import build_input_manifest\n manifest=build_input_manifest(proc)\n status['development_loss_inputs_verified']=len(manifest['records'])\n "+needle)
txt(N/"code/preflight_long.py",pre)
for name in ("development_loss.py",):shutil.copy2(Path(__file__).parent/name,N/"code"/name)
shutil.copy2(Path(__file__).parent/"audit_development_loss.py",N/"review/audit_development_loss.py")
audit=(T/"review/audit_4800.py").read_text(encoding="utf-8-sig")
for old,new in [("4800","2400"),("4801","2401"),("10800","3600"),("11280","3840"),("414","276"),("len(lock['stages'])==9","len(lock['stages'])==6"),("'stages':8","'stages':7")]:audit=audit.replace(old,new)
needle="csvout(R/'results/learning_curve.csv',summary)";assert needle in audit
audit=audit.replace(needle,"from audit_development_loss import audit_development_loss\n audit_development_loss()\n "+needle)
txt(N/"review/audit_2400.py",audit)
server=(T/"review/journal_view_server.py").read_text(encoding="utf-8-sig").replace("10800","3600").replace("7952","7955")
server=server.replace("if gs:state='generating_development_curve'","if (root/'results/development_loss_journal.jsonl').exists():state='measuring_development_loss'\n if gs:state='generating_development_curve'")
needle="'last_loss':last.get('loss')"
server=server.replace(needle,needle+",'fixed_final_step':2400,'new_generations_budget':276,'per_arm_completed':{a:max([1200]+[z['step'] for z in tc if z['arm']==a]) for a in ['A_basic','B_knowledge','C_unrelated_length_control']}")
txt(N/"review/journal_view_server.py",server)
html=(T/"review/index.html").read_text(encoding="utf-8-sig").replace("4800","2400").replace("10800","3600").replace("1200/2400/3600/2400","1200/1800/2400").replace("<option>2400</option><option>3600</option><option selected>2400</option>","<option>1800</option><option selected>2400</option>")
html=html.replace("<title>长程训练预算对照</title>","<title>321张标注图片 · 三组2400步训练</title>").replace("训练损失CSV</a>","训练损失CSV</a> · <a href='../results/development_loss_curve.csv'>验证损失CSV</a>")
txt(N/"review/index.html",html)
js=(T/"review/viewer.js").read_text(encoding="utf-8-sig").replace("10800","3600").replace("414","276")
js=js.replace("p.state+' · '","({'training':'正在训练','preparing_training_inputs':'准备训练数据','preparing_generation':'训练完成，准备评估','measuring_development_loss':'计算验证损失','generating_development_curve':'生成验证预测','computations_complete_pending_local_audit':'计算完成，正在核对','failed':'运行异常，等待检查'}[p.state]||p.state)+' · '")
txt(N/"review/viewer.js",js)
txt(N/"review/background_run.py",(T/"review/background_run.py").read_text(encoding="utf-8-sig").replace("audit_4800.py","audit_2400.py"))
freeze=(T/"code/freeze_4800.py").read_text(encoding="utf-8-sig")
for old,new in [("4800","2400"),("10800","3600"),("11280","3840"),("414","276")]:freeze=freeze.replace(old,new)
freeze=freeze.replace("'review/prepare_audit_2400.py'","'review/audit_development_loss.py','review/review_setup_2400.py'")
txt(N/"code/freeze_2400.py",freeze)
shutil.copy2(Path(__file__),N/"review/review_setup_2400.py")
for f in list((N/"code").glob("*.py"))+list((N/"review").glob("*.py")):ast.parse(f.read_text(encoding="utf-8-sig"),filename=str(f))
put(N/"review/setup_receipt.json",{"state":"prepared_pending_preflight","time":datetime.now(timezone.utc).isoformat(),"human_request":"我不是有300多张标记好的图片嘛？用那个数据集，跑2400步","arms":P["arms"],"train_images":275,"development_images":46,"annotation_images":321,"annotation_boxes":338,"date_and_sha_disjoint":True,"fixed_start":1200,"fixed_final":2400,"new_unique_optimizer_updates":3600,"new_generations":276,"old_raw_outputs_bound_for_reuse":690,"development_loss_forward_calls":414,"same_numerical_common_sha256":sha(N/"code/common.py"),"cancelled4800_partial_state_used":False,"old_data_and_experiments_modified":False})
notes="""# 321张标注图片的三组2400步续训

沿用321张人工确认图、338框，其中275训练/46开发；按日期及图片SHA隔离。开发图36单框/6多框/4负图，已多次看过，只是开发集。
三组基础提示、原极光知识、等长无关文本不改。每组从正式完整1200检查点继续到总2400，新增1200步，共3600唯一新增更新。已取消的4800项目只作为只读代码模板，不取它的部分训练状态，也不恢复它。
batch4、AdamW1e-4常量、种子26、配对顺序、answer-only坐标token CE、语言q/v LoRA不变，视觉冻结。最终2400，不挑最高中间阶段。1400/1600/1800/2000/2200/2400保存检查点；全部6个新评估状态锁定后，对1800及2400生成276条预测。旧5阶段690条受签缓存复用，无追问追框。
锁定后另计算三组1200/1800/2400的46图答案CE验证损失，共414次前向，0更新/0生成；与单框F1、多框任意命中F1、全目标F1、FP/FN一起分析。不是基于验证损失选最优权重或提前停止。
多框任意预测命中任意人工框strictIoU>.5计TP1，成功后额外框不扣分；完全未中FN1、有预测再FP1。单框和多框F1分开，不能平均。另保留全目标逐框指标、IoU>.3/.7、负图误检。
预算：3600唯一更新、含人工恢复开始上限3840；新生成276；合成预检3步、真实预检0；wall最多12小时，新文件<=4GiB，D剩余>=20GiB。正常结束不再延长。
查看页 http://127.0.0.1:7955/review/index.html 。只从追加journal读取进度，不读正在替换的状态JSON。原7946至7954服务保持。
数值核验是同作者本地核验，不是独立P2；完成后还需真实检查4个预选病例×人工/三组的最终2400输出，保存实证分析、复现清单、completion receipt并暂停跟进。
"""
txt(N/"README_训练说明.md",notes);txt(N/"review/后续检查说明.md",notes)
put(N/"review/work_status.json",{"state":"PREPARING_PREFLIGHT","root":str(N),"fixed_final_step":2400,"new_updates":3600,"new_generations":276,"development_loss_forwards":414,"train_images":275,"development_images":46,"time":datetime.now(timezone.utc).isoformat()})
put(N/"review/milestones.json",{"events":[]})
print(json.dumps({"state":"prepared_pending_preflight","root":str(N),"new_unique_updates":3600,"new_generations":276,"development_loss_forwards":414},ensure_ascii=True))

