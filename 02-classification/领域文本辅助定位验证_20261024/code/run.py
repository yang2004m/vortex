from common import *
import traceback,shutil
from transformers import StoppingCriteria,StoppingCriteriaList

def main():
 binding=verify_binding(full=True)
 pre=json.loads((ROOT/"review/preflight.json").read_text(encoding="utf-8"));assert pre["state"]=="PASS"
 for k,p in (("protocol_sha256","protocol.json"),("common_sha256","code/common.py"),("prompts_sha256","data/prompts.json")):assert pre[k]==sha(ROOT/p)
 assert not (ROOT/"results/optimizer_journal.jsonl").exists(),"Formal run already started; no implicit replays"
 assert not (ROOT/"results/finals.lock.json").exists()
 status={"state":"loading","pid":os.getpid(),"started_utc":utc(),"binding_sha256":binding,"optimizer_updates_started":0,"optimizer_updates_completed":0,"generations_started":0,"generations_completed":0}
 dump(ROOT/"results/pipeline_status.json",status)
 start=time.perf_counter();select_arm("B_knowledge");model,proc,info=load_model();warm_frozen(model,proc)
 initial=trainable(model);initial_sha=state_sha(initial);base_raw=frozen_sha(model);base_numeric=frozen_value_sha(model)
 assert initial_sha==pre["initial_adapter_sha256"] and base_raw==pre["frozen_training_raw_sha256"] and base_numeric==pre["frozen_numeric_sha256"]
 torch.save(initial,ROOT/"results/initial_adapter.pt")
 dump(ROOT/"results/initialization.json",{"initial_adapter_sha256":initial_sha,"frozen_training_raw_sha256":base_raw,"frozen_numeric_sha256":base_numeric,"model_info":info,"all_arms_original_base_and_identical_initialization":True})
 train=json.loads((ROOT/"data/train.json").read_text(encoding="utf-8"))["records"];byid={r["id"]:r for r in train}
 evalr=json.loads((ROOT/"data/eval_inputs.json").read_text(encoding="utf-8"))["records"];assert all("boxes" not in r for r in evalr)
 assert set(d for r in train for d in r["dates"]).isdisjoint(d for r in evalr for d in r["dates"])
 plan=json.loads((ROOT/"data/order.json").read_text(encoding="utf-8"))["ids_by_update"]
 refs=json.loads((ROOT/"data/input_manifest.json").read_text(encoding="utf-8"))["arms"]
 finals=[];ledger=ROOT/"results/optimizer_journal.jsonl"
 def limits():
  assert shutil.disk_usage(ROOT).free>=20*2**30,"Disk free floor"
  assert sum(p.stat().st_size for d in ("results","logs") for p in (ROOT/d).rglob("*") if p.is_file())<=3*2**30,"New output disk budget"
 for ai,arm in enumerate(P["arms"]):
  limits();out=ROOT/"results/runs"/arm;out.mkdir(parents=True)
  ph=select_arm(arm);load_trainable(model,initial);seed_all(P["training"]["seed"])
  assert state_sha(trainable(model))==initial_sha
  opt=optimizer(model);scale=scaler();ref={x["id"]:x for x in refs[arm] if x["split"]=="train"};cache={}
  status.update(state="preparing_training_inputs",arm=arm);dump(ROOT/"results/pipeline_status.json",status)
  for r in train:
   e=prepare_record(proc,r,True);assert e["input_sha256"]==ref[r["id"]]["input_sha256"] and e["target"]==ref[r["id"]]["target"];cache[r["id"]]=e
  torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();history=[]
  for step,ids in enumerate(plan,1):
   if time.perf_counter()-start>P["budget"]["training_wall_seconds_max"]:raise TimeoutError("Training wall bound reached")
   assert status["optimizer_updates_started"]<360
   status.update(state="training",arm=arm,step_started=step);status["optimizer_updates_started"]+=1
   dump(ROOT/"results/pipeline_status.json",status)
   append_ledger(ledger,{"event":"started","arm":arm,"step":step,"ids":ids,"groups":[byid[i]["group_id"] for i in ids],"input_sha256":[cache[i]["input_sha256"] for i in ids],"prompt_sha256":ph,"time":utc()})
   t=time.perf_counter();row=update(model,opt,scale,[cache[i] for i in ids]);torch.cuda.synchronize()
   row.update(arm=arm,step=step,ids=ids,seconds=time.perf_counter()-t,peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20)
   history.append(row);status["optimizer_updates_completed"]+=1
   append_ledger(ledger,{"event":"completed",**row,"time":utc()})
   status.update(step_completed=step,last_loss=row["loss"],elapsed_seconds=time.perf_counter()-start,peak_reserved_MiB=row["peak_reserved_MiB"])
   dump(ROOT/"results/pipeline_status.json",status);dump(out/"run_status.json",status)
   if step in P["training"]["checkpoints"]:
    receipt=save_checkpoint(out/("step_%d.pt"%step),model,opt,scale,ai,step,base_raw,initial_sha,sha(ROOT/"data/order.json"))
    dump(out/("step_%d_receipt.json"%step),receipt)
   if step%10==0:
    limits();print(json.dumps({"event":"training_progress","arm":arm,"step":step,"loss":row["loss"],"total_completed":status["optimizer_updates_completed"],"seconds":row["seconds"]}),flush=True)
  assert frozen_sha(model)==base_raw and frozen_value_sha(model)==base_numeric
  shutil.copyfile(out/"step_120.pt",out/"final.pt")
  final={"arm":arm,"path":str(out/"final.pt"),"file_sha256":sha(out/"final.pt"),"adapter_state_sha256":state_sha(trainable(model)),"step":120,"initial_adapter_sha256":initial_sha,"frozen_numeric_sha256":base_numeric,"prompt_sha256":ph}
  finals.append(final);dump(out/"training_history.json",history);dump(out/"run_status.json",{"state":"training_complete","updates":120,"final":final,"base_unchanged":True})
  del opt,scale,cache;model.zero_grad(set_to_none=True);torch.cuda.empty_cache()
  print(json.dumps({"event":"arm_training_complete","arm":arm,"updates":120}),flush=True)
 assert status["optimizer_updates_completed"]==status["optimizer_updates_started"]==360
 lock={"state":"all_three_final120_locked","finals":finals,"binding_sha256":binding,"optimizer_updates":360,"generation_calls_before_lock":0,"frozen_numeric_sha256":base_numeric,"locked_utc":utc()}
 dump(ROOT/"results/finals.lock.json",lock);locksha=sha(ROOT/"results/finals.lock.json")
 model.gradient_checkpointing_disable();model.zero_grad(set_to_none=True);model.eval()
 class WallStop(StoppingCriteria):
  def __init__(self):self.t=time.perf_counter();self.hit=False
  def __call__(self,input_ids,scores,**kw):self.hit=time.perf_counter()-self.t>=90;return self.hit
 evalstart=time.perf_counter();inferledger=ROOT/"results/generation_journal.jsonl"
 for final in finals:
  arm=final["arm"];select_arm(arm)
  ck=torch.load(final["path"],map_location="cpu",weights_only=False)
  assert sha(final["path"])==final["file_sha256"] and ck["step"]==120 and ck["initial_adapter_sha256"]==initial_sha
  load_trainable(model,ck["adapter"]);del ck
  assert state_sha(trainable(model))==final["adapter_state_sha256"]
  model.zero_grad(set_to_none=True);model.eval();out=ROOT/"results/predictions"/arm;out.mkdir(parents=True)
  ref={x["id"]:x for x in refs[arm] if x["split"]=="evaluation"}
  for r in sorted(evalr,key=lambda x:x["id"]):
   if time.perf_counter()-evalstart>P["budget"]["evaluation_wall_seconds_max"]:raise TimeoutError("Evaluation wall bound")
   assert status["generations_started"]<P["budget"]["generation_calls_max"]
   e=prepare_record(proc,r,False);assert e["input_sha256"]==ref[r["id"]]["input_sha256"]
   inp={k:v.cuda() for k,v in e["inputs"].items()};stop=WallStop();status["generations_started"]+=1
   status.update(state="generating",arm=arm,current_id=r["id"]);dump(ROOT/"results/pipeline_status.json",status)
   append_ledger(inferledger,{"event":"started","arm":arm,"id":r["id"],"input_sha256":e["input_sha256"],"final_file_sha256":final["file_sha256"],"time":utc()})
   torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();t=time.perf_counter()
   with torch.inference_mode():
    g=model.generate(**inp,max_new_tokens=P["generation"]["max_new_tokens"],do_sample=False,num_beams=1,use_cache=True,stopping_criteria=StoppingCriteriaList([stop]))
   torch.cuda.synchronize();tokens=g[:,inp["input_ids"].shape[1]:];raw=proc.batch_decode(tokens,skip_special_tokens=True,clean_up_tokenization_spaces=False)[0]
   row={"id":r["id"],"arm":arm,"filename":r["filename"],"image_sha256":r["sha256"],"width":r["width"],"height":r["height"],"group_id":r["group_id"],"dates":r["dates"],"raw_output":raw,"generated_tokens":int(tokens.shape[1]),"token_cap_hit":tokens.shape[1]>=P["generation"]["max_new_tokens"],"wall_stop_hit":stop.hit,"seconds":time.perf_counter()-t,"input_sha256":e["input_sha256"],"prompt_sha256":final["prompt_sha256"],"final_file_sha256":final["file_sha256"],"final_adapter_sha256":final["adapter_state_sha256"],"binding_sha256":binding,"finals_lock_sha256":locksha,"optimizer_updates":0,"peak_reserved_MiB":torch.cuda.max_memory_reserved()/2**20}
   dump(out/(r["id"]+".json"),row);status["generations_completed"]+=1
   append_ledger(inferledger,{"event":"completed","arm":arm,"id":r["id"],"output_sha256":sha(out/(r["id"]+".json")),"time":utc()})
   dump(ROOT/"results/pipeline_status.json",status)
   print(json.dumps({"event":"prediction_done","arm":arm,"id":r["id"],"calls":status["generations_completed"],"tokens":row["generated_tokens"],"seconds":row["seconds"]}),flush=True)
   del g,tokens,inp,e;torch.cuda.empty_cache()
  terminal={"arm":arm,"adapter_state_sha256":state_sha(trainable(model)),"frozen_numeric_sha256":frozen_value_sha(model),"any_grad_present":any(p.grad is not None for p in model.parameters()),"time":utc()}
  dump(ROOT/"results"/("terminal_"+arm+".json"),terminal)
  assert terminal["adapter_state_sha256"]==final["adapter_state_sha256"] and terminal["frozen_numeric_sha256"]==base_numeric and not terminal["any_grad_present"]
  limits()
 assert status["generations_started"]==status["generations_completed"]==P["budget"]["generation_calls_max"]
 assert verify_binding(full=False)==binding
 status.update(state="computations_complete_pending_local_audit",finished_utc=utc(),training_actual_updates=360,artificial_updates=3,heldout_predictions=status["generations_completed"],elapsed_seconds=time.perf_counter()-start)
 dump(ROOT/"results/pipeline_status.json",status)
 print(json.dumps({"event":"computations_complete","updates":360,"predictions":status["generations_completed"]}),flush=True)
if __name__=="__main__":
 try:main()
 except BaseException as e:
  fail={"state":"failed","pid":os.getpid(),"time":utc(),"error":repr(e),"traceback":traceback.format_exc(),"gpu":gpu()}
  dump(ROOT/"results"/("failure_%d.json"%os.getpid()),fail)
  p=ROOT/"results/pipeline_status.json"
  if p.exists():
   s=json.loads(p.read_text(encoding="utf-8"));s.update(state="failed",error=repr(e));dump(p,s)
  traceback.print_exc();sys.exit(1)
