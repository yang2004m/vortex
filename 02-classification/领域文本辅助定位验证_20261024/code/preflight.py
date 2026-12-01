from common import *
import traceback,importlib.metadata
status={"state":"preflight_cpu_inputs","pid":os.getpid(),"started_utc":utc(),"real_optimizer_updates":0,"artificial_optimizer_updates_started":0,"artificial_optimizer_updates_completed":0,"artificial_generations":0}
dump(ROOT/"review/preflight_status.json",status)
try:
 t0=time.perf_counter()
 from transformers import AutoProcessor,StoppingCriteria,StoppingCriteriaList
 source=verify_source_files()
 proc=AutoProcessor.from_pretrained(P["model_path"],min_pixels=P["input"]["min_pixels"],max_pixels=P["input"]["max_pixels"],local_files_only=True,trust_remote_code=False)
 proc.image_processor.min_pixels=P["input"]["min_pixels"];proc.image_processor.max_pixels=P["input"]["max_pixels"]
 proc.image_processor.size={"shortest_edge":P["input"]["min_pixels"],"longest_edge":P["input"]["max_pixels"]}
 train=json.loads((ROOT/"data/train.json").read_text(encoding="utf-8"))["records"]
 evalr=json.loads((ROOT/"data/eval_inputs.json").read_text(encoding="utf-8"))["records"]
 assert len(train)==275 and len(evalr)==46 and all("boxes" not in r for r in evalr)
 train_dates={d for r in train for d in r["dates"]};eval_dates={d for r in evalr for d in r["dates"]};assert train_dates.isdisjoint(eval_dates)
 plan=json.loads((ROOT/"data/order.json").read_text(encoding="utf-8"))["ids_by_update"];assert len(plan)==120 and all(len(x)==4 for x in plan)
 assert set(i for ids in plan for i in ids)<=set(r["id"] for r in train)
 allrows={};pixelref={};targetref={}
 for arm in P["arms"]:
  select_arm(arm);rows=[]
  for split,rr in (("train",train),("evaluation",evalr)):
   for r in rr:
    e=prepare_record(proc,r,split=="train");pix=tensor_sha(e["inputs"]["pixel_values"])
    if r["id"] in pixelref:assert pix==pixelref[r["id"]]
    else:pixelref[r["id"]]=pix
    if split=="train":
     if r["id"] in targetref:assert targetref[r["id"]]==e["target"]
     else:targetref[r["id"]]=e["target"]
    rows.append({"id":r["id"],"split":split,"input_sha256":e["input_sha256"],"pixel_sha256":pix,"input_tokens":e["inputs"]["input_ids"].shape[1],"target":e["target"],"answer_tokens":e["answer_len"],"image_sha256":r["sha256"]})
    del e
  allrows[arm]=rows;status.update(current_arm=arm,cpu_prepared=sum(len(x) for x in allrows.values()));dump(ROOT/"review/preflight_status.json",status)
  print(json.dumps({"event":"cpu_inputs_verified","arm":arm,"images":len(rows)}),flush=True)
 b={r["id"]:r for r in allrows["B_knowledge"]};c={r["id"]:r for r in allrows["C_unrelated_length_control"]}
 assert all(b[i]["input_tokens"]==c[i]["input_tokens"] for i in b)
 dump(ROOT/"data/input_manifest.json",{"arms":allrows,"all_train_pixels_targets_orders_paired":True,"B_C_total_tokens_exact_match":True,"evaluation_supervised_forwards":0})
 del proc
 select_arm("B_knowledge");status["state"]="preflight_cuda";dump(ROOT/"review/preflight_status.json",status)
 model,proc,info=load_model();warm=warm_frozen(model,proc)
 init=trainable(model);initial_sha=state_sha(init);base_raw=frozen_sha(model);base_numeric=frozen_value_sha(model)
 assert set(warm["changed_keys"])==set(json.loads((ROOT/"data/runtime_bias_contract.json").read_text(encoding="utf-8"))["allowed_exact_dtype_transition_keys"])
 im=Image.new("RGB",(440,440),(15,15,15));draw=ImageDraw.Draw(im)
 for bb in ([90,90,180,180],[220,220,310,310],[100,260,160,330]):draw.rectangle(bb,outline=(150,150,150),width=5)
 bb=[[90,90,180,180],[220,220,310,310],[100,260,160,330]]
 examples=[prepare(proc,im,{"width":440,"height":440,"boxes":bb[:n]}) for n in range(4)]
 opt=optimizer(model);scale=scaler();steps=[];torch.cuda.reset_peak_memory_stats()
 def do_update():
  status["artificial_optimizer_updates_started"]+=1;dump(ROOT/"review/preflight_status.json",status)
  t=time.perf_counter();row=update(model,opt,scale,examples);torch.cuda.synchronize();row["seconds"]=time.perf_counter()-t
  status["artificial_optimizer_updates_completed"]+=1;steps.append(row);dump(ROOT/"review/preflight_status.json",status);return row
 do_update();save_checkpoint(ROOT/"review/preflight_resume.pt",model,opt,scale,-1,1,base_raw,initial_sha,"artificial_fixture")
 do_update();expected=snapshot(model,opt,scale)
 disk=torch.load(ROOT/"review/preflight_resume.pt",map_location="cpu",weights_only=False);restore(model,opt,scale,disk);do_update();got=snapshot(model,opt,scale)
 exact={k:equal_tree(expected[k],got[k]) for k in ("adapter","optimizer","scaler","rng")};assert all(exact.values()),exact
 assert frozen_sha(model)==base_raw and frozen_value_sha(model)==base_numeric
 load_trainable(model,init);model.zero_grad(set_to_none=True);del opt,scale,disk,expected,got;torch.cuda.empty_cache()
 model.gradient_checkpointing_disable();model.eval()
 class Stop(StoppingCriteria):
  def __init__(self):self.t=time.perf_counter()
  def __call__(self,input_ids,scores,**kw):return time.perf_counter()-self.t>30
 e=prepare(proc,im,None)
 status["artificial_generations"]=1;dump(ROOT/"review/preflight_status.json",status)
 with torch.inference_mode():
  gen=model.generate(**{k:v.cuda() for k,v in e["inputs"].items()},do_sample=False,max_new_tokens=160,num_beams=1,use_cache=True,stopping_criteria=StoppingCriteriaList([Stop()]))
 raw=proc.batch_decode(gen[:,e["inputs"]["input_ids"].shape[1]:],skip_special_tokens=True)[0]
 assert frozen_value_sha(model)==base_numeric and state_sha(trainable(model))==initial_sha and not any(p.grad is not None for p in model.parameters())
 status.update(state="PASS",finished_utc=utc(),source_assets=source,model_info=info,initial_adapter_sha256=initial_sha,frozen_training_raw_sha256=base_raw,frozen_numeric_sha256=base_numeric,exact_disk_next_step_restore=exact,synthetic_update_metrics=steps,mean_update_seconds=sum(s["seconds"] for s in steps)/3,
 peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20,synthetic_generation_raw=raw,real_generations=0,all321_images_three_prompts_cpu_verified=True,protocol_sha256=sha(ROOT/"protocol.json"),common_sha256=sha(ROOT/"code/common.py"),prompts_sha256=sha(ROOT/"data/prompts.json"),versions={k:importlib.metadata.version(k) for k in ["torch","transformers","bitsandbytes","accelerate"]},elapsed_seconds=time.perf_counter()-t0)
 dump(ROOT/"review/preflight.json",status);dump(ROOT/"review/preflight_status.json",status)
 print(json.dumps({"event":"preflight_PASS","synthetic_updates":3,"real_updates":0,"exact_restore":exact,"peak_reserved_MiB":status["peak_reserved_MiB"],"mean_update_seconds":status["mean_update_seconds"]}),flush=True)
except BaseException as e:
 status.update(state="FAIL",error=repr(e),traceback=traceback.format_exc(),time=utc());dump(ROOT/"review/preflight_failure.json",status);dump(ROOT/"review/preflight_status.json",status);traceback.print_exc();sys.exit(1)
