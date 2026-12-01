from common import *
import traceback
status={'state':'checking_inputs','pid':os.getpid(),'time':utc(),'real_optimizer_updates':0,'artificial_optimizer_updates_started':0,'artificial_optimizer_updates_completed':0,'artificial_generations':0}
dump(ROOT/'review/preflight_status.json',status)
try:
 from transformers import AutoProcessor
 t0=time.perf_counter();assets=verify_source_files();pilot=json.loads((ROOT/'review/source_preflight.json').read_text(encoding='utf-8'))
 train=json.loads((ROOT/'data/train.json').read_text(encoding='utf-8'))['records'];ev=json.loads((ROOT/'data/eval_inputs.json').read_text(encoding='utf-8'))['records'];plan=json.loads((ROOT/'data/order.json').read_text(encoding='utf-8'))['ids_by_update']
 assert len(train)==275 and len(ev)==46 and len(plan)==2400 and all(len(z)==4 for z in plan)
 assert all('boxes' not in x for x in ev) and {d for x in train for d in x['dates']}.isdisjoint(d for x in ev for d in x['dates'])
 assert set(z for ids in plan for z in ids)=={x['id'] for x in train}
 assert plan[:1200]==json.loads((ROOT/'data/source_order_1200.json').read_text(encoding='utf-8-sig'))['ids_by_update']
 proc=AutoProcessor.from_pretrained(P['model_path'],min_pixels=P['input']['min_pixels'],max_pixels=P['input']['max_pixels'],local_files_only=True,trust_remote_code=False)
 proc.image_processor.min_pixels=P['input']['min_pixels'];proc.image_processor.max_pixels=P['input']['max_pixels'];proc.image_processor.size={'shortest_edge':P['input']['min_pixels'],'longest_edge':P['input']['max_pixels']}
 refs=json.loads((ROOT/'data/input_manifest.json').read_text(encoding='utf-8'))['arms'];n=0
 for arm in P['arms']:
  select_arm(arm);ref={x['id']:x for x in refs[arm]}
  for split,rs in (('train',train),('evaluation',ev)):
   for r in rs:
    e=prepare_record(proc,r,split=='train');x=ref[r['id']]
    assert e['input_sha256']==x['input_sha256'] and e['target']==x['target'] and tensor_sha(e['inputs']['pixel_values'])==x['pixel_sha256'];n+=1
  status.update(cpu_inputs_verified=n,current_arm=arm);dump(ROOT/'review/preflight_status.json',status);print(json.dumps({'event':'CPU_inputs_PASS','arm':arm,'verified':n}),flush=True)
 from development_loss import build_input_manifest
 manifest=build_input_manifest(proc)
 status['development_loss_inputs_verified']=len(manifest['records'])
 del proc
 select_arm('B_knowledge');model,proc,info=load_model();warm_frozen(model,proc)
 initial=trainable(model);initial_sha=state_sha(initial);base_raw=frozen_sha(model);base_numeric=frozen_value_sha(model)
 assert initial_sha==pilot['initial_adapter_sha256'] and base_raw==pilot['frozen_training_raw_sha256'] and base_numeric==pilot['frozen_numeric_sha256']
 im=Image.new('RGB',(440,440),(15,15,15));d=ImageDraw.Draw(im);boxes=[[90,90,180,180],[220,220,310,310],[100,260,160,330]]
 for b in boxes:d.rectangle(b,outline=(150,150,150),width=5)
 examples=[prepare(proc,im,{'width':440,'height':440,'boxes':boxes[:n]}) for n in range(4)]
 opt=optimizer(model);scale=scaler();steps=[];torch.cuda.reset_peak_memory_stats()
 def do():
  status['artificial_optimizer_updates_started']+=1;dump(ROOT/'review/preflight_status.json',status);z=update(model,opt,scale,examples);steps.append(z);status['artificial_optimizer_updates_completed']+=1;dump(ROOT/'review/preflight_status.json',status)
 do();save_checkpoint(ROOT/'review/preflight_resume.pt',model,opt,scale,-1,1,base_raw,initial_sha,'synthetic_only');do();expected=snapshot(model,opt,scale)
 ck=torch.load(ROOT/'review/preflight_resume.pt',map_location='cpu',weights_only=False);restore(model,opt,scale,ck);do();got=snapshot(model,opt,scale);exact={k:equal_tree(expected[k],got[k]) for k in ('adapter','optimizer','scaler','rng')};assert all(exact.values())
 assert frozen_sha(model)==base_raw and frozen_value_sha(model)==base_numeric
 del opt,scale,expected,got,ck;model.zero_grad(set_to_none=True)
 restored=[]
 for ai,s in enumerate(json.loads((ROOT/'data/continuation_sources.json').read_text(encoding='utf-8'))['sources']):
  assert sha(s['path'])==s['sha256'];c=torch.load(s['path'],map_location='cpu',weights_only=False)
  assert c['step']==1200 and c['fold']==ai and c['initial_adapter_sha256']==initial_sha and c['frozen_state_sha256']==base_raw
  assert state_sha(c['adapter'])==s['adapter_state_sha256']
  assert c['order_sha256']==s['source_order_sha256'] and c['protocol_sha256']==s['source_protocol_sha256']
  opt=optimizer(model);scale=scaler();restore(model,opt,scale,c)
  back=snapshot(model,opt,scale);same={k:equal_tree(back[k],c[k]) for k in ('adapter','optimizer','scaler','rng')};assert all(same.values()),same
  assert len(c['optimizer']['state'])==144 and all(int(v['step'])==1200 for v in c['optimizer']['state'].values())
  assert all(torch.isfinite(v).all() for v in c['adapter'].values())
  restored.append({'arm':s['arm'],'file_sha256':s['sha256'],'strict_144_keys':True,'optimizer_steps_all1200':True,'roundtrip_exact':same});del opt,scale,back,c;model.zero_grad(set_to_none=True);torch.cuda.empty_cache()
 load_trainable(model,initial);model.zero_grad(set_to_none=True)
 status.update(state='PASS',finished_utc=utc(),elapsed_seconds=time.perf_counter()-t0,source_assets=assets,model_info=info,initial_adapter_sha256=initial_sha,frozen_training_raw_sha256=base_raw,frozen_numeric_sha256=base_numeric,all963_inputs_reconstructed=True,all9600_training_presentations_date_excluded=True,source1200_states=restored,exact_synthetic_disk_next_step_restore=exact,synthetic_metrics=steps,peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20,protocol_sha256=sha(ROOT/'protocol.json'),common_sha256=sha(ROOT/'code/common.py'))
 dump(ROOT/'review/preflight.json',status);dump(ROOT/'review/preflight_status.json',status)
 print(json.dumps({'event':'preflight_PASS','real_updates':0,'synthetic_updates':3,'source120_exact_restored':3,'peak_reserved_MiB':status['peak_reserved_MiB']}),flush=True)
except BaseException as e:
 status.update(state='FAIL',error=repr(e),traceback=traceback.format_exc(),time=utc());dump(ROOT/'review/preflight_failure.json',status);dump(ROOT/'review/preflight_status.json',status);traceback.print_exc();sys.exit(1)
