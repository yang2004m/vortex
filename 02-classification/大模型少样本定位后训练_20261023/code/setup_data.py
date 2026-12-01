from pathlib import Path
import json,hashlib,sys,datetime,shutil
root=Path(sys.argv[1]); smoke=Path(sys.argv[2]); base=Path(sys.argv[3]); legacy=Path(sys.argv[4])
def sha(p):return hashlib.file_digest(p.open('rb'),'sha256').hexdigest() if hasattr(hashlib,'file_digest') else hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
records=json.loads(legacy.read_text(encoding='utf-8'))['records']
assert len(records)==39 and sum(len(r['boxes']) for r in records)==45
assert len(set(r['group_id'] for r in records))==28
assert all(len(set(r['fold'] for r in records if r['group_id']==g))==1 for g in set(r['group_id'] for r in records))
for r in records:assert sha(Path(r['path']))==r['sha256']
dump(root/'data/legacy39.json',{'source_path':str(legacy),'source_sha256':sha(legacy),'records':records})
folds=[]
for fold in range(3):
 tr=[r for r in records if r['fold']!=fold];te=[r for r in records if r['fold']==fold]
 assert set(r['group_id'] for r in tr).isdisjoint(r['group_id'] for r in te)
 dump(root/('data/train_fold_'+str(fold)+'.json'),{'fold':fold,'records':tr})
 dump(root/('data/eval_fold_'+str(fold)+'.json'),{'fold':fold,'records':[{k:v for k,v in r.items() if k not in ['boxes','annotation_source']} for r in te]})
 folds.append({'fold':fold,'train_images':len(tr),'eval_images':len(te),'train_dates':sorted(set(r['group_id'] for r in tr)),'eval_dates':sorted(set(r['group_id'] for r in te))})
source=json.loads((base/'results/oof_records.json').read_text(encoding='utf-8'))['records']
old=[r for r in source if r['arm']=='geometry_replay448' and r['seed']==26]
assert len(old)==39 and {r['id'] for r in old}=={r['id'] for r in records}
dump(root/'data/dedicated448_seed26_reference.json',{'source_path':str(base/'results/oof_records.json'),'source_sha256':sha(base/'results/oof_records.json'),'records':old})
for r in old:
 gt=next(s for s in records if s['id']==r['id'])
 assert r['fold']==gt['fold'] and r['image_sha256']==gt['sha256'] and r['ground_truth_boxes_native']==gt['boxes']
protocol={'date':'2026-10-23','authorization':'User requested a bounded trial of post-training first, then an evidence-based paper assessment. No student distillation, synthetic expansion, prompt search or automatic extra rounds.',
 'model_id':'Qwen/Qwen3-VL-4B-Instruct','revision':'ebb281ec70b05090aa6165b016eac8ec08e71b17','model_path':str(smoke/'assets/qwen3_vl_4b'),'source_smoke_root':str(smoke),'runtime_python':str(smoke/'.venv/Scripts/python.exe'),
 'quantization':{'kind':'NF4','double_quant':True,'compute_dtype':'float16','device':'cuda:0','cpu_offload':False},
 'input':{'min_pixels':50176,'max_pixels':200704,'expected_size':[448,448],'batch_micro':1},
 'prompt':'Locate every auroral vortex in this image. Return only a JSON array of bounding boxes [x1,y1,x2,y2] in normalized coordinates from 0 to 1000. Return [] if none.',
 'supervision':{'kind':'answer-only causal language cross entropy','target':'all provided boxes, normalized 0..1000 rounded to nearest integer, sorted by x1,y1,x2,y2; im_end included','augmentation':'none','negative_data':'none; legacy provided boxes kept unchanged; completeness assumption disclosed'},
 'adapter':{'method':'LoRA','rank':8,'alpha':16,'dropout':0.0,'target_regex':r'model\.language_model\.layers\.\d+\.self_attn\.(q_proj|v_proj)','expected_target_modules':72,'vision_encoder_frozen':True,'base_all_frozen':True,'adapter_dtype':'float32','no_blanket_kbit_fp32_cast':True},
 'training':{'seed':26,'folds':[0,1,2],'updates_each':60,'total_formal_updates':180,'effective_batch':4,'micro_batch':1,'optimizer':'AdamW','lr':0.0001,'weight_decay':0.01,'betas':[0.9,0.999],'grad_clip':1.0,'schedule':'fixed constant lr','amp':'float16 GradScaler initial128','gradient_checkpointing':'non-reentrant','final_step':60,'checkpoints':[20,40,60],'weight_selection':'final60 only, no heldout score selection','sample_order':'seed26+100*fold; consecutive deterministic shuffled epochs of fold train records'},
 'generation':{'max_new_tokens':160,'do_sample':False,'num_beams':1,'use_cache':True,'max_seconds_each':90},
 'scoring':{'primary':'strict valid JSON list of boxes; reject invalid coordinates, retain valid boxes; no NMS/no score; original coordinates','secondary':'transparent format-only removal of fenced JSON and wrapping a flat 4-number tuple, never coordinate edits','iou_primary':0.5,'iou_supplementary':[0.3,0.7],'comparison':'strict IoU>threshold; one-to-one global highest IoU greedy; counts pooled over all39 before F1','f1':'2TP/(2TP+FP+FN)','invalid_output':'raw saved, no re-asking; unparsable boxes not treated as valid predictions; invalid rate separately reported'},
 'eval':{'raw_baseline_images':39,'sft_oof_images':39,'generation_call_limit':78,'all_finals_locked_before_any_scoring':True,'folds':folds,'dedicated_reference':'fixed geometry_replay448 seed26, not three-seed mean'},
 'preflight':{'artificial_only_optimizer_updates_max':3,'next_step_exact_restore':True,'not_used_for_initialization':True,'no_real_preflight_updates':True},
 'budget':{'formal_optimizer_updates_max':180,'artificial_preflight_updates_max':3,'new_disk_GiB':3,'free_disk_floor_GiB':20,'formal_wall_seconds_max':7200,'generation_call_limit':78,'no_search':True},
 'limitations':['historical39 positive images/45 existing boxes,28 dates; repeatedly developed/viewed, not fresh blind or event-independent proof','single common pretrained model and one fine-tuning seed; no negative-only expert-labelled evaluation','adapter-only SFT, vision frozen, cannot claim visual encoder domain knowledge updated','raw baseline same model,prompt,input,quantization; historical specialized detector is a practical reference with different architecture/training budget','no overall research completion or independent P2 claim; improvements require new-event replication before publication claims']}
dump(root/'protocol.json',protocol)
dump(root/'review/work_status.json',{'state':'implementation_and_preflight_pending','formal_updates':0,'generation_calls':0,'root':str(root),'utc':datetime.datetime.now(datetime.timezone.utc).isoformat()})
dump(root/'review/milestones.json',{'events':[]})
print(json.dumps({'folds':folds,'D_free_GiB':shutil.disk_usage(root).free/2**30,'legacy_sha256':sha(legacy)},ensure_ascii=True))
