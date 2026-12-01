from pathlib import Path
import json,hashlib,shutil,datetime
root=Path(__file__).resolve().parent.parent;hist=root/'review/rejected_boxpaste_v1';hist.mkdir(exist_ok=True)
for rel in ['protocol.json','setup.py','code/common.py','code/data_pipeline.py','data/boundary_coefficients.json','review/CPU_precheck.json','review/augmentation_QA_selection.json']+[str(p.relative_to(root)).replace('\\','/') for p in (root/'data').glob('recipes_fold_*.json')]:
 q=hist/rel;q.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(root/rel,q)
obs=[{'id':'0_1_2','observed':'Visible rectangular bright patch in lower-middle field; source background is brighter than destination.'},{'id':'1_3_3','observed':'Bright rectangular strip/halo around right-lower added region, obvious synthetic boundary.'},{'id':'2_3_2','observed':'Very small added target close to bottom edge; source region context differs from destination.'},{'id':'0_1_3','observed':'Upper-left pasted region has a broad bright rectangular texture against the original smooth background.'}]
selection=json.loads((root/'review/augmentation_QA_selection.json').read_text(encoding='utf-8'))
for o in obs:
 e=next(r for r in selection['records'] if r['id']==o['id']);o.update(path=e['path'],sha256=e['sha256'],actually_opened=True)
receipt={'state':'rejected_before_any_optimizer_updates','reason':'Box-only region paste carries visible rectangular background intensity seams. It can introduce a shortcut contrary to intended morphology learning. No patch model will be trained.','actually_opened_views':4,'observations':obs,'remaining_four_views_not_claimed_reviewed':True,'artificial_updates':0,'formal_updates':0,'generation_calls':0,'preserved_history':str(hist),'time':datetime.datetime.now(datetime.timezone.utc).isoformat()}
(root/'review/rejected_augmentation.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8')
p=json.loads((root/'protocol.json').read_text(encoding='utf-8'));p.update(experiment='continuation_boundary_training_on_original_real_images_only',arms=['boundary_only'])
p['training']['total_formal_updates']=180;p['budget']['formal_optimizer_updates_max']=180;p['budget']['generation_call_limit']=39;p['eval'].update(new_oof_predictions=39,all_three_final60_locked_before_any_eval=True,fixed_candidate='boundary_only; no candidate selection')
p['eval'].pop('all_six_final60_locked_before_any_eval',None)
p['supervision']['augmentation']='none; proposed box paste rejected by actual four-view visual QA before training'
for k in list(p['treatment']):
 if k not in ['boundary_lambda','boundary_definition','class_balance','inference']:p['treatment'].pop(k)
p['preflight']={'artificial_only_optimizer_updates_max':3,'real_preflight_updates':0,'full_disk_restore_next_step_exact_required':True,'all39_original_CPU_inputs_and_boundary_tokens_checked':True,'not_independent_P1':True}
p['limitations']=[x for x in p['limitations'] if not x.startswith('B11 vs B01')];p['limitations'].append('360 candidate box-paste images were generated only in CPU preflight metadata, rejected before optimization; only four QA views actually opened, not eight accepted')
p['pre_training_revision']={'reason':'actual visual QA rejected rectangular seams, not selected by model scores','original_proposed_limit':360,'current_actual_limit':180,'old_protocol_preserved':str(hist/'protocol.json'),'new_real_optimizer_steps_so_far':0}
(root/'protocol.json').write_text(json.dumps(p,ensure_ascii=False,indent=2),encoding='utf-8')
(root/'review/active_CPU_precheck.json').write_text(json.dumps({'state':'original39_byte_paired_and_exact_continuation_stop_tokens_pass','original_images':39,'used_augmented_images':0,'original_input_manifest_sha256':hashlib.sha256((root/'data/original_input_manifest.json').read_bytes()).hexdigest(),'rejected_augmentation_receipt_sha256':hashlib.sha256((root/'review/rejected_augmentation.json').read_bytes()).hexdigest(),'formal_optimizer_updates':0,'artificial_optimizer_updates':0},indent=2),encoding='utf-8')
print(json.dumps({'active_arms':p['arms'],'formal_budget':180,'actual_optimization_so_far':0,'rejected_boxpaste':True},ensure_ascii=True))
