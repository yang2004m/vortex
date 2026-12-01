from pathlib import Path
import json,hashlib,shutil,collections,random,importlib.util,csv,datetime
ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent
OLD=BASE/'视觉投影适配对照_20261023'
UI=BASE/'多目标完整输出对照_20261023/review/human_annotation_workspace'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def write(p,x):p=ROOT/p;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
for d in ['code','data','data/snapshot','review','results','logs','tmp','cache','reports']: (ROOT/d).mkdir(parents=True,exist_ok=True)
raw=(UI/'data/annotations.json').read_bytes();assert hashlib.sha256(raw).hexdigest()=='78a810b4b0d9911cfd91539b3aace236273f19b28a1bc8977d9823b07ec626ee'
a=read(UI/'data/annotations.json');c=read(UI/'data/candidates.json');by_a={r['id']:r for r in a['records']}
spec=importlib.util.spec_from_file_location('annotation_common',UI/'code/bridge_common.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);ui_binding=m.verify_sources()
part={k:[] for k in ['train','dev','test']};uncertain=[];all_rows=[];group_parts=collections.defaultdict(set);stats={};warnings=[]
for r in c['records']:
 ann=m.validate_annotation(by_a[r['id']],r,False);assert m.sha256(r['path'])==r['sha256'];group_parts[r['group_id']].add(r['partition'])
 if ann['status']=='complete':
  q={k:r[k] for k in ['id','path','filename','sha256','width','height','date','group_id','partition']};q.update(boxes=ann['boxes'],annotation_source='user whole-image human confirmation; reviewer y, not independently verified expert',annotation_revision=ann['revision'],full_image_review=True,human_confirmation=True);part[r['partition']].append(q)
 else:assert ann['status']=='uncertain';uncertain.append({**r,'annotation':ann})
 all_rows.append({'id':r['id'],'filename':r['filename'],'partition':r['partition'],'status':ann['status'],'boxes':len(ann['boxes']),'reviewer':ann['reviewed_by'],'revision':ann['revision'],'notes':ann['notes']})
assert len(a['records'])==len(c['records'])==48 and len(part['train'])==22 and len(part['dev'])==9 and len(part['test'])==11 and len(uncertain)==6
assert all(len(v)==1 for v in group_parts.values())
legacy=read(OLD/'data/train_fold_0.json')['records'];assert len(legacy)==26
all_new_groups={r['group_id'] for r in c['records']};legacy39=read(BASE/'大模型少样本定位后训练_20261023/data/legacy39.json')['records'];assert all_new_groups.isdisjoint(r['group_id'] for r in legacy39);assert set(r['sha256'] for r in c['records']).isdisjoint(r['sha256'] for r in legacy39)
for r in legacy: assert m.sha256(r['path'])==r['sha256']
for k,rows in part.items():
 stats[k]={'reviewed_complete':len(rows),'positive_images':sum(bool(r['boxes']) for r in rows),'verified_negative_images':sum(not r['boxes'] for r in rows),'targets':sum(len(r['boxes']) for r in rows),'multi_target_images':sum(len(r['boxes'])>1 for r in rows),'count_distribution':dict(collections.Counter(len(r['boxes']) for r in rows))}
 write(Path('data')/('labels_'+k+'.json'),{'records':rows,'selection':'only named complete whole-image human confirmation; uncertain excluded'})
 if k!='train':write(Path('data')/('infer_'+k+'.json'),{'records':[{kk:vv for kk,vv in r.items() if kk not in ['boxes','annotation_source','annotation_revision','full_image_review','human_confirmation']} for r in rows]})
write('data/train_legacy26.json',{'records':legacy});write('data/uncertain_excluded.json',{'records':uncertain,'training':False,'scoring':False,'negative':False})
(ROOT/'data/snapshot/annotations.json').write_bytes(raw);shutil.copyfile(UI/'data/candidates.json',ROOT/'data/snapshot/candidates.json');assert (UI/'data/annotations.json').read_bytes()==raw
write('review/annotation_acceptance.json',{'state':'local_file_audit_pass','user_message':'我已标注完毕','source':str(UI/'data/annotations.json'),'source_sha256':sha(UI/'data/annotations.json'),'source_binding_sha256':ui_binding['binding_sha256'],'all48_reviewed':True,'complete':42,'uncertain':6,'partitions':stats,'all_images_sha_match':True,'all_coords_finite_original_bounds':True,'date_partition_overlap':0,'exact_image_duplicate':0,'legacy39_date_overlap':0,'legacy39_exact_duplicate':0,'reviewer':'y (user confirmation; no expert credential claim)','immutable_snapshot':True,'live_ui_not_modified':True,'new_revisions_not_consumed_automatically':True,'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()})
with (ROOT/'review/annotation_summary.csv').open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(all_rows[0]));w.writeheader();w.writerows(all_rows)
source=read(OLD/'results/finals.lock.json')['finals'][0];assert source['fold']==0 and sha(source['path'])==source['file_sha256']
p=read(OLD/'protocol.json');p.update(date='2026-10-23',experiment='complete_new_human_labels_equal_step_replay_control',authorization='User authorized continuing project, GPU, D storage and completed the 48-image whole-image annotation task; new train/dev/test partitions preserved.',reference_root=str(OLD),source_adapter=source,arms=['legacy_replay','new_label_replay'],reference_arm='frozen_source_fold0',selection='all three fixed variants reported; no dev/test checkpoint, threshold, seed, prompt or fold selection')
p['training'].update(seed=26,folds=[],updates_each=60,total_formal_updates=120,lr=0.00005,checkpoints=[20,40,60],weight_selection='final60 only; both arms locked before dev/test inference',sample_order='signed fixed plans; same two legacy anchor examples each update; control two more legacy examples, treatment two new-train examples')
p['treatment']={'extra_adapter_init_seed':20261023,'only_learning_change':'replace two of four legacy replay images per optimizer batch with two new completely human-labelled train images; both arms restart optimizer from same signed visual-merger fold0 final60 source','new_train_images':22,'new_train_targets':26,'new_verified_negative_images':3,'uncertain_excluded':6,'inference':'one whole image, original fixed prompt; no supplied counts, second pass or patch verifier'}
p['supervision'].update(kind='original uniform answer-only causal language CE',loss_normalization='mean answer token CE per image, then mean four images, all weights1',augmentation='none',negative_data='three explicit user-confirmed whole-image negatives from new train only; historical provided-box completeness assumption remains',target='all boxes in fixed annotation snapshot, sorted original coordinates -> normalized integers; [] only for confirmed negatives')
p['preflight']={'artificial_only_optimizer_updates_max':3,'real_preflight_updates':0,'full_disk_restore_next_step_exact_required':True,'counts_fixture':[0,1,2,3],'CPU_inputs':'all48 candidate geometry/image hashes; all48 supervised training-pool input tensors (26old+22new) plus20 GT-free eval inputs; no eval supervised forward before lock','not_independent_P1':True}
p['budget'].update(formal_optimizer_updates_max=120,artificial_preflight_updates_max=3,new_disk_GiB=2,free_disk_floor_GiB=20,formal_wall_seconds_max=3600,generation_call_limit=60,no_search=True,no_automatic_additional_trial=True,no_replay_without_new_budget=True)
p['eval']={'dev_images':9,'test_images':11,'uncertain_dev':3,'uncertain_test':1,'variants':['frozen_source_fold0','legacy_replay','new_label_replay'],'generation_calls':60,'all_two_final60_locked_before_any_eval':True,'test_gate':'all9 dev outputs x3 variants persisted first, no training/config mutation allowed between dev and test','freshness':'labels new to this VLM; candidate dates differ from legacy39, but drawn from historical train4380, candidate selection previously made, possible pretrained/unsupervised exposure; not external blind events','negative_F1_recall':None}
p['limitations']=['This is one bounded data-addition feasibility experiment, not a novel method or CVPR claim.','Original24/12/12 fixed candidate partitions become22/9/11 evaluable after6 explicitly uncertain exclusions; test remains11, not relabelled as12 completed.','Historical source fold0 predetermined by index0, not chosen using new dev/test; source learned26 legacy images, not pooled all39.','Source has historical visual-merger LoRA; original Qwen vision backbone remains frozen. Both new arms share same base/adapter initialization, optimizer and step count.','Only one fine-tuning seed; source was developed using legacy39. Reviewer y is the user, no expert credential or inter-rater agreement claimed.','New candidate pool is from originaltrain4380; date separation alone does not prove new events or rule out prior unlabeled exposure.','New test contains only two verified negative images and14 targets; no deployment false-positive claim or guaranteed70% F1.','Development set has no confirmed negative-only images; all fixed variants reported and no dev tuning performed.','Negative image F1/recall null; negative FP/image and empty-output rate reported separately.']
write('protocol.json',p)
for arm in p['arms']:
 rng0=random.Random(26001);rng1=random.Random(26002);rng2=random.Random(26003);old_ids=[r['id'] for r in legacy];new_ids=[r['id'] for r in part['train']]
 def stream(pool,rng):
  out=[]
  while len(out)<120:q=list(pool);rng.shuffle(q);out.extend(q)
  return out[:120]
 anchors=stream(old_ids,rng0);alternates=stream(old_ids,rng1);news=stream(new_ids,rng2);plan=[]
 for i in range(60):plan.append(anchors[2*i:2*i+2]+(alternates[2*i:2*i+2] if arm=='legacy_replay' else news[2*i:2*i+2]))
 write(Path('data')/('plan_'+arm+'.json'),{'arm':arm,'ids_by_update':plan,'shared_old_anchor_positions':[0,1],'negative_present':any(not {r['id']:r for r in part['train']}[i]['boxes'] for ids in plan for i in ids if i in new_ids)})
shutil.copytree(OLD/'deps',ROOT/'deps')
shutil.copyfile(OLD/'code/common.py',ROOT/'code/common.py');shutil.copyfile(OLD/'data/runtime_bias_contract.json',ROOT/'data/runtime_bias_contract.json')
write('review/source_selection.json',{'source':source,'reason':'fixed fold index0 from prior practical VLM visual projection trial; no new dev/test predictions used','same_initial_weights_both_arms':True,'optimizer_reset_both_arms':True,'historical39_not_scored_in_sample':True})
write('review/work_status.json',{'state':'annotation_snapshot_complete_implementation_preflight_pending','training_started':False,'counts':stats,'no_old_sources_modified':True})
(ROOT/'实验说明.md').write_text('# 新标注真实极光迁移对照\n\n48张均由用户审核，42张完成、6张不确定。保留原24训练/12开发/12测试分区；实际可用22/9/11，不确定不当负图。\n\n固定已有视觉投影LoRA的fold0 final60为共同起点：旧数据回放与新标注混合回放，各60步、每步4图。两组每步前2张旧图完全相同，后2张分别为旧图或新训练图。学习率统一5e-5，优化器统一重置。固定原提示、整图单次输出、最终60步；不加入边界损失、拼图或多目标权重。保留未继续训练的共同源作参照。\n\n全部新权重锁定后才评估开发9图，再一次评估测试11图。所有变体全部报告，无挑选。测试14框及2张确认负图数量很少；本轮不是外部盲测或算法创新证明。\n\n数据与模型全部新产物在D盘；源图及旧结果只读。人工工作台仍可编辑，训练只用此版本的签名快照。\n',encoding='utf-8')
print(json.dumps({'state':'snapshot_and_protocol_ready','root':str(ROOT),'stats':stats,'source':source,'disk_free_GiB':shutil.disk_usage(ROOT).free/2**30},ensure_ascii=False))
