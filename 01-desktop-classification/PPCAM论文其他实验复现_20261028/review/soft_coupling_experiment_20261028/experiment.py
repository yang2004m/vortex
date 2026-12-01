"""Bounded, one-pass frozen-checkpoint readout ablation. No training or auto-retry."""
import argparse, csv, hashlib, importlib.util, json, os, shutil, sys, time, traceback
from datetime import datetime, timezone, timedelta
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

BASE=Path(__file__).resolve().parent
ROOT=BASE.parents[1]
OLD=ROOT.parent/'PPCAM原方案复现_20261027'
RUN=BASE/'run_03'
TZ=timezone(timedelta(hours=8))
sys.stdout.reconfigure(encoding='utf-8')
def now(): return datetime.now(TZ).isoformat()
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def write(p,obj):
 with Path(p).open('x',encoding='utf-8') as f:json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False)
def event(kind,**kw):
 with (RUN/'journal.jsonl').open('a',encoding='utf-8') as f:
  f.write(json.dumps({'time':now(),'event':kind,**kw},ensure_ascii=False,allow_nan=False)+'\n');f.flush();os.fsync(f.fileno())
def module(path,name):
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def resource(start=None):
 assert shutil.disk_usage(ROOT).free>=20*2**30,'less than20GiB free'
 assert sum(p.stat().st_size for p in RUN.rglob('*') if p.is_file())<=2**30,'output exceeds1GiB'
 if start is not None:assert time.monotonic()-start<1800,'30minute wall budget'
def verify_inputs(protocol):
 for p,h in protocol['inputs'].items():assert sha(p)==h,'input changed:'+p
def prepare():
 RUN.mkdir(parents=True,exist_ok=False);resource()
 refs=ROOT/'review/localization_F1/run_20261028_073514_127345/reference_manifest.json'
 binding=read(OLD/'review/freeze.json')
 for r in binding['files']:assert sha(OLD/r['path'])==r['sha256'],r['path']
 assert len(binding['files'])==633
 for method in ['CAM','BCAM']:
  assert read(ROOT/method/'review/integrity_audit.json')['status']=='PASS'
  for name in ['worker_exit','worker_process_exit','audit_exit','supervisor_exit','train_wrapper_exit']:
   assert read(ROOT/method/'review'/f'{name}.json')['exit_code']==0
 locks=read(OLD/'review/checkpoint_lock.json')['checkpoints']
 inputs={}
 for p in [Path(__file__),OLD/'review/freeze.json',OLD/'review/checkpoint_lock.json',OLD/'code/model_adapter.py',OLD/'code/common.py',OLD/'protocol.json',refs,ROOT/'review/localization_F1/evaluate_saved_boxes.py',ROOT.parent/'classification/data/定位集150_v1/标注/box_已有39_原样副本.txt']:
  inputs[str(p)]=sha(p)
 records={}
 for tag in ['final','best']:
  ck=OLD/locks[tag]['file'];assert sha(ck)==locks[tag]['sha256'];inputs[str(ck)]=sha(ck)
  import torch
  checkpoint_meta=torch.load(ck,map_location='cpu',weights_only=False)
  assert checkpoint_meta['epoch_completed']=={'final':100,'best':96}[tag]
  assert checkpoint_meta['protocol_sha256']==sha(OLD/'protocol.json') and len(checkpoint_meta['model'])==152
  del checkpoint_meta
  pp=OLD/f'results/maps_{tag}/predictions.json';inputs[str(pp)]=sha(pp);records[tag]=read(pp)
  assert len(records[tag])==39
  for r in records[tag]:
   assert sha(r['image_path'])==r['image_sha256'];inputs[r['image_path']]=r['image_sha256']
   npz=OLD/f"results/maps_{tag}/{r['source_id']}.npz";inputs[str(npz)]=sha(npz)
 protocol={'prepared_at':now(),'authorization':'用户明确要求开始类别差分＋保留PSA线索的软耦合改进实验；S型筛选暂停。',
  'scope':'New frozen-weight localization readout experiment; no optimizer/backward/training; does not resume older automations or TSCAM/CATR',
  'states':{'final':100,'best':96},'main_checkpoint':'final100','secondary':'original classification-accuracy selected best96; never choose by localization',
  'checkpoints':locks,'alpha':0.5,'temperature':1.0,'target_class_index':1,'reference_class_index':0,
  'variants':{'C0':'P*ReLU(S1), original','C1':'P, PSA only','C2':'P*(0.5+0.5*native_minmax(ReLU(S1)))','C3':'P*sigmoid(S1-S0)','C4':'P*(0.5+0.5*sigmoid(S1-S0)), proposed'},
  'grid':'all coupling on original20x20 native grid before resize; n(constant)=0',
  'prediction_rule':'original cv2 INTER_LINEAR440, per-image per-map minmax(constant=0), strict >0.2,8connected,min_area1; all boxes, no class gating/NMS/filtering',
  'matching':'same saved matching code: continuous xyxy no+1, max-cardinality one-to-one IoU>=0.5 with independent sparse matching count',
  'reference_manifest':str(refs),'reference_images':39,'reference_boxes':45,'annotation_completeness':'USER_CONFIRMED_MISSING_BOXES; all unmatched predictions UNJUDGED, trueF1/FP/FN unknown',
  'conditional_F1':'2*known_matches/(all_predictions+45), only under AS_IF complete labels; not official F1 or a guaranteed lower bound',
  'dataset_usage':'previously inspected39 diagnostic/development images, no independent test, no selection by S morphology or model result',
  'no_hyperparameter_search':True,'precision':'same FP32 eval as frozen export; no AMP','batch_size':1,'seed':26,
  'baseline_parity_gate':'all4 original raw maps rtol1e-5 atol1e-7, logits rtol1e-5 atol1e-5, all original box lists EXACT for every image/state; failure stops, no automatic retry',
  'budget':{'maximum_forward_attempts':78,'maximum_optimizer_updates':0,'maximum_wall_seconds':1800,'maximum_output_bytes':2**30,'minimum_free_GiB':20,'maximum_torch_allocated_GiB':3},
  'visual_cases_fixed_before_new_forward':['L001','L005','L006','L028'],'inputs':inputs,'frozen_binding_items_verified':633,'inputs_read_only':True}
 write(RUN/'protocol.json',protocol)
 # CPU fixtures check common-mode invariance, zero-veto removal and PSA floor.
 from scipy.special import expit
 p=np.array([[0,.1],[.7,1]],dtype=np.float32);s0=np.array([[3,1],[2,-3]],dtype=np.float32);s1=np.array([[-1,-2],[-3,-4]],dtype=np.float32)
 d=s1-s0;new=p*(.5+.5*expit(d));assert np.all(p*np.maximum(s1,0)==0) and new.max()>0
 assert np.all(new>=.5*p) and np.all(new<=p)
 shift=np.array([[10,-4],[1,8]],dtype=np.float32);assert np.array_equal((s1+shift)-(s0+shift),d)
 assert np.allclose(expit(d),expit((s1+shift)-(s0+shift)))
 matcher=module(ROOT/'review/localization_F1/evaluate_saved_boxes.py','matching_checks')
 write(RUN/'cpu_checks.json',{'status':'PASS','common_shift_invariant':True,'PSA_floor':True,'zero_veto_fixture':True,'matching':matcher.selfcheck(),'GPU_forwards':0,'updates':0})
 write(RUN/'prelaunch_receipt.json',{'time':now(),'protocol_sha256':sha(RUN/'protocol.json'),'cpu_checks_sha256':sha(RUN/'cpu_checks.json'),'worker_script_sha256':sha(Path(__file__)),'new_optimizer_updates':0})
 print(json.dumps({'prepared':str(RUN),'protocol_sha256':sha(RUN/'protocol.json')},ensure_ascii=True))

def infer():
 protocol=read(RUN/'protocol.json');verify_inputs(protocol);resource()
 with (RUN/'inference.lock').open('x',encoding='utf-8') as f:json.dump({'time':now(),'pid':os.getpid(),'protocol_sha256':sha(RUN/'protocol.json')},f)
 start=time.monotonic();attempts=done=0
 try:
  import torch
  sys.path.insert(0,str(OLD/'code'))
  import model_adapter as adapter
  from common import seed_all
  torch.set_num_threads(4);seed_all(26)
  assert torch.cuda.is_available();torch.cuda.reset_peak_memory_stats()
  model=adapter.build_model().eval().cuda()
  for param in model.parameters():param.requires_grad_(False)
  event('inference_start',pid=os.getpid(),torch=torch.__version__,device=torch.cuda.get_device_name(),protocol_sha256=sha(RUN/'protocol.json'))
  with torch.inference_mode():
   for tag in ['final','best']:
    ck=OLD/protocol['checkpoints'][tag]['file'];state=torch.load(ck,map_location='cpu',weights_only=False)
    assert int(state['epoch_completed'])==protocol['states'][tag]
    model.load_state_dict(state['model'],strict=True)
    def state_digest():
     h=hashlib.sha256()
     for k,v in model.state_dict().items():h.update(k.encode());h.update(v.detach().cpu().numpy().tobytes())
     return h.hexdigest()
    before=state_digest();del state
    out=RUN/tag;out.mkdir(exist_ok=False)
    records=read(OLD/f'results/maps_{tag}/predictions.json');parity=[]
    for old in records:
     resource(start);assert attempts<78
     sid=old['source_id'];attempts+=1;event('forward_start',tag=tag,source_id=sid,attempt=attempts)
     x,_,_=adapter.ManifestDataset([{'image_path':old['image_path'],'class_label':1,'source_id':sid}])[0]
     capture={};handles=[]
     def head_capture(mod,args,result):capture['SAF_all_signed']=result.detach()
     def layer_capture(mod,args,result):capture.setdefault('PSA_per_layer',[]).append(result[1][:,0,0,1:].detach())
     handles.append(model.head.register_forward_hook(head_capture))
     for block in model.blocks:handles.append(block.register_forward_hook(layer_capture))
     try:logits,maps,aux=adapter.four_maps(model,x[None].cuda(),class_index=1)
     finally:
      for handle in handles:handle.remove()
     done+=1;event('forward_complete',tag=tag,source_id=sid,completed=done,optimizer_updates=0)
     assert torch.cuda.max_memory_allocated()<=3*2**30,'GPU allocation budget'
     a={k:v[0,0].cpu().numpy() for k,v in maps.items()}
     sall=capture['SAF_all_signed'][0].cpu().numpy();layers=torch.stack(capture['PSA_per_layer']).cpu().numpy().reshape(8,20,20)
     assert sall.shape==(2,20,20) and np.isfinite(sall).all()
     assert np.allclose(layers.sum(0),a['M2_PSA'],rtol=1e-5,atol=1e-7)
     orig=np.load(OLD/f'results/maps_{tag}/{sid}.npz');diff={};boxes_equal={}
     for name,array in a.items():
      diff[name]=float(np.abs(array-orig[name]).max());assert np.allclose(array,orig[name],rtol=1e-5,atol=1e-7),f'{tag}/{sid}/{name} raw mismatch'
      _,boxes=adapter.normalize_resize_and_boxes(array,old['width'],old['height'])
      boxes_equal[name]=boxes==old['maps'][name]['boxes_xyxy'];assert boxes_equal[name],f'{tag}/{sid}/{name} box mismatch'
     lv=logits[0].cpu().numpy();assert np.allclose(lv,old['logits'],rtol=1e-5,atol=1e-5),f'{tag}/{sid} logits mismatch'
     assert np.array_equal(a['M0_SAF'],np.maximum(sall[1],0))
     d=sall[1]-sall[0];g=torch.sigmoid(torch.from_numpy(d)).numpy()
     sp=a['M0_SAF'];gp=(sp-sp.min())/(sp.max()-sp.min()) if sp.max()>sp.min() else np.zeros_like(sp)
     p=a['M2_PSA'];variants={'C0':a['M3_PPCAM'],'C1':p,'C2':p*(.5+.5*gp),'C3':p*g,'C4':p*(.5+.5*g)}
     assert np.all(variants['C4']>=.5*p) and np.all(variants['C4']<=p)
     assert all(np.isfinite(v).all() for v in variants.values())
     np.savez_compressed(out/f'{sid}.npz',**a,**variants,S0_signed=sall[0],S1_signed=sall[1],D=d,G=g,PSA_per_layer=layers,SA=aux['sa'][0,0].cpu().numpy(),logits=lv)
     write(out/f'{sid}.json',{'source_id':sid,'image_path':old['image_path'],'image_sha256':old['image_sha256'],'checkpoint_sha256':old['checkpoint_sha256'],'logits':lv.tolist(),'width':old['width'],'height':old['height'],'baseline_max_abs_error':diff,'baseline_boxes_exact':boxes_equal,'baseline_logit_max_abs_error':float(np.abs(lv-old['logits']).max()),'raw_PSA_floor_holds':True})
     parity.append({'source_id':sid,'raw_map_max_abs_error':diff,'logits_max_abs_error':float(np.abs(lv-old['logits']).max()),'all_boxes_exact':True})
     print(f'{tag} {sid} parity PASS ({done}/78)',flush=True)
    assert state_digest()==before,'model state changed'
    write(out/'parity.json',{'status':'PASS','cases':parity,'model_state_before_after_sha256':before,'optimizer_updates':0})
  verify_inputs(protocol)
  write(RUN/'inference_receipt.json',{'status':'PASS','time':now(),'forward_attempts':attempts,'forward_completions':done,'optimizer_updates':0,'backward_calls':0,'AMP_skips':0,'replays':0,'baseline_parity_all78':True,'peak_GPU_allocated_bytes':torch.cuda.max_memory_allocated(),'elapsed_seconds':time.monotonic()-start,'protocol_sha256':sha(RUN/'protocol.json'),'frozen_inputs_unchanged':True})
  event('inference_complete',attempts=attempts,completions=done,optimizer_updates=0)
 except BaseException:
  (RUN/'inference_error.txt').write_text(traceback.format_exc(),encoding='utf-8');event('inference_failed',attempts=attempts,completions=done);raise
 finally:
  write(RUN/'inference_exit.json',{'time':now(),'pid':os.getpid(),'exit_code':0 if (RUN/'inference_receipt.json').exists() else 1,'forward_attempts':attempts,'forward_completions':done,'optimizer_updates':0})

def analyze():
 protocol=read(RUN/'protocol.json');verify_inputs(protocol)
 assert read(RUN/'inference_exit.json')['exit_code']==0 and read(RUN/'inference_receipt.json')['status']=='PASS'
 sys.path.insert(0,str(OLD/'code'));import model_adapter as adapter
 matcher=module(ROOT/'review/localization_F1/evaluate_saved_boxes.py','match_analysis')
 refs={r['image_sha256']:r for r in read(protocol['reference_manifest'])}
 summaries=[];details=[];predictions=[]
 for tag in ['final','best']:
  out=RUN/tag;gallery=out/'gallery';gallery.mkdir(exist_ok=False)
  original_records=read(OLD/f'results/maps_{tag}/predictions.json')
  accum={k:{'predictions':0,'matches':0,'empty_images':0,'allzero_maps':0} for k in protocol['variants']}
  for old in original_records:
   sid=old['source_id'];meta=read(out/f'{sid}.json');arrays=np.load(out/f'{sid}.npz');reference=refs[meta['image_sha256']];truth=reference['reference_boxes_xyxy'];case={'checkpoint_role':tag,**meta,'variants':{}}
   im=Image.open(meta['image_path']).convert('RGB');plate=Image.new('RGB',(6*300,325),'white');plate.paste(im.resize((300,300)),(0,25));draw=ImageDraw.Draw(plate);draw.text((4,6),f'{sid} original / reference45',fill='black')
   base=im.copy();painter=ImageDraw.Draw(base)
   for b in truth:painter.rectangle(b,outline='#ffad35',width=2)
   plate.paste(base.resize((300,300)),(0,25));smallviews={}
   for col,key in enumerate(protocol['variants'],1):
    normalized,boxes=adapter.normalize_resize_and_boxes(arrays[key],440,440);pred=[b['xyxy'] for b in boxes];pairs,ious=matcher.match_boxes(pred,truth)
    a=accum[key];a['predictions']+=len(pred);a['matches']+=len(pairs);a['empty_images']+=not bool(pred);a['allzero_maps']+=not bool(np.any(arrays[key]))
    item={'boxes_xyxy':boxes,'matched_reference_boxes':len(pairs),'one_to_one_matches':pairs,'reference_boxes_xyxy':truth,'IoU_matrix':ious.tolist(),'max_pair_IoU':float(ious.max()) if ious.size else 0.,'unmatched_predictions_UNJUDGED':len(pred)-len(pairs),'matched_reference_indices':[p['annotation_index'] for p in pairs]}
    case['variants'][key]=item;details.append({'tag':tag,'source_id':sid,'variant':key,'filename':Path(meta['image_path']).name,'reference_boxes':len(truth),'predicted_boxes':len(pred),'known_matches':len(pairs),'empty_prediction':not bool(pred),'max_pair_IoU':item['max_pair_IoU']})
    rgb=np.array(im,dtype=np.float32);rgb[:,:,0]=.65*rgb[:,:,0]+.35*normalized*255;rgb[:,:,1:]*=.8
    view=Image.fromarray(np.clip(rgb,0,255).astype('uint8'));paint=ImageDraw.Draw(view)
    for b in pred:paint.rectangle(b,outline='lime',width=2)
    smallviews[key]=view;plate.paste(view.resize((300,300)),(col*300,25));draw.text((col*300+3,6),f'{key} / {len(pred)} predictions',fill='black')
   plate.save(gallery/f'{sid}_all.jpg',quality=94)
   comparison=Image.new('RGB',(1760,470),'white');dd=ImageDraw.Draw(comparison)
   for col,(label,img) in enumerate([('Original / ORANGE=existing reference',base),('C0 original PPCAM',smallviews['C0']),('C1 PSA only',smallviews['C1']),('C4 proposed soft contrast',smallviews['C4'])]):
    comparison.paste(img,(440*col,30));dd.text((440*col+3,8),f'{sid} {label}',fill='black')
   comparison.save(gallery/f'{sid}_comparison.jpg',quality=95)
   predictions.append(case)
  for key,a in accum.items():
   summaries.append({'tag':tag,'epoch':protocol['states'][tag],'variant':key,'images':39,'reference_boxes':45,**a,'known_reference_recall':a['matches']/45,'matched_prediction_fraction_NOT_full_GT_precision':a['matches']/a['predictions'] if a['predictions'] else 0.,'conditional_F1_AS_IF_complete_NOT_official':2*a['matches']/(a['predictions']+45),'true_full_GT_F1':None})
 write(RUN/'predictions_and_matches.json',predictions)
 changes=[]
 for tag in ['final','best']:
  cases=[r for r in predictions if r['checkpoint_role']==tag]
  for key in ['C2','C3','C4']:
   for reference in ['C0','C1']:
    gained=[];lost=[]
    for r in cases:
     b=set(r['variants'][reference]['matched_reference_indices']);v=set(r['variants'][key]['matched_reference_indices'])
     gained += [[r['source_id'],i] for i in sorted(v-b)];lost += [[r['source_id'],i] for i in sorted(b-v)]
    changes.append({'tag':tag,'variant':key,'reference':reference,'gained_reference_boxes':gained,'lost_reference_boxes':lost})
 write(RUN/'summary.json',{'status':'INFERENCE_ABLATION_COMPLETE_INCOMPLETE_GT','results':summaries,'reference_match_changes':changes,'new_forwards':78,'new_optimizer_updates':0,'no_threshold_search':True})
 for filename,rows in [('summary.csv',summaries),('per_image.csv',details)]:
  with (RUN/filename).open('x',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 html=['<!doctype html><meta charset="utf-8"><title>PPCAM软耦合五组对照</title><style>body{font:16px sans-serif;max-width:1800px;margin:24px;background:#fafafa}img{width:100%;height:auto}section{padding:20px 0;border-top:1px solid #aaa}</style><h1>原版与软耦合：全部39图，两个锁定权重</h1><p>原图橙框为现有不完整标注；热图绿框为全部预测。每图分别归一化至0–1，红色较强，颜色不代表跨图绝对强度或已校准概率。没有按效果筛图。</p>']
 for tag in ['final','best']:
  html.append(f'<h2>{tag} / epoch{protocol["states"][tag]}</h2>')
  for r in read(OLD/f'results/maps_{tag}/predictions.json'):
   sid=r['source_id'];html.append(f'<section><h3>{sid} {Path(r["image_path"]).name}</h3><a href="{tag}/gallery/{sid}_all.jpg"><img loading="lazy" src="{tag}/gallery/{sid}_all.jpg"></a></section>')
 (RUN/'gallery.html').write_text('\n'.join(html),encoding='utf-8')
 lines=['# 类别差分＋PSA保底软耦合：同权重读出实验','',f'完成于{now()}。固定α=0.5、T=1；共78次单图FP32推理，优化更新0，无重训练、无跳步或恢复重放。原训练与自动任务仍暂停。','',
 '原版四图、分类logits与坐标已逐图对齐；所有78图的原版框列表完全一致。五种读出共用一次前向，因此分类结果相同。原始带符号S0/S1、差分D、门控G、8层PSA、各读出原生20×20数组和logits已保留。','',
 '本次使用全部历史39图和锁定旧版45框，未按S型或预测效果筛图。已知存在漏标，所以匹配数和已标框召回仅针对现有45框；下表“暂算F1”假设现有标注完整，不是真实完整GT的F1，也不保证是真实F1下界。所有未匹配预测语义待判定。此集已用于开发诊断，不是独立测试。','',
 '| 组 | 定位读出 |','|---|---|','| C0 | 原版：P×ReLU(S1) |','| C1 | 仅PSA：P |','| C2 | 仅软耦合：P×[0.5+0.5×原生网格归一化ReLU(S1)] |','| C3 | 仅类别差分：P×sigmoid(S1−S0) |','| C4 | 组合：P×[0.5+0.5×sigmoid(S1−S0)] |','',
 '所有读出先在原生20×20网格运算，再沿用原版插值／min-max／>0.2／8连通／最小面积1的出框流程，不按得分调参数。','']
 for tag in ['final','best']:
  lines += [f'## {tag}：第{protocol["states"][tag]}轮','','| 读出 | 全部预测框 | 匹配现有框 | 已标框召回 | 暂算F1（假设标注完整） | 空输出图 |','|---|---:|---:|---:|---:|---:|']
  for r in summaries:
   if r['tag']==tag:lines.append(f"| {r['variant']} | {r['predictions']} | {r['matches']}/45 | {r['known_reference_recall']:.2%} | {r['conditional_F1_AS_IF_complete_NOT_official']:.2%} | {r['empty_images']}/39 |")
 lines+=['','主结论以固定final100为准，best96仅作原分类选择权重的补充，不按定位分数改选。最终判断需同时比较C0与C1；只超过原版、未超过PSA，不能宣称耦合带来增益。没有负例穷尽标注，因此无法证明误检控制或正式泛化改善。','',
 '原图橙框为现有标注，热图绿框为预测；每幅热图独立归一化，颜色深浅不能作为不同读出的绝对证据强度比较。gallery.html覆盖全部39图与两份权重；final/gallery中的comparison图片比较原图、C0、C1、C4。','',
 '可复现清单：protocol.json、cpu_checks.json、inference_receipt.json、两组parity.json、原始NPZ、predictions_and_matches.json、逐图CSV及冻结源SHA。完整性核对由本地同一作者执行，不声称独立复核；技术完整性PASS不等于定位准确性PASS。']
 (RUN/'实验报告.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
 verify_inputs(protocol)
 write(RUN/'analysis_receipt.json',{'status':'COMPLETE_PENDING_ACTUAL_VISUAL_REVIEW','time':now(),'protocol_sha256':sha(RUN/'protocol.json'),'outputs':{str(p.relative_to(RUN)):sha(p) for p in sorted(RUN.rglob('*')) if p.is_file()},'new_GPU_forwards_in_analysis':0,'new_updates':0,'original_inputs_unchanged':True})
 print(json.dumps(summaries,ensure_ascii=True))

if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['prepare','infer','analyze']);args=parser.parse_args()
 {'prepare':prepare,'infer':infer,'analyze':analyze}[args.phase]()
