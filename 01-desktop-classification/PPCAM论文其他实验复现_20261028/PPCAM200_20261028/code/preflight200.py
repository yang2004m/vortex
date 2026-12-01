"""New-run checks, discarded synthetic optimization separated from formal training."""
import ast,hashlib,json,statistics,time,traceback
import numpy as np
import torch
from common import ROOT,read_csv,read_json,write_json,seed_all,now,sha
from model_adapter import build_model,ManifestDataset,logits_only,four_maps

def digest(model):
 h=hashlib.sha256()
 for k,v in model.state_dict().items():h.update(k.encode());h.update(v.detach().cpu().numpy().tobytes())
 return h.hexdigest()
def cpu():
 assert not (ROOT/'review/cpu_check.json').exists();torch.set_num_threads(4);seed_all(26)
 for f in (ROOT/'code').glob('*.py'):ast.parse(f.read_text(encoding='utf-8'))
 rows=read_csv(ROOT/'data/train_5475.csv');val=read_csv(ROOT/'data/validation_edited603.csv');assert len(rows)==5475 and len(val)==603
 for manifest in ['train_5475.csv','validation_edited603.csv','localization_inputs.csv']:
  for r in read_csv(ROOT/'data'/manifest):assert sha(r['image_path'])==r['image_sha256']
 plan=np.load(ROOT/'data/paired_indices_first100.npy');assert plan.shape==(100,684,8)
 for i in range(200):assert len(set(plan[i%100].reshape(-1).tolist()))==5472
 model=build_model().eval();initial_digest=digest(model)
 old=ROOT.parents[1]/'PPCAM原方案复现_20261027/results/checkpoints/initial.pt'
 state=torch.load(old,map_location='cpu',weights_only=False);h=hashlib.sha256()
 for k,v in state['model'].items():h.update(k.encode());h.update(v.numpy().tobytes())
 assert h.hexdigest()==initial_digest,'fresh seed26 differs from old fresh initialization';del state
 x=torch.zeros(1,1,440,440)
 with torch.no_grad():
  logits,maps,aux=four_maps(model,x)
  assert logits.shape==(1,2) and all(torch.isfinite(v).all() for v in maps.values())
 assert digest(model)==initial_digest
 write_json(ROOT/'review/cpu_check.json',{'status':'PASS','time':now(),'parameters':sum(p.numel() for p in model.parameters()),'state_keys':len(model.state_dict()),'fresh_seed26_initial_parameter_digest':initial_digest,'old_initial_weights_comparison':'CPU equality only; never loaded into training model','data_SHA_images_checked':5475+603+39,'source_identity_batches_per_epoch':684,'planned_200_batches':136800,'CPU_synthetic_forward_images':1,'new_GPU_forward_images':0,'new_optimizer_updates':0})
 print('CPU_PASS',flush=True)
def gpu():
 assert read_json(ROOT/'review/cpu_check.json')['status']=='PASS';assert not (ROOT/'review/gpu_preflight.json').exists()
 with (ROOT/'review/gpu_preflight_start.json').open('x',encoding='utf-8') as f:json.dump({'time':now(),'monotonic':time.monotonic(),'wall_hours':8,'created_once':True},f)
 torch.set_num_threads(4);seed_all(26);model=build_model().cuda().train();opt=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=.05);scaler=torch.amp.GradScaler('cuda');torch.cuda.reset_peak_memory_stats()
 x=torch.randn(8,1,440,440,device='cuda');y=torch.tensor([0,1]*4,device='cuda');counts=np.array([2382,3093]);w=torch.tensor(5475/(2*counts),dtype=torch.float32,device='cuda');records=[];successful=0
 for attempt in range(1,25):
  opt.zero_grad(set_to_none=True);torch.cuda.synchronize();begin=time.perf_counter()
  with torch.autocast('cuda',dtype=torch.float16):loss=torch.nn.functional.cross_entropy(model(x),y,weight=w)
  assert torch.isfinite(loss);scaler.scale(loss).backward();before=scaler.get_scale();scaler.step(opt);scaler.update();torch.cuda.synchronize();updated=scaler.get_scale()>=before
  successful+=int(updated);records.append({'attempt':attempt,'synthetic_images':8,'loss':loss.item(),'updated':updated,'seconds':time.perf_counter()-begin,'scale':scaler.get_scale()})
  write_json(ROOT/'review/gpu_preflight_attempts.json',records)
  if successful==3:break
 assert successful==3
 model.eval();val=read_csv(ROOT/'data/validation_edited603.csv')[:8];loader=torch.utils.data.DataLoader(ManifestDataset(val),batch_size=8)
 with torch.no_grad():
  for real,labels,_ in loader:assert torch.isfinite(logits_only(model,real.cuda())).all()
 report={'status':'PASS','time':now(),'GPU':torch.cuda.get_device_name(),'synthetic_forward_batches':len(records),'synthetic_forward_images':8*len(records),'synthetic_successful_updates_discarded':successful,'synthetic_AMP_skips':len(records)-successful,'actual_image_eval_forwards':8,'actual_image_optimizer_updates':0,'formal_optimizer_updates':0,'all_trial_weights_discarded':True,'no_recovery_replays':True,'peak_reserved_MiB':torch.cuda.max_memory_reserved()/2**20,'median_successful_batch_seconds':statistics.median(r['seconds'] for r in records if r['updated']),'wall_limit_hours':8,'original_100epoch_median_seconds':127,'rough_200_hours':200*127/3600,'records':records}
 write_json(ROOT/'review/gpu_preflight.json',report);print('GPU_PASS '+str(report),flush=True)
if __name__=='__main__':
 import sys
 try:cpu() if sys.argv[1]=='cpu' else gpu()
 except BaseException:
  write_json(ROOT/'review'/f'{sys.argv[1]}_preflight_error.json',{'time':now(),'traceback':traceback.format_exc()});raise
