from job_io import *
import traceback
sys.path.insert(0,P['detector']['source_root']+'/code')
import common as native
from resolution import ResolutionDetector,decode
import torch,numpy as np
from PIL import Image

def main():
 binding=verify_binding();torch.set_num_threads(4);native.seed_all(26);assert torch.cuda.is_available();budget()
 rr=cases();prior={r['image_sha256']:r for r in read(ROOT/'data/detector_regression39.json')['records']};checks=[];done=sum(completed('detector',c,binding) for c in rr);start=time.perf_counter();status('detector','loading',completed=done)
 # Finish all39 historical regression images across their three original date folds first.
 for stage in ['historical_regression','remaining_images']:
  for fold in range(3):
   group=sorted([c for c in rr if c['source_fold']==fold and (c['sha256'] in prior)==(stage=='historical_regression') and not completed('detector',c,binding)],key=lambda c:c['id'])
   if not group:continue
   src=next(f for f in P['detector']['source_finals'] if f['fold']==fold);assert sha(src['path'])==src['sha256'];ck=torch.load(src['path'],map_location='cpu',weights_only=False);model=ResolutionDetector(Path(native.base_protocol()['source_assets']),pretrained=False);model.load_state_dict(ck['model'],strict=True);assert native.model_state_hash(model)==src['model_state_sha256'] and native.model_state_hash(model.encoder)==src['encoder_sha256'];model.requires_grad_(False).eval().to('cuda');del ck
   for c in group:
    assert time.perf_counter()-start<12*3600;assert sha(c['path'])==c['sha256'];im=Image.open(c['path']).convert('RGB');arr=np.asarray(im.resize((448,448),Image.Resampling.BILINEAR),np.float32)/255.;a=np.moveaxis(arr,-1,0).copy();inputsha=hashlib.sha256(a.tobytes()).hexdigest();t=time.perf_counter()
    with torch.inference_mode():
     out=model(torch.from_numpy(a).unsqueeze(0).to('cuda'));pred448=decode(out,448,448,.3,.3,10)[0];pred=native.original_predictions(pred448,c['width'],c['height'],448)
    if c['sha256'] in prior:
     old=prior[c['sha256']];assert old['fold']==fold and old['final_sha256']==src['sha256'] and len(pred)==len(old['predictions_native']),(c['filename'],pred,old['predictions_native']);d=max([abs(p[k]-q[k]) for p,q in zip(pred,old['predictions_native']) for k in ['x1','y1','x2','y2','score']]+[0.]);assert d<.002,(c['filename'],d);checks.append(dict(id=c['id'],source_fold=fold,predictions=len(pred),maximum_absolute_difference=d))
    commit(c,'detector',binding,pred,src,result_status='ok' if pred else 'no_box',provenance='new_inference',input_sha256=inputsha,seconds=time.perf_counter()-t,preprocessing='RGB PIL bilinear440to448, float32/255, CHW; model float32; score>=.3 peak5 top10 NMS.3',predictions_input448=pred448)
    done+=1;status('detector','predicting',completed=done,current_filename=c['filename'],source_fold=fold,stage=stage,elapsed_seconds=time.perf_counter()-start)
    if done%25==0:refresh(exports=done%100==0);budget();print(json.dumps({'model':'detector','completed':done,'total':len(rr)}),flush=True)
    del out
   assert native.model_state_hash(model)==src['model_state_sha256'] and native.model_state_hash(model.encoder)==src['encoder_sha256'];del model;torch.cuda.empty_cache()
  if stage=='historical_regression':
   priorchecks=read(ROOT/'review/detector_regression.json')['records'] if (ROOT/'review/detector_regression.json').exists() else []
   allchecks={x['id']:x for x in priorchecks+checks};assert len(allchecks)==39;dump(ROOT/'review/detector_regression.json',dict(state='PASS',actual_images=39,three_full_checkpoints_strictly_loaded=True,maximum_coordinate_or_score_difference=max(x['maximum_absolute_difference'] for x in allchecks.values()),records=list(allchecks.values())))
 refresh(exports=True);status('detector','complete',completed=done,elapsed_seconds=time.perf_counter()-start);assert done==len(rr)
if __name__=='__main__':
 try:main()
 except BaseException as e:dump(ROOT/('results/detector_failure_'+str(os.getpid())+'.json'),dict(time=utc(),error=repr(e),traceback=traceback.format_exc()));status('detector','failed',error=repr(e));raise
