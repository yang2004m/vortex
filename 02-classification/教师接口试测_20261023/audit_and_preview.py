from pathlib import Path
import json,sys,hashlib,csv,io,numpy as np
from PIL import Image,ImageDraw,ImageFont
r=Path(sys.argv[1]);res=r/'results';s=json.loads((res/'smoke_result.json').read_text(encoding='utf-8'));samples=json.loads((r/'sample_selection.json').read_text(encoding='utf-8'))['records'];byid={x['id']:x for x in samples}
receipts=[json.loads(p.read_text(encoding='utf-8')) for p in res.glob('launcher_exit_*.json')];assert len(receipts)==1;exitrec=receipts[0];assert exitrec['exit_code']==0
assert s['generation_calls_started']==s['generation_calls_completed']==2 and s['optimizer_updates']==0
bind=json.loads((r/'inference_binding.json').read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(r/'smoke_test.py')==bind['script_sha256']==s['script_sha256']
assert sha(r/'protocol.json')==bind['protocol_sha256']==s['protocol_sha256']
assert sha(r/'sample_selection.json')==bind['samples_sha256']
assert sha(r/'asset_manifest.json')==bind['assets_sha256']==s['asset_manifest_sha256']
def iou(a,b):
 inter=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]));u=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter;return inter/u if u>0 else 0
rows=[]
try:font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',15);small=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',13)
except OSError:font=ImageFont.load_default();small=font
panels=[]
for out in s['outputs']:
 src=byid[out['id']];assert sha(Path(src['path']))==src['sha256'];p=res/(out['id']+'_spatial_features.npz');assert sha(p)==out['feature_sha256']
 with np.load(p,allow_pickle=False) as z:
  feat=z['features_thwc'];assert list(feat.shape)==out['feature_shape_thwc'];assert np.isfinite(feat).all();assert feat.shape==(1,28,28,1024)
 parsed=json.loads(out['raw_output']);norm=[];flat=False
 if len(parsed)==4 and all(isinstance(x,(float,int)) for x in parsed):norm=[parsed];flat=True
 elif isinstance(parsed,list) and all(isinstance(x,list) and len(x)==4 for x in parsed):norm=parsed
 ow,oh=out['original_size_wh'];boxes=[[b[0]*ow/1000,b[1]*oh/1000,b[2]*ow/1000,b[3]*oh/1000] for b in norm]
 best=[max([iou(g,b) for b in boxes],default=0.0) for g in src['boxes']]
 row={'filename':out['filename'],'generation_seconds':out['generation_seconds'],'generated_tokens':out['generated_tokens'],'formal_schema_valid':not flat and not out['invalid_boxes'] and out['parse_error'] is None,'raw_output':out['raw_output'],'display_only_flat_box_interpretation':flat,'display_boxes_original_xyxy':boxes,'provided_box_count':len(src['boxes']),'best_IoU_for_each_provided_box':best,'feature_shape':out['feature_shape_thwc'],'feature_finite':True,'peak_reserved_MiB':out['peak_reserved_MiB']}
 rows.append(row)
 original=Image.open(src['path']).convert('RGB');gt=original.copy();pred=original.copy();gd=ImageDraw.Draw(gt);pd=ImageDraw.Draw(pred)
 for j,b in enumerate(src['boxes'],1):gd.rectangle(tuple(b),outline=(38,220,110),width=2);gd.text((b[0],max(0,b[1]-17)),f'Provided {j}',font=small,fill=(38,220,110))
 for j,b in enumerate(boxes,1):pd.rectangle(tuple(b),outline=(255,155,50),width=2);pd.text((b[0],max(0,b[1]-17)),f'Teacher {j}',font=small,fill=(255,155,50))
 if not boxes:pd.text((12,12),'Teacher returned []',font=font,fill=(255,155,50))
 canvas=Image.new('RGB',(3*440,500),'#161616');cd=ImageDraw.Draw(canvas)
 for x,title,img in [(0,'Original',original),(440,'Existing provided boxes',gt),(880,'Teacher output (display interpretation)',pred)]:canvas.paste(img,(x,40));cd.text((x+10,12),title,font=font,fill='white')
 note=out['filename']+' | '+('Flat 4-tuple interpreted as ONE box for display only.' if flat else 'No predicted boxes.')
 cd.text((10,480),note,font=small,fill='white');canvas.save(res/(out['id']+'_comparison.png'));panels.append(canvas)
combined=Image.new('RGB',(1320,1000),'#161616')
for k,panel in enumerate(panels):combined.paste(panel,(0,k*500))
combined.save(res/'two_case_comparison.png')
audit={'status':'LOCAL_RESOURCE_AND_FEATURE_INTERFACE_PASS_LOCALIZATION_NOT_QUALIFIED','numeric_and_hash_checks_pass':True,'two_generation_calls':True,'optimizer_updates':0,'strict_feature_shape':[1,28,28,1024],'all_features_finite':True,'rows':rows,'model_load_seconds':s['model_load_seconds'],'max_torch_reserved_MiB':max(x['peak_reserved_MiB'] for x in s['outputs']),'max_torch_allocated_MiB':max(x['peak_allocated_MiB'] for x in s['outputs']),'actual_python_pid':s['pid'],'launcher_child_pid':exitrec['child_pid'],'cpu_sampling_limitation':'Windows venv launcher child PID differs from actual Python worker. Parent sampled RSS describes launcher stub and is NOT the actual process peak. Actual per-image RSS values are in smoke_result; CPU load peak was not sampled.','actual_worker_per_image_RSS_MiB':[x['process_RSS_MiB'] for x in s['outputs']],'stderr_note':'A subprocess reader thread emitted UnicodeDecodeError during dependency probing; original stderr retained. Both model generation calls and feature export succeeded with exit0.','limits':['2 images only; no population F1 estimate','one flat coordinate tuple violates the requested array-of-boxes schema; display normalization is posthoc and is not treated as formal success','pre-language visual features are accessible but not demonstrated explanations or useful distillation targets','no full-precision comparison; quantized teacher only','not an independent P1/P2 audit; same author local checks','no student training']}
(res/'local_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
with (res/'two_image_summary.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print(json.dumps({'status':audit['status'],'rows':rows,'max_torch_reserved_MiB':audit['max_torch_reserved_MiB']},ensure_ascii=True,indent=2))
