import os,sys,json,time,hashlib,argparse,re,shutil
from pathlib import Path
import torch
from PIL import Image
from transformers import Qwen3VLForConditionalGeneration,AutoProcessor,BitsAndBytesConfig
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'results/morphology_audit_20261113';MODEL=Path('/root/autodl-tmp/qwen/scheme_comparison_20261118/workspace/Qwen3-VL-4B')
PROMPT='''Inspect two static grayscale auroral images: image 1 is a target crop, image 2 is its 1.5x context. Describe the SAME CENTRAL target, not an unrelated feature in the context. No source label is provided. Do not infer real rotation, motion, current, color, or physical scale. A simple U bend is NOT a spiral. Spiral requires a traceable arm winding around a local center; curl a localized returning/rolled segment; hook a hooked tip without necessarily a full winding. Fold is a doubled-back ribbon; crossing needs separate paths. When obscured or unresolved use uncertain. Output ONLY compact JSON using EXACT keys and values:
{"morphology_labels":["spiral|curl|hook|bend|fold|crossing|diffuse|uncertain"],"winding_evidence":"clear|partial|absent|uncertain","arc_continuity":"continuous|fragmented|uncertain","contrast":"high|medium|low","context_needed":true,"visual_evidence":"one short concrete English sentence","confidence":0.0,"features":{"local_center":"yes|no|unknown","returning_tip":"yes|no|unknown","attached_arc":"yes|no|unknown","multiple_centers":"yes|no|unknown","multiple_curls":"yes|no|unknown","parallel_arcs":"yes|no|unknown","open_curve":"yes|no|unknown","wave":"yes|no|unknown","brightness_variation":"yes|no|unknown","occluded":"yes|no|unknown","truncated":"yes|no|unknown","inner_outer_connection":"yes|no|unknown"}}.
Use an actual array of selected labels, actual booleans, and a number from 0 to 1. Features describe visible evidence, not logical implications of class names. When no narrow arc is resolved, arc continuity is uncertain. Confidence is subjective, not calibrated.'''
LABELS={'spiral','curl','hook','bend','fold','crossing','diffuse','uncertain'}
FEATURES={'local_center','returning_tip','attached_arc','multiple_centers','multiple_curls','parallel_arcs','open_curve','wave','brightness_variation','occluded','truncated','inner_outer_connection'}
def validate(x):
 assert isinstance(x,dict)and isinstance(x['morphology_labels'],list)and x['morphology_labels']and set(x['morphology_labels'])<=LABELS
 assert x['winding_evidence']in ['clear','partial','absent','uncertain']
 assert x['arc_continuity']in ['continuous','fragmented','uncertain']
 assert x['contrast']in ['high','medium','low']and type(x['context_needed'])is bool
 assert isinstance(x['visual_evidence'],str)and len(x['visual_evidence'])>5
 assert type(x['confidence'])in [int,float]and 0<=x['confidence']<=1
 assert set(x['features'])==FEATURES and all(v in ['yes','no','unknown']for v in x['features'].values())
 return x
def parse(raw):
 s=raw.strip();s=re.sub(r'^```(?:json)?\s*|\s*```$','',s)
 return validate(json.loads(s[s.index('{'):s.rindex('}')+1]))
def main():
 p=argparse.ArgumentParser();p.add_argument('--phase',choices=['pilot','batch'],default='pilot');p.add_argument('--limit',type=int);p.add_argument('--batch-size',type=int,default=4);p.add_argument('--retry-invalid',action='store_true');args=p.parse_args()
 rows=json.loads((OUT/'regions.json').read_text(encoding='utf-8'));pilot=set(json.loads((OUT/'pilot_ids.json').read_text(encoding='utf-8')))
 if args.phase=='batch'and not(OUT/'pilot_gate.json').exists():raise RuntimeError('Pilot gate required')
 if args.phase=='batch'and not all(json.loads((OUT/'pilot_gate.json').read_text())[k]for k in ['proceed','visual_review_completed']):raise RuntimeError('Pilot stability and visual review gate required')
 jobs=[(r,rep)for r in rows if args.phase=='batch'or r['region_id']in pilot for rep in ([0,1]if r['region_id']in pilot else [0])]
 if args.limit:jobs=jobs[:args.limit]
 if args.retry_invalid:
  jobs=[(r,k)for r,k in jobs if(OUT/'raw'/f"{r['region_id']}_{k}.json").exists()and json.loads((OUT/'raw'/f"{r['region_id']}_{k}.json").read_text(encoding='utf-8'))['annotation']is None]
  (OUT/'raw_failures').mkdir(exist_ok=True)
  for r,k in jobs:shutil.copyfile(OUT/'raw'/f"{r['region_id']}_{k}.json",OUT/'raw_failures'/f"{r['region_id']}_{k}_{time.time_ns()}.json")
 else:jobs=[(r,k)for r,k in jobs if not(OUT/'raw'/f"{r['region_id']}_{k}.json").exists()]
 if not jobs:print('No pending jobs');return
 torch.set_num_threads(4);torch.manual_seed(20261113)
 print('Loading local frozen Qwen3-VL-4B, NF4, float16; jobs',len(jobs),flush=True)
 q=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_compute_dtype=torch.float16,bnb_4bit_use_double_quant=True)
 model=Qwen3VLForConditionalGeneration.from_pretrained(MODEL,local_files_only=True,quantization_config=q,device_map={'':0},torch_dtype=torch.float16,attn_implementation='sdpa').eval()
 for param in model.parameters():param.requires_grad_(False)
 processor=AutoProcessor.from_pretrained(MODEL,local_files_only=True,min_pixels=128*128,max_pixels=336*336);processor.tokenizer.padding_side='left'
 prompt=PROMPT+ ('\nSchema reminder: select at least one label, using uncertain if no form can be resolved. Each selected label must be a separate array element. Never output pipe-separated or slash-separated alternatives such as spiral|curl: if undecidable between alternatives, use uncertain and explain that uncertainty in visual_evidence. All other enum fields must select one permitted value, not a list of alternatives. visual_evidence must be a full English sentence stating the visible shape or limitation, not the single word uncertain.'if args.retry_invalid else'')
 meta={'model':str(MODEL),'quantization':'NF4 double quant, compute fp16','torch':torch.__version__,'prompt':prompt,'prompt_sha256':hashlib.sha256(prompt.encode()).hexdigest(),'primary_do_sample':False,'repeat_do_sample':True,'repeat_temperature':.35,'max_new_tokens':480,'training':False,'test_labels_provided':False,'feature_schema':sorted(FEATURES),'schema_retry':args.retry_invalid,'batch_size':args.batch_size}
 (OUT/'inference_config.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
 config_name=f'inference_config_{time.time_ns()}.json';(OUT/config_name).write_text(json.dumps(meta,indent=2),encoding='utf-8')
 jobs.sort(key=lambda z:(z[1],z[0]['region_id']))
 chunks=[]
 for repeat in [0,1]:
  subset=[j for j in jobs if j[1]==repeat]
  chunks.extend(subset[i:i+args.batch_size]for i in range(0,len(subset),args.batch_size))
 done=0
 for chunk in chunks:
  start=time.time();rep=chunk[0][1];raws=['']*len(chunk);batch_error=''
  try:
   texts=[];images=[]
   for r,_ in chunk:
    ims=[Image.open(r['target_path']).convert('RGB'),Image.open(r['context_path']).convert('RGB')]
    messages=[{'role':'user','content':[{'type':'image','image':im}for im in ims]+[{'type':'text','text':prompt}]}]
    texts.append(processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True));images.extend(ims)
   inp=processor(text=texts,images=images,padding=True,return_tensors='pt').to('cuda')
   torch.manual_seed(20261113+rep)
   with torch.inference_mode():
    gen=model.generate(**inp,max_new_tokens=480,do_sample=bool(rep),**({'temperature':.35,'top_p':.9}if rep else {}))
   raws=processor.batch_decode(gen[:,inp.input_ids.shape[1]:],skip_special_tokens=True)
  except Exception as e:batch_error=type(e).__name__+': '+str(e)
  if 'out of memory'in batch_error.lower():raise RuntimeError('Batch OOM: retry with --batch-size 1; no failure records committed')
  for (r,rep),raw in zip(chunk,raws):
   rid=r['region_id'];ann=None;error=batch_error
   if not error:
    try:ann=parse(raw)
    except Exception as e:error=type(e).__name__+': '+str(e)
   result={'region_id':rid,'repeat':rep,'annotation':ann,'raw_response':raw,'error':error,'elapsed_seconds':time.time()-start,'inference_batch_size':len(chunk),'model_config_file':config_name,'prompt_sha256':meta['prompt_sha256'],'schema_retry':args.retry_invalid}
   (OUT/'raw'/f'{rid}_{rep}.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8');done+=1
   print(f'{done}/{len(jobs)} {rid} rep{rep} batch {len(chunk)} {time.time()-start:.1f}s '+(str(ann['morphology_labels'])if ann else error),flush=True)
  torch.cuda.empty_cache()
if __name__=='__main__':main()
