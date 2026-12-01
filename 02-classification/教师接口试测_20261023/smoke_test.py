from pathlib import Path
import os,sys,json,time,hashlib,re,traceback,subprocess,importlib.metadata as metadata
ROOT=Path(__file__).resolve().parent
for key,name in [('HF_HOME','hf_cache'),('TORCH_HOME','torch_cache'),('XDG_CACHE_HOME','cache'),('TEMP','tmp'),('TMP','tmp')]:os.environ[key]=str(ROOT/name)
os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1';os.environ['HF_HUB_DISABLE_XET']='1'
RESULTS=ROOT/'results';RESULTS.mkdir(exist_ok=True)
def dump(path,obj):
    tmp=path.with_suffix(path.suffix+'.writing');tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8');os.replace(tmp,path)
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def gpu_snapshot():
    try:return subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.total,memory.used,memory.free','--format=csv,noheader,nounits'],text=True).strip()
    except Exception as e:return repr(e)
START=time.perf_counter();protocol=json.loads((ROOT/'protocol.json').read_text(encoding='utf-8'))
status={'status':'importing','optimizer_updates':0,'generation_calls_started':0,'generation_calls_completed':0,'images_uploaded':False,'pid':os.getpid(),'gpu_before':gpu_snapshot(),'protocol_sha256':sha(ROOT/'protocol.json'),'script_sha256':sha(Path(__file__))}
dump(RESULTS/'run_status.json',status)
try:
    import torch,numpy as np,psutil
    from PIL import Image,ImageDraw
    from transformers import Qwen3VLForConditionalGeneration,AutoProcessor,BitsAndBytesConfig,StoppingCriteria,StoppingCriteriaList
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.cuda.manual_seed_all(20261023)
    torch.manual_seed(20261023)
    class WallStop(StoppingCriteria):
        def __init__(self,seconds):self.start=time.perf_counter();self.seconds=seconds;self.hit=False
        def __call__(self,input_ids,scores,**kwargs):
            self.hit=time.perf_counter()-self.start>=self.seconds
            return self.hit
    def ordered_grid(raw,t,h,w,m):
        return raw.reshape(t,h//m,w//m,m,m,raw.shape[-1]).permute(0,1,3,2,4,5).reshape(t,h,w,raw.shape[-1])
    fixture=torch.tensor([0,1,4,5,2,3,6,7,8,9,12,13,10,11,14,15]).reshape(16,1)
    assert torch.equal(ordered_grid(fixture,1,4,4,2).flatten(),torch.arange(16))
    asset=json.loads((ROOT/'asset_manifest.json').read_text(encoding='utf-8'))
    assert asset['status']=='all_verified'
    for entry in asset['entries']:
        p=ROOT/'assets'/'qwen3_vl_4b'/entry['name']
        if p.stat().st_size!=entry['bytes']:raise RuntimeError('Asset size mismatch')
    versions={n:metadata.version(n) for n in ['torch','torchvision','transformers','bitsandbytes','accelerate','tokenizers','safetensors','huggingface-hub','Pillow','numpy','psutil']}
    status.update(status='loading_model',versions=versions,revision=asset['revision'],asset_manifest_sha256=sha(ROOT/'asset_manifest.json'),grid_fixture_pass=True)
    dump(RESULTS/'run_status.json',status)
    torch.cuda.reset_peak_memory_stats();load_begin=time.perf_counter()
    quant=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_compute_dtype=torch.float16,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True)
    model=Qwen3VLForConditionalGeneration.from_pretrained(str(ROOT/'assets'/'qwen3_vl_4b'),quantization_config=quant,torch_dtype=torch.float16,device_map={'':'cuda:0'},attn_implementation='sdpa',local_files_only=True,trust_remote_code=False)
    model.eval();model.requires_grad_(False)
    torch.cuda.synchronize()
    processor=AutoProcessor.from_pretrained(str(ROOT/'assets'/'qwen3_vl_4b'),min_pixels=protocol['input']['min_pixels'],max_pixels=protocol['input']['max_pixels'],local_files_only=True,trust_remote_code=False)
    ip=processor.image_processor
    ip.min_pixels=protocol['input']['min_pixels'];ip.max_pixels=protocol['input']['max_pixels']
    if hasattr(ip,'size'):ip.size={'shortest_edge':ip.min_pixels,'longest_edge':ip.max_pixels}
    model_load_s=time.perf_counter()-load_begin
    status.update(status='model_loaded',model_load_seconds=model_load_s,load_peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20,load_peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20,model_memory_footprint_bytes=model.get_memory_footprint(),trainable_parameter_elements=sum(p.numel() for p in model.parameters() if p.requires_grad),gpu_after_load=gpu_snapshot())
    dump(RESULTS/'run_status.json',status);print(json.dumps({'event':'model_loaded','seconds':model_load_s,'allocated_MiB':torch.cuda.memory_allocated()/2**20}),flush=True)
    records=json.loads((ROOT/'sample_selection.json').read_text(encoding='utf-8'))['records'];outputs=[]
    visual=model.model.visual;merge=int(visual.config.spatial_merge_size);feature_cache=[]
    def hook(module,args,out):feature_cache.append((out[0] if isinstance(out,tuple) else out).detach().cpu())
    handle=visual.blocks[-1].register_forward_hook(hook)
    messages=[{'role':'user','content':[{'type':'image'},{'type':'text','text':protocol['prompt']}]}]
    text=processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
    for idx,r in enumerate(records):
        if sha(Path(r['path']))!=r['sha256']:raise RuntimeError('Image signature mismatch')
        original=Image.open(r['path']).convert('RGB');width,height=original.size
        inputs=processor(text=[text],images=[original],return_tensors='pt')
        grid=inputs['image_grid_thw'].tolist();assert len(grid)==1
        input_sha=hashlib.sha256(inputs['pixel_values'].contiguous().numpy().tobytes()).hexdigest()
        inputs={k:v.to('cuda:0') if isinstance(v,torch.Tensor) else v for k,v in inputs.items()}
        feature_cache.clear();torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();t0=time.perf_counter()
        status.update(status='generating',current_image=r['id']);status['generation_calls_started']+=1;dump(RESULTS/'run_status.json',status)
        stop=WallStop(protocol['budget']['max_wall_seconds_each_generation'])
        with torch.inference_mode():
            generated=model.generate(**inputs,max_new_tokens=protocol['generation']['max_new_tokens'],do_sample=False,num_beams=1,use_cache=True,stopping_criteria=StoppingCriteriaList([stop]))
        torch.cuda.synchronize();elapsed=time.perf_counter()-t0
        new_tokens=generated[:,inputs['input_ids'].shape[1]:]
        raw=processor.batch_decode(new_tokens,skip_special_tokens=True,clean_up_tokenization_spaces=False)[0]
        assert len(feature_cache)==1,('Unexpected visual forwards',len(feature_cache))
        t,h,w=map(int,grid[0]);feat=feature_cache[0]
        assert feat.ndim==2 and feat.shape[0]==t*h*w
        ordered=ordered_grid(feat,t,h,w,merge).numpy()
        if not np.isfinite(ordered).all():raise RuntimeError('Nonfinite teacher spatial features')
        fpath=RESULTS/(r['id']+'_spatial_features.npz')
        np.savez_compressed(fpath,features_thwc=ordered,image_grid_thw=np.array(grid,dtype=np.int64),original_wh=np.array([width,height]),spatial_merge_size=np.array(merge))
        parsed=None;parse_error=None;valid=[];invalid=[]
        try:
            stripped=raw.strip()
            if stripped.startswith('```'):stripped=re.sub(r'^```(?:json)?\s*|\s*```$','',stripped).strip()
            parsed=json.loads(stripped)
            if not isinstance(parsed,list):raise ValueError('Top-level output is not an array')
            for b in parsed:
                a=np.asarray(b,dtype=float)
                if a.shape!=(4,) or not np.isfinite(a).all() or np.any(a<0) or np.any(a>1000) or a[0]>=a[2] or a[1]>=a[3]:invalid.append(b)
                else:valid.append([float(a[0]*width/1000),float(a[1]*height/1000),float(a[2]*width/1000),float(a[3]*height/1000)])
        except Exception as e:parse_error=repr(e)
        row={'id':r['id'],'filename':Path(r['path']).name,'image_sha256':r['sha256'],'raw_output':raw,'parse_error':parse_error,'invalid_boxes':invalid,'valid_boxes_original_xyxy':valid,'generation_seconds':elapsed,'generated_tokens':int(new_tokens.shape[1]),'wall_stop_hit':stop.hit,'token_cap_hit':int(new_tokens.shape[1])>=protocol['generation']['max_new_tokens'],'peak_allocated_MiB':torch.cuda.max_memory_allocated()/2**20,'peak_reserved_MiB':torch.cuda.max_memory_reserved()/2**20,'process_RSS_MiB':psutil.Process().memory_info().rss/2**20,'gpu_after':gpu_snapshot(),'image_grid_thw':grid,'feature_shape_thwc':list(ordered.shape),'feature_dtype':str(ordered.dtype),'feature_finite':True,'feature_sha256':sha(fpath),'pixel_values_sha256':input_sha,'original_size_wh':[width,height],'resized_size_wh':[w*visual.config.patch_size,h*visual.config.patch_size],'feature_layer':'model.visual.blocks[-1] output, before merger/language fusion','feature_layout':'inverse spatial-merge block ordering, actual Transformers rot_pos_emb layout checked; not a causal explanation'}
        dump(RESULTS/(r['id']+'_result.json'),row);outputs.append(row);status['generation_calls_completed']+=1
        status.update(status='image_completed',outputs=outputs);dump(RESULTS/'run_status.json',status)
        print(json.dumps({'event':'image_completed','filename':row['filename'],'seconds':elapsed,'tokens':row['generated_tokens'],'boxes':len(valid),'feature_shape':row['feature_shape_thwc']}),flush=True)
        del inputs,generated,new_tokens,feat,ordered;feature_cache.clear();torch.cuda.empty_cache()
    handle.remove()
    status.update(status='two_image_smoke_complete',elapsed_seconds=time.perf_counter()-START,gpu_final=gpu_snapshot(),two_images_only=True,teacher_localization_qualified=False,student_training_started=False)
    dump(RESULTS/'run_status.json',status);dump(RESULTS/'smoke_result.json',status)
except Exception as e:
    status.update(status='failed',error=repr(e),traceback=traceback.format_exc(),elapsed_seconds=time.perf_counter()-START,gpu_at_failure=gpu_snapshot())
    dump(RESULTS/'run_status.json',status);dump(RESULTS/('failure_'+str(int(time.time()))+'.json'),status)
    traceback.print_exc();sys.exit(1)
