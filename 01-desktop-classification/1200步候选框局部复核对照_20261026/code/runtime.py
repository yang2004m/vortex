from shared import *
import random, sys

P = read(ROOT/'protocol.json')
os.environ.update(HF_HOME=str(ROOT/'cache/hf'), TORCH_HOME=str(ROOT/'cache/torch'),
                  XDG_CACHE_HOME=str(ROOT/'cache'), TEMP=str(ROOT/'tmp'), TMP=str(ROOT/'tmp'),
                  HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_HUB_DISABLE_XET='1',
                  TOKENIZERS_PARALLELISM='false', CUBLAS_WORKSPACE_CONFIG=':4096:8',
                  PYTHONDONTWRITEBYTECODE='1')
sys.path.insert(0, P['peft_dependency_root'])
import torch
import numpy as np

def tensor_sha(t):
    t=t.detach().cpu().contiguous()
    h=hashlib.sha256()
    h.update(str(t.dtype).encode()); h.update(str(tuple(t.shape)).encode())
    h.update(t.view(torch.uint8).numpy().tobytes())
    return h.hexdigest()

def state_sha(state):
    h=hashlib.sha256()
    for k in sorted(state):h.update(k.encode()); h.update(tensor_sha(state[k]).encode())
    return h.hexdigest()

def adapter_state(model):
    return {n:p.detach().cpu().clone() for n,p in model.named_parameters() if '.lora_' in n}

def frozen_digest(model):
    return state_sha({n:v for n,v in model.state_dict().items() if '.lora_' not in n})

def load_adapter(model, rec):
    assert sha(rec['path'])==rec['file_sha256']
    ck=torch.load(rec['path'],map_location='cpu',weights_only=False)
    assert ck['step']==1200 and state_sha(ck['adapter'])==rec['adapter_state_sha256']
    params={n:p for n,p in model.named_parameters() if '.lora_' in n}
    assert set(params)==set(ck['adapter']) and len(params)==144
    with torch.no_grad():
        for n,p in params.items():
            assert p.shape==ck['adapter'][n].shape and p.dtype==ck['adapter'][n].dtype
            p.copy_(ck['adapter'][n].to(p.device))
    del ck
    model.requires_grad_(False);model.zero_grad(set_to_none=True);model.eval()
    assert state_sha(adapter_state(model))==rec['adapter_state_sha256']

def load_model():
    from transformers import AutoProcessor,Qwen3VLForConditionalGeneration,BitsAndBytesConfig
    from peft import LoraConfig,get_peft_model
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.enable_flash_sdp(False);torch.backends.cuda.enable_mem_efficient_sdp(False);torch.backends.cuda.enable_math_sdp(True)
    random.seed(26);np.random.seed(26);torch.manual_seed(26);torch.cuda.manual_seed_all(26)
    quant=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_compute_dtype=torch.float16,bnb_4bit_use_double_quant=True)
    model=Qwen3VLForConditionalGeneration.from_pretrained(P['model_path'],quantization_config=quant,
        torch_dtype=torch.float16,device_map={'':'cuda:0'},attn_implementation='sdpa',local_files_only=True,trust_remote_code=False)
    model.requires_grad_(False)
    random.seed(26);np.random.seed(26);torch.manual_seed(26);torch.cuda.manual_seed_all(26)
    cfg=LoraConfig(r=P['adapter']['rank'],lora_alpha=P['adapter']['alpha'],lora_dropout=0.0,
                   bias='none',task_type='CAUSAL_LM',target_modules=P['adapter']['target_regex'])
    model=get_peft_model(model,cfg)
    names=[n for n,p in model.named_parameters() if '.lora_' in n]
    assert len(names)==144
    for n,p in model.named_parameters():
        if '.lora_' in n:p.data=p.data.float()
    model.requires_grad_(False);model.eval();model.zero_grad(set_to_none=True)
    model.config.use_cache=True
    proc=AutoProcessor.from_pretrained(P['model_path'],min_pixels=448*448,max_pixels=448*448,
                                       local_files_only=True,trust_remote_code=False)
    proc.image_processor.min_pixels=448*448;proc.image_processor.max_pixels=448*448
    if hasattr(proc.image_processor,'size'):proc.image_processor.size={'shortest_edge':448*448,'longest_edge':448*448}
    return model,proc

def prepare_images(proc, images):
    assert len(images)==2 and all(x.size==(448,448) for x in images)
    messages=[{'role':'user','content':[{'type':'image'},{'type':'image'}, {'type':'text','text':P['verifier_prompt']}]}]
    prefix=proc.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
    inp=proc(text=[prefix],images=images,return_tensors='pt')
    assert inp['image_grid_thw'].tolist()==[[1,28,28],[1,28,28]]
    return inp,{'tensor_sha256':state_sha(inp),'input_tokens':int(inp['input_ids'].shape[1]),
                'grid':inp['image_grid_thw'].tolist(),'prompt_sha256':hashlib.sha256(P['verifier_prompt'].encode()).hexdigest()}

def prepare_task(proc, task):
    from PIL import Image
    images=[]
    for v in task['views']:
        assert sha(v['path'])==v['sha256']
        images.append(Image.open(v['path']).convert('RGB'))
    return prepare_images(proc,images)

def warm(model,proc):
    from PIL import Image,ImageDraw
    before={n:(tensor_sha(v),str(v.dtype)) for n,v in model.state_dict().items() if '.lora_' not in n}
    biases={n:v.detach().cpu().clone() for n,v in model.state_dict().items() if '.lora_' not in n and n.endswith('.bias')}
    im=Image.new('RGB',(448,448),(15,15,15));ImageDraw.Draw(im).rectangle([110,100,320,340],outline=(0,220,255),width=1)
    inp,meta=prepare_images(proc,[im,im])
    inp={k:v.cuda() for k,v in inp.items()}
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.float16):
        out=model(**inp,use_cache=False,logits_to_keep=1,return_dict=True)
    assert torch.isfinite(out.logits).all();del out
    sd=model.state_dict();after={n:(tensor_sha(v),str(v.dtype)) for n,v in sd.items() if '.lora_' not in n}
    changed=[n for n in before if before[n]!=after[n]]
    allowed=set(read(ROOT/'data/runtime_bias_contract.json')['allowed_exact_dtype_transition_keys'])
    for n in changed:
        assert n in allowed and n in biases and before[n][1]=='torch.float16' and after[n][1]=='torch.float32'
        assert torch.equal(biases[n].float(),sd[n].detach().cpu()),n
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.float16):
        out=model(**inp,use_cache=False,logits_to_keep=1,return_dict=True)
    assert torch.isfinite(out.logits).all();del out
    assert after=={n:(tensor_sha(v),str(v.dtype)) for n,v in model.state_dict().items() if '.lora_' not in n}
    assert all(p.grad is None and not p.requires_grad for p in model.parameters())
    del inp,biases,sd;torch.cuda.empty_cache()
    return {'synthetic_forwards':2,'real_preflight_forwards':0,'preflight_generations':0,
            'optimizer_updates':0,'lazy_bias_changed_keys':changed,'bias_values_exact':True,
            'second_forward_frozen_state_stable':True,'input':meta,'frozen_sha256':frozen_digest(model)}
