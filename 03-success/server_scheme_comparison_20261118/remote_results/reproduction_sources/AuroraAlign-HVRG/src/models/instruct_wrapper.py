"""Local frozen Instruct inference with recorded identity and per-sequence costs."""
from __future__ import annotations
import hashlib,json,time
from pathlib import Path
from typing import Optional
import torch
from hvrg_utils.common import P,load_config

class InstructWrapper:
    _instance=None
    def __init__(self,use_4bit=True):
        import transformers
        from transformers import AutoProcessor,Qwen3VLForConditionalGeneration,BitsAndBytesConfig
        self.cfg=load_config('qwen_instruct');self.gen_cfg=self.cfg['generation'];self.model_id=str(P()['qwen_instruct'])
        kwargs=dict(local_files_only=True,trust_remote_code=True,device_map='auto')
        if use_4bit:kwargs['quantization_config']=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_compute_dtype=torch.float16,bnb_4bit_use_double_quant=True)
        else:kwargs['torch_dtype']=torch.float16
        self.model=Qwen3VLForConditionalGeneration.from_pretrained(self.model_id,**kwargs).eval()
        for prm in self.model.parameters():prm.requires_grad = False
        self.processor=AutoProcessor.from_pretrained(self.model_id,local_files_only=True,trust_remote_code=True)
        self.processor.tokenizer.padding_side='left'
        files=['config.json','generation_config.json','preprocessor_config.json','processor_config.json','tokenizer_config.json','model.safetensors.index.json']
        hashes={name:hashlib.sha256((Path(self.model_id)/name).read_bytes()).hexdigest() for name in files if (Path(self.model_id)/name).exists()}
        self.identity=dict(local_path=self.model_id,configuration_sha256=hashes,transformers=transformers.__version__,torch=torch.__version__,processor_class=type(self.processor).__name__,quantization='nf4-double-fp16' if use_4bit else 'fp16',weight_revision='local checkpoint; no verified upstream commit',weight_files={x.name:dict(bytes=x.stat().st_size,mtime_ns=x.stat().st_mtime_ns) for x in Path(self.model_id).glob('*.safetensors')})
        self.identity['weight_revision']=self.cfg['model'].get('revision',self.identity['weight_revision'])
        self.identity['weight_sha256']=self.cfg['model'].get('weight_sha256',{})
    @classmethod
    def get(cls,use_4bit=True):
        if cls._instance is None:cls._instance=cls(use_4bit)
        return cls._instance
    @torch.no_grad()
    def generate_many(self,items,max_new_tokens=None):
        if not items:return []
        msgs=[[dict(role='user',content=[dict(type='image',image=im) for im in images]+[dict(type='text',text=prompt)])] for images,prompt in items]
        inputs=self.processor.apply_chat_template(msgs,tokenize=True,add_generation_prompt=True,return_dict=True,return_tensors='pt',padding=True)
        inputs={k:v.to(self.model.device) if hasattr(v,'to') else v for k,v in inputs.items()}
        limit=int(max_new_tokens or self.gen_cfg['max_new_tokens'])
        if torch.cuda.is_available():torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
        t0=time.perf_counter()
        out=self.model.generate(**inputs,max_new_tokens=limit,do_sample=False,repetition_penalty=float(self.gen_cfg.get('repetition_penalty',1)))
        if torch.cuda.is_available():torch.cuda.synchronize()
        seconds=time.perf_counter()-t0;gen=out[:,inputs['input_ids'].shape[1]:]
        texts=self.processor.batch_decode(gen,skip_special_tokens=True)
        eos=self.model.generation_config.eos_token_id
        eos=set(eos if isinstance(eos,list) else [eos]);rows=[]
        for j,text in enumerate(texts):
            tokens=gen[j].tolist();end=next((k+1 for k,t in enumerate(tokens) if t in eos),len(tokens))
            rows.append(dict(text=text.strip(),seconds=seconds/len(items),batch_wall_seconds=seconds,batch_size=len(items),input_tokens=int(inputs['attention_mask'][j].sum()),output_tokens=end,finish_reason='eos' if end and tokens[end-1] in eos else 'length',max_new_tokens=limit,peak_memory_gb=torch.cuda.max_memory_allocated()/1e9 if torch.cuda.is_available() else 0))
        return rows
    def generate(self,images,prompt,max_new_tokens=None):return self.generate_many([(images,prompt)],max_new_tokens)[0]
