"""Check actual installed Qwen3-VL + PEFT module routing on meta tensors only."""
from pathlib import Path
import sys,json,datetime,os
# This read-only architecture probe must not see the GPU used by B training.
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['PYTORCH_NVML_BASED_CUDA_CHECK']='1'
ROOT=Path(__file__).resolve().parent
CURRENT=Path('D:/classification/MD知识单组B1200步实验_20261026')
protocol=json.loads((CURRENT/'protocol.json').read_text(encoding='utf-8'))
sys.path.insert(0,protocol['dependency_root'])
import torch,peft,transformers
from transformers import AutoConfig,Qwen3VLForConditionalGeneration
from peft import get_peft_model
from adapter_policy import lora_config,verify_trainable_policy

torch.set_num_threads(1)
assert not torch.cuda.is_initialized()
config=AutoConfig.from_pretrained(protocol['model_path'],local_files_only=True,trust_remote_code=False)
with torch.device('meta'):
    model=Qwen3VLForConditionalGeneration(config)
    model.requires_grad_(False)
    model=get_peft_model(model,lora_config())
result=verify_trainable_policy(model)
assert all(p.device.type=='meta' for p in model.parameters())
assert not torch.cuda.is_initialized()
result.update(state='META_MODULE_ROUTING_PASS_ONLY',time=datetime.datetime.now(datetime.timezone.utc).isoformat(),
    transformers_version=transformers.__version__,peft_version=peft.__version__,
    instantiated_actual_Qwen3VL_class=True,all_parameters_meta=True,cuda_initialized=False,CUDA_devices_hidden=True,
    GPU_forwards=0,CPU_forwards=0,optimizer_updates=0,generations=0,
    GPU_quantized_injection_backward_memory_and_restore_validation='NOT_PERFORMED',
    improvement_evidence='NONE: proposed experiment only')
(ROOT/'meta_policy_check.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({k:v for k,v in result.items() if k!='trainable_names'}))
