from pathlib import Path
import os,sys,json,ast,tempfile
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['PYTORCH_NVML_BASED_CUDA_CHECK']='1'
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'code'))
from shared import *
from gates import parent_ready
from evidence_schema import validate

def main():
    p=read(ROOT/'protocol.json');source=Path(p['source_root'])
    for f in (ROOT/'code').glob('*.py'):ast.parse(f.read_text(encoding='utf-8'))
    assert sha(source/'protocol.json')==p['source_protocol_sha256']
    assert sha(source/'binding.json')==p['source_binding_sha256']
    assert sha(ROOT/'review/source_initial.pt')==p['source_initial_sha256']
    for f in ['order.json','tasks.json','train.json','development_labels.json','development_inputs.json','runtime_bias_contract.json']:
        assert sha(ROOT/'data'/f)==sha(source/'data'/f)
    train=read(ROOT/'data/train.json')['records'];dev=read(ROOT/'data/development_labels.json')['records']
    assert len(train)==275 and len(dev)==46
    assert not {d for x in train for d in x['dates']} & {d for x in dev for d in x['dates']}
    assert not {x['sha256'] for x in train}&{x['sha256'] for x in dev}
    for x in train+dev:assert sha(ROOT/x['path'])==x['sha256']
    # Actual installed Qwen + PEFT, no tensors allocated on CPU/GPU: meta only.
    sys.path.insert(0,p['dependency_root'])
    import torch
    from transformers import AutoConfig,Qwen3VLForConditionalGeneration
    from peft import get_peft_model
    from adapter_policy import config,verify,initialize
    torch.set_num_threads(1);assert not torch.cuda.is_initialized()
    configs=AutoConfig.from_pretrained(p['model_path'],local_files_only=True,trust_remote_code=False)
    checks={}
    for arm in p['arms']:
        with torch.device('meta'):
            model=Qwen3VLForConditionalGeneration(configs);model.requires_grad_(False)
            model=get_peft_model(model,config(arm));checks[arm]=verify(model,arm)
        assert all(x.device.type=='meta' for x in model.parameters())
        del model
    assert not torch.cuda.is_initialized()
    source_state=torch.load(ROOT/'review/source_initial.pt',map_location='cpu',weights_only=False)
    assert source_state['step']==0 and not source_state['optimizer']['state']
    assert source_state['protocol_sha256']==p['source_initial_protocol_sha256']
    class NamedCPUParameters:
        def __init__(self,names):self.values=names
        def named_parameters(self):return self.values.items()
        def named_modules(self):return []
    init_checks={}
    for arm in p['arms']:
        values={}
        for n,t in source_state['adapter'].items():
            size=list(t.shape)
            if arm=='Pcap_language':
                import re
                layer=int(re.search(r'\.layers\.(\d+)\.',n).group(1));r=10 if '.q_proj.' in n and layer>=20 else 9
                size[0 if '.lora_A.' in n else 1]=r
            values[n]=torch.nn.Parameter(torch.empty(size,dtype=torch.float32))
        if arm=='P1_merger':
            prefix='base_model.model.model.visual.'
            for branch in ['merger']+[f'deepstack_merger_list.{i}' for i in range(3)]:
                for fc,outdim in [('linear_fc1',4096),('linear_fc2',2560)]:
                    values[prefix+branch+'.'+fc+'.lora_A.default.weight']=torch.nn.Parameter(torch.empty(8,4096))
                    values[prefix+branch+'.'+fc+'.lora_B.default.weight']=torch.nn.Parameter(torch.empty(outdim,8))
        before=torch.get_rng_state().clone();initialize(NamedCPUParameters(values),source_state['adapter'],arm,p['added_adapter_initialization_seed'])
        assert torch.equal(before,torch.get_rng_state()) and not torch.cuda.is_initialized()
        assert all(not bool(torch.count_nonzero(t)) for n,t in values.items() if '.lora_B.' in n)
        init_checks[arm]={'rank8_shared_exact':True,'all_B_zero':True,'CPU_RNG_unchanged':True}
        del values
    # CPU-only processor contract, all367 original B inputs, repeated for each new arm.
    from runtime import processor,prepare_task,rng_state,equal_tree
    from run import global_example
    proc=processor();tasks=read(ROOT/'data/tasks.json')['tasks'];records={x['id']:x for x in train}
    refs=read(ROOT/'data/input_manifest.json');total=0
    for arm in p['arms']:
        reference={x['task_id']:x for x in refs['arms'][arm]}
        for task in tasks:
            got=prepare_task(proc,task,records,arm)['metadata']
            assert got=={k:v for k,v in reference[task['task_id']].items() if k not in ['task_id','image_id','kind']}
            total+=1
        for r in refs['development']:
            if r['arm']!=arm:continue
            im=next(x for x in dev if x['id']==r['id'])
            for supervised,key in [(True,'loss'),(False,'generation')]:
                assert global_example(proc,im,supervised,arm)['metadata']==r[key];total+=1
    assert total==734 and not torch.cuda.is_initialized()
    # Required negative fixtures for the launch gate: a missing/nonzero receipt never passes.
    with tempfile.TemporaryDirectory(dir=ROOT/'tmp') as folder:
        parent=Path(folder);(parent/'review').mkdir();assert not parent_ready(parent)['ready']
        receipts={'worker_exit.json':{'worker_launcher_exit_code':0},'audit_exit.json':{'exit_code':0},
                  'supervisor_exit.json':{'exit_code':0},'train_wrapper_exit.json':{'exit_code':0},
                  'integrity_audit.json':{'state':'PASS'},'technical_visual_acceptance.json':{'state':'PASS'},
                  'completion_receipt.json':{'state':'PASS'}}
        for name,value in receipts.items():dump(parent/'review'/name,value,new=True)
        assert parent_ready(parent)['ready']
        for name,value in receipts.items():
            bad={'state':'PENDING'} if 'state' in value else {next(iter(value)):1}
            dump(parent/'review'/name,bad);assert not parent_ready(parent)['ready'];dump(parent/'review'/name,value)
    result={'state':'PASS','time':utc(),'meta_policy':checks,'initialization_cpu_checks':init_checks,'input_contracts_checked':total,
       'unique_original_inputs':367,'source_images_SHA_verified':321,'launch_gate_negative_fixtures':8,
       'cuda_initialized':False,'new_GPU_forwards':0,'new_optimizer_updates':0,'new_generations':0,
       'evidence_training_labels':'PENDING_NOT_USED','GPU_preflight':'NOT_YET_PERFORMED'}
    dump(ROOT/'review/cpu_checks.json',result,new=True)
    print(json.dumps({k:v for k,v in result.items() if k!='meta_policy'},ensure_ascii=False))
if __name__=='__main__':main()
