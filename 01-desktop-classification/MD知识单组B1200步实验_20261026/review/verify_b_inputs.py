"""CPU checks for the exact B subset; zero model optimization or generation."""
from pathlib import Path
import sys, datetime
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'code'))
from shared import *
from runtime import processor, prepare_task, equal_tree
import torch

def main():
    p=read(ROOT/'protocol.json');old=Path(p['cancelled_ABC_history']['root'])
    assert p['arms']==['B_knowledge'] and p['budget']['real_optimizer_unique_updates']==1200
    assert p['evaluation']['whole_image_generations']==p['evaluation']['loss_forwards']==92
    source=read(old/'protocol.json')
    assert sha(old/'binding.json')==p['preflight_reuse']['binding_sha256']
    assert sha(old/'review/gpu_preflight.json')==p['preflight_reuse']['gpu_preflight_sha256']
    assert all(p[k]==source[k] for k in ['training','input','adapter','runtime_python','dependency_root','model_path','revision'])
    assert sha(ROOT/'code/runtime.py')==sha(old/'code/runtime.py')
    assert sha(ROOT/'data/prompts.json')==sha(old/'data/prompts.json')
    original=read(old/'data/input_manifest.json');refs=read(ROOT/'data/input_manifest.json')
    assert refs['arms']['B_knowledge']==original['arms']['B_knowledge']
    assert refs['development']==[r for r in original['development'] if r['arm']=='B_knowledge']
    proc=processor();tasks=read(ROOT/'data/tasks.json')['tasks']
    records={r['id']:r for r in read(ROOT/'data/train.json')['records']}
    count=0
    for t,ref in zip(tasks,refs['arms']['B_knowledge']):
        e=prepare_task(proc,t,records,'B_knowledge')
        assert e['metadata']=={k:v for k,v in ref.items() if k not in ['task_id','image_id','kind']}
        assert e['metadata']['knowledge_included_once'] and not e['metadata']['auxiliary_present'];count+=1
    labels={r['id']:r for r in read(ROOT/'data/development_labels.json')['records']}
    for r in refs['development']:
        record=labels[r['id']]
        task={'task_id':record['id'],'kind':'global','image_id':record['id'],
              'primary_target':r['loss']['primary_target']}
        for phase,supervised in [('loss',True),('generation',False)]:
            e=prepare_task(proc,task,{record['id']:record},'B_knowledge',supervised)
            assert e['metadata']==r[phase] and e['metadata']['knowledge_included_once'];count+=1
    assert count==367
    ck=torch.load(ROOT/'review/initial_state.pt',map_location='cpu',weights_only=False)
    assert ck['step']==0 and len(ck['adapter'])==144 and not ck['optimizer']['state']
    assert all(v.dtype==torch.float32 and torch.isfinite(v).all() for v in ck['adapter'].values())
    assert ck['protocol_sha256']==p['preflight_reuse']['protocol_sha256']
    assert ck['order_sha256']==sha(ROOT/'data/order.json')
    assert set(ck['rng'])=={'python','numpy','torch','cuda'} and ck['scaler']['scale']==128
    assert not torch.cuda.is_initialized(),'CPU checks unexpectedly initialized CUDA'
    report={'state':'PASS','time':utc(),'verified_B_examples':count,'tasks':275,'development_examples':92,
        'unchanged_B_input_metadata':True,'unchanged_runtime':True,'unchanged_training_settings':True,
        'knowledge_verbatim_every_example':True,'initial_144_keys_optimizer_scaler_RNG_pass':True,
        'GPU_preflight_reused':True,'new_synthetic_optimizer_updates':0,'real_model_forwards':0,
        'optimizer_updates':0,'generation_calls':0,'cuda_initialized':False}
    dump(ROOT/'review/cpu_preflight.json',report,new=True);print(json.dumps(report))

if __name__=='__main__':main()
