from runtime import *

def main():
    rows=[]
    for rec in read(ROOT/'data/checkpoints.json')['records']:
        assert sha(rec['path'])==rec['file_sha256']
        ck=torch.load(rec['path'],map_location='cpu',weights_only=False)
        assert ck['step']==1200 and ck['fold']==rec['fold'] and len(ck['adapter'])==144
        assert state_sha(ck['adapter'])==rec['adapter_state_sha256']
        assert all(torch.isfinite(v).all() for v in ck['adapter'].values())
        states=ck['optimizer']['state'];assert len(states)==144
        assert all(int(v['step'])==1200 and all(not torch.is_tensor(t) or torch.isfinite(t).all() for t in v.values()) for v in states.values())
        assert all(k in ck for k in ['scaler','rng','frozen_state_sha256','initial_adapter_sha256','order_sha256','protocol_sha256'])
        rows.append({'arm':rec['arm'],'checkpoint_sha256':rec['file_sha256'],'adapter_sha256':rec['adapter_state_sha256'],
                     'adapter_keys':144,'optimizer_states':144,'optimizer_step':1200,'finite':True,
                     'all_state_present':True,'restored_for_training':False})
        del ck
    tasks=read(ROOT/'data/tasks.json')['records'];candidates=read(ROOT/'data/candidates.json')['records']
    assert len({t['task_id'] for t in tasks})==len(tasks)==P['counts']['unique_new_generation_tasks']
    assert len(candidates)==138 and len(read(ROOT/'data/baseline.json')['records'])==138
    assert sum(len(t['candidate_ids']) for t in tasks)==len(candidates)*3
    assert all('boxes' not in t and 'ground_truth' not in t for t in tasks)
    for t in tasks:
        assert len(t['views'])==2 and all(sha(v['path'])==v['sha256'] for v in t['views'])
    result={'state':'PASS','time':utc(),'protocol_sha256':sha(ROOT/'protocol.json'),
            'checkpoints':rows,'tasks':len(tasks),'candidate_boxes':len(candidates),
            'zero_new_training_updates':True,'model_forwards':0,'generations':0,'cuda_initialized':torch.cuda.is_initialized()}
    assert not result['cuda_initialized']
    put(ROOT/'data/cpu_contract.json',result)
    print(json.dumps({'state':'PASS','checkpoints':3,'tasks':len(tasks),'cuda_initialized':False}),flush=True)

if __name__=='__main__':main()
