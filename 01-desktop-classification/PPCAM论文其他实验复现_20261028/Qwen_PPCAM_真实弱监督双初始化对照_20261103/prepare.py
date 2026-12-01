"""One-time CPU preparation. Reuse signed inputs; never changes source experiments."""
import math,shutil
import numpy as np
from common import *
def main():
    assert not (ROOT/'checks/preparation.json').exists(),'Already prepared'
    c=read(ROOT/'config.json');assert read(CRUN/'supervisor_exit.json')['exit_code']==0
    ca=read(CRUN/'integrity_audit.json');assert ca['status']=='PASS'
    cp={'original_init':PRIOR/'H/real_best.pt','C_init':CRUN/'C_mask/best.pt'}
    assert sha(cp['original_init'])==read(CROOT/'checks/preparation.json')['original_checkpoint_sha256']
    assert sha(cp['C_init'])==ca['outputs']['C_mask\\best.pt'] if 'C_mask\\best.pt' in ca['outputs'] else sha(cp['C_init'])==ca['outputs']['C_mask/best.pt']
    src=read(CROOT/'data/source.json');real=read(OLD/'data/reuse_01/real.json')
    trainreal=[r for r in real['rows'] if r['split']=='train'];train_source=[r for r in src['rows'] if r['split']=='train']
    assert len(trainreal)==415 and len(train_source)==1536
    allgroups={s:{r['date'] for r in real['rows'] if r['split']==s} for s in ['train','validation','test_unboxed']}
    assert not (allgroups['train']&allgroups['validation'] or allgroups['train']&allgroups['test_unboxed'] or allgroups['validation']&allgroups['test_unboxed'])
    assert not allgroups['train']&{r['date'] for r in real['known_box_development']}
    splitsha={s:{r['image_sha256'] for r in real['rows'] if r['split']==s} for s in allgroups}
    assert not (splitsha['train']&splitsha['validation'] or splitsha['train']&splitsha['test_unboxed'])
    train={'real':[{k:r[k] for k in ['id','image','image_sha256','date','split','label']} for r in trainreal],
           'source':[{k:v for k,v in r.items() if k!='boxes'} for r in train_source]}
    assert all('boxes' not in r for rr in train.values() for r in rr)
    sourcebind=read(CROOT/'data/input_binding.json');cache=read(PRIOR/'cache_receipt.json');assert cache['status']=='PASS'
    rb={};ib=dict(sourcebind)
    for r in real['rows']+real['known_box_development']:
        ib[r['image']]=r['image_sha256']
        for view in ([0,1] if r['split']=='train' else [0]):
            p=str(OLD/'cache/real'/f"{r['id']}_v{view}.npy");assert p in cache['bindings'];rb[p]=cache['bindings'][p]
    for p in cp.values():ib[str(p)]=sha(p)
    ext=[CROOT/'data/source.json',CROOT/'checks/preparation.json',CRUN/'integrity_audit.json',CRUN/'supervisor_exit.json',
         OLD/'data/reuse_01/real.json',PRIOR/'cache_receipt.json']
    for p in ext:ib[str(p)]=sha(p)
    write(ROOT/'data/source.json',src);write(ROOT/'data/real.json',real);write(ROOT/'data/training.json',train)
    write(ROOT/'data/input_binding.json',ib);write(ROOT/'data/real_feature_binding.json',rb)
    rng=np.random.default_rng(c['sampling_seed']);srng=np.random.default_rng(c['sampling_seed']+100);pool=[];plan=[]
    for e in range(1,c['epochs']+1):
        order=rng.permutation(len(trainreal)).tolist()
        for st in range(0,len(order),c['real_batch']):
            while len(pool)<c['source_batch']:pool.extend(srng.permutation(len(train_source)).tolist())
            chosen=pool[:c['source_batch']];pool=pool[c['source_batch']:]
            plan.append({'epoch':e,'real_indices':order[st:st+c['real_batch']],'source_indices':chosen})
    assert len(plan)==c['max_updates_per_arm'];write(ROOT/'data/schedule.json',plan)
    owned=['source.json','real.json','training.json','input_binding.json','real_feature_binding.json','schedule.json']
    write(ROOT/'checks/preparation.json',{'status':'PREPARED','utc':utc(),'checkpoints':{k:{'path':str(v),'sha256':sha(v)} for k,v in cp.items()},
        'owned_data_sha256':{p:sha(ROOT/'data'/p) for p in owned},'real_train':415,'real_validation':93,'real_unboxed':77,'known_development_images':142,
        'planned_updates_each':len(plan),'date_split_disjoint':True,'physical_event_independence_certified':False,
        'known_set_prior_use':'existing repeatedly inspected development set, not blind test; includes design-parent relationships',
        'augmentation_provenance':cache['real_view1'],'training_rows_have_no_box_coordinates':True,'no_source_label_repair':True,
        'source_parent_counts':{s:len({r['parent_group_id'] for r in src['rows'] if r['split']==s}) for s in ['train','validation','test']},
        'new_model_forwards':0,'new_updates':0})
    print('PREPARED: 2 initializations; 520 updates each; cached Qwen features only',flush=True)
if __name__=='__main__':main()
