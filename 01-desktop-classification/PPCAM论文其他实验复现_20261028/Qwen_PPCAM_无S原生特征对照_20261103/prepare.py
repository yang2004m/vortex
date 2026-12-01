"""One-time CPU data binding; no copied features, generated images or GPU work."""
from common import *
import numpy as np
PREVIOUS=ROOT.parent/'Qwen_PPCAM_真实弱监督双初始化对照_20261103'
def main():
    assert not (ROOT/'checks/preparation.json').exists(),'Already prepared; no overwrite'
    c=read(ROOT/'config.json');source=read(PREVIOUS/'data/source.json');real=read(PREVIOUS/'data/real.json')
    src=[r for r in source['rows'] if r['split']=='train'];rr=[r for r in real['rows'] if r['split']=='train'];assert len(src)==1536 and len(rr)==415
    assert max(len(r['boxes']) for r in source['rows'])==1,'Existing target assignment is explicitly single-synthetic-target; no silent truncation'
    assert all(r['label']==int(bool(r['boxes'])) for r in source['rows'])
    dates={s:{r['date'] for r in real['rows'] if r['split']==s} for s in ['train','validation','test_unboxed']}
    assert not (dates['train']&dates['validation'] or dates['train']&dates['test_unboxed'] or dates['validation']&dates['test_unboxed'])
    assert not dates['train']&{r['date'] for r in real['known_box_development']}
    training={'source':src,'real':[{k:r[k] for k in ['id','image','image_sha256','date','split','label']} for r in rr]}
    assert all('boxes' not in r for r in training['real'])
    write(ROOT/'data/source.json',source);write(ROOT/'data/real.json',real);write(ROOT/'data/training.json',training)
    for f in ['input_binding.json','real_feature_binding.json']:write(ROOT/'data'/f,read(PREVIOUS/'data'/f))
    srng=np.random.default_rng(c['sampling_seed']);rrng=np.random.default_rng(c['sampling_seed']+1);replayrng=np.random.default_rng(c['sampling_seed']+2)
    plan=[]
    for e in range(1,c['source_epochs']+1):
        order=srng.permutation(len(src)).tolist()
        for k in range(0,len(order),c['source_batch']):plan.append({'phase':'source','epoch':e,'source_indices':order[k:k+c['source_batch']]})
    assert len(plan)==c['source_updates'];pool=[]
    for e in range(1,c['real_epochs']+1):
        order=rrng.permutation(len(rr)).tolist()
        for k in range(0,len(order),c['real_batch']):
            while len(pool)<c['replay_batch']:pool.extend(replayrng.permutation(len(src)).tolist())
            si=pool[:c['replay_batch']];pool=pool[c['replay_batch']:]
            plan.append({'phase':'real','epoch':e,'real_indices':order[k:k+c['real_batch']],'source_indices':si})
    assert len(plan)==c['source_updates']+c['real_updates'];write(ROOT/'data/schedule.json',plan)
    files=['source.json','real.json','training.json','input_binding.json','real_feature_binding.json','schedule.json']
    write(ROOT/'checks/preparation.json',{'status':'PREPARED','utc':utc(),'owned_data_sha256':{f:sha(ROOT/'data'/f) for f in files},
        'doc001_sha256_before':sha(ROOT.parent/'001.md'),'old_source_manifest_sha256':sha(PREVIOUS/'data/source.json'),'old_real_manifest_sha256':sha(PREVIOUS/'data/real.json'),
        'reuse_features':True,'no_new_encoder_forwards':True,'source_count':len(src),'real_train_count':len(rr),'date_split_disjoint':True,'physical_event_independence_certified':False,
        'source_parent_counts':{s:len({r['parent_group_id'] for r in source['rows'] if r['split']==s}) for s in ['train','validation','test']},
        'synthetic_targets':'Original design boxes supervise detector; existing local masks supervise auxiliary P only. No S and no P-derived hard candidate filtering.',
        'real_supervision':'Image labels only; incomplete known boxes reserved for post-training diagnostic, no conventional localization F1.',
        'new_model_forwards':0,'new_updates':0,'manual_GPU_launch_required':True})
    print('DATA PREPARED: 2440 updates per arm, manual GPU entry only',flush=True)
if __name__=='__main__':main()
