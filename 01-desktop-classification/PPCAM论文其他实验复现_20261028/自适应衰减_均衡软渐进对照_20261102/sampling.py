"""Equal-exposure weighted permutations: curriculum changes order, never pool membership."""
import math
import numpy as np
from collections import Counter

def make_plans(rows,c):
    train=[r for r in rows if r['split']=='train'];n=len(train);batch=c['batch_size']
    assert n==1536 and n%batch==0 and sorted({r['difficulty'] for r in train})==[0,1,2]
    assert c['updates']==900 and batch==16
    per_pass=n//batch;plans={}
    for policy in c['policies']:
        rng=np.random.default_rng(c['sampling_seed']);entries=[];pass_index=0
        while len(entries)<c['updates']:
            start=len(entries)
            strength=c['curriculum_initial_strength']*max(0.,1-start/c['curriculum_uniform_after_updates']) if policy=='soft_curriculum' else 0.
            weights=np.exp(strength*(1-np.array([r['difficulty'] for r in train],dtype=float)))
            # Shared exponential-race keys make all uniform passes exactly paired.
            keys=-np.log(np.maximum(rng.random(n),np.finfo(float).tiny))/weights
            order=np.argsort(keys,kind='stable');ids=[train[int(i)]['id'] for i in order]
            assert len(set(ids))==n
            for offset in range(0,n,batch):
                if len(entries)==c['updates']:break
                entries.append({'update':len(entries)+1,'stage':len(entries)//300,'pass_index':pass_index,
                    'strength':float(strength),'pool_images':n,'row_ids':ids[offset:offset+batch]})
            pass_index+=1
        plans[policy]=entries
    exposure={p:Counter(i for e in plan for i in e['row_ids']) for p,plan in plans.items()}
    assert exposure['uniform']==exposure['soft_curriculum'],'Total exposure must match per image'
    assert set(exposure['uniform'].values())=={9,10} and len(exposure['uniform'])==n
    for policy,plan in plans.items():
        for pass_index in range(9):
            ids=[i for e in plan if e['pass_index']==pass_index for i in e['row_ids']]
            assert len(ids)==n and len(set(ids))==n
    assert any(a['row_ids']!=b['row_ids'] for a,b in zip(plans['uniform'],plans['soft_curriculum']))
    suffix=0
    for a,b in zip(reversed(plans['uniform']),reversed(plans['soft_curriculum'])):
        if a['row_ids']!=b['row_ids']:break
        suffix+=1
    report={'all1536training_images_eligible_at_start_of_every_pass':True,'passes_complete':9,'partial_final_pass_images':576,
        'min_draws_per_image':9,'max_draws_per_image':10,'per_image_total_exposure_exactly_equal':True,
        'common_suffix_batches':suffix,'shuffle':'weighted permutation without replacement within each pass',
        'initial_soft_max_to_min_weight_ratio':math.exp(2*c['curriculum_initial_strength']),
        'all_weights_positive':True,'stage_labels_are_reporting_windows_only':True,
        'new_forwards':0,'new_optimization':0}
    return plans,report
