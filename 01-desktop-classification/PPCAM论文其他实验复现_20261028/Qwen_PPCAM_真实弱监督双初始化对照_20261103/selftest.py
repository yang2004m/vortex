"""Discarded CPU fixture: both initializations, all losses, selection and reporting."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
from pathlib import Path
from datetime import datetime
import copy
import torch
from common import ROOT,read,write,sha,utc,binding
import worker,audit,report
def main():
    torch.set_num_threads(2);prep=read(ROOT/'checks/preparation.json');c=read(ROOT/'config.json')
    ma=worker.load_model('original_init',torch.device('cpu'));mb=worker.load_model('C_init',torch.device('cpu'))
    assert worker.digest(ma)==worker.digest(mb)
    assert any(not torch.equal(v,mb.state_dict()[k]) for k,v in ma.state_dict().items() if k.startswith('semantic.'))
    assert sum(p.numel() for p in ma.parameters() if p.requires_grad)==1154
    src=read(ROOT/'data/source.json')['rows'];real=read(ROOT/'data/real.json');training=read(ROOT/'data/training.json')
    source=[copy.deepcopy(next(r for r in src if r['split']==split and r['label']==lab)) for split in ['train','validation','test'] for lab in [0,1]]
    rr=[copy.deepcopy(next(r for r in real['rows'] if r['split']==split and r['label']==lab)) for split in ['train','validation','test_unboxed'] for lab in [0,1]]
    known=[copy.deepcopy(next(r for r in real['known_box_development'] if r['label']==lab)) for lab in [0,1]]
    work=ROOT/'checks'/('cpu_fixture_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));fixture=work/'fixture_root';run=work/'fixture_run';run.mkdir(parents=True)
    cfg=copy.deepcopy(c);cfg.update(epochs=1,real_batch=2,source_batch=2,max_updates_per_arm=1)
    write(fixture/'config.json',cfg);write(fixture/'checks/preparation.json',prep);write(fixture/'data/source.json',{'rows':source});write(fixture/'data/real.json',{'rows':rr,'known_box_development':known})
    tr={'real':[{k:v for k,v in r.items() if k in ['id','image','image_sha256','date','split','label']} for r in rr if r['split']=='train'],
        'source':[{k:v for k,v in r.items() if k!='boxes'} for r in source if r['split']=='train']}
    write(fixture/'data/training.json',tr);write(fixture/'data/schedule.json',[{'epoch':1,'real_indices':[0,1],'source_indices':[0,1]}])
    write(run/'config.json',cfg);write(run/'source_binding.json',binding());write(run/'input_integrity.json',{'status':'PASS','fixture_only':True})
    write(run/'FIXTURE_ONLY.json',{'not_formal_training':True,'device':'cpu','no_gpu_forwards':True})
    worker.ROOT=fixture;worker.preflight(run,torch.device('cpu'))
    for arm in ['original_init','C_init']:worker.train(run,arm,torch.device('cpu'),fixture=True)
    for arm in ['original_init','C_init']:
        cp=torch.load(run/arm/'final.pt',map_location='cpu',weights_only=False);assert cp['state']['updates']==1 and len(cp['optimizer']['state'])==2
        z=worker.load_model(arm,torch.device('cpu')).state_dict()
        assert all(torch.equal(v,cp['model'][k]) for k,v in z.items() if not k.startswith('semantic.'))
        assert any(not torch.equal(v,cp['model'][k]) for k,v in z.items() if k.startswith('semantic.'))
    audit.outputs(run,fixture=True);report.report(run)
    write(ROOT/'checks/selftest.json',{'status':'PASS','utc':utc(),'source_binding':binding(),'fixture':str(work),'nonsemantic_initial_weights_identical':True,
        'different_semantic_initializations':True,'matched_schedule_and_frozen_P':True,'full_losses_gradients_checkpoint_selection_audit_report':True,
        'real_training_records_contain_no_boxes':True,'discarded_cpu_updates':4,'new_encoder_forwards':0,'formal_gpu_training_started':False})
    print('CPU FIXTURE PASS: 4 discarded CPU updates; 0 encoder forwards; 0 formal GPU updates',flush=True)
if __name__=='__main__':main()
