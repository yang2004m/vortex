from copy import deepcopy
from .common import canonical

BASE=dict(arch='residual_psam',rank=128,blocks=2,heads=4,channels=2560,mask_weight=.2,
 source_class_weight=.5,real_class_weight=1.,presence_weight=.5,replay_weight=1.,
 source_epochs=20,real_epochs=100,source_batch=16,real_batch=8,replay_batch=8,
 source_lr=1e-4,real_lr=3e-5,weight_decay=1e-4,lr_floor=.1,scheduler='cosine',
 spatial=True,channel=True,attention_prior=True,full_bypass=True,local=True,
 regression_radius=1,bounded_offsets=False,giou_weight=1.,box_weight=1.,
 objectness_weight=1.,objectness_loss='focal',mask_target='curve',stage='adapt',
 gradient_clip=1.,sampling_seed=126,max_detections=1,threshold=.3,
 align_dim=128,text_dim=1024,temperature=.1,beta_max=.2,attr_weight=.1,ground_weight=.1,
 precision='bf16',validation_batch=16,export_source=True)
SPECS={
 'M0':dict(title='原B11视觉基线',mode='baseline',fusion=False,attribute='none',ground=False,bank='morphology'),
 'M1':dict(title='纯视觉容量/属性监督对照',mode='visual',fusion=True,attribute='region',ground=True,bank='morphology'),
 'M2':dict(title='类别名称文本',mode='text',fusion=True,attribute='region',ground=True,bank='category'),
 'M3':dict(title='形态文本全图对齐',mode='text',fusion=True,attribute='global',ground=False,bank='morphology'),
 'M4':dict(title='形态文本区域对齐与残差修正',mode='text',fusion=True,attribute='region',ground=True,bank='morphology'),
 'M5':dict(title='仅语言辅助训练',mode='text',fusion=False,attribute='region',ground=True,bank='morphology'),
 'M6':dict(title='随机冻结文本原型',mode='random',fusion=True,attribute='region',ground=True,bank='morphology')}
PROFILES={'core':['M0','M1','M4','M6'],'full':list(SPECS)}
def make_jobs(profile='core',seeds=(26,),methods=None):
    methods=methods or PROFILES[profile];assert len(set(methods))==len(methods)
    seeds=list(seeds);assert seeds and len(set(seeds))==len(seeds)
    return [dict(id=f'{method}_seed{seed}',method=method,seed=seed,config={**deepcopy(BASE),**deepcopy(SPECS[method])}) for seed in seeds for method in methods]
def identity(job):return canonical(job)
