"""32 prespecified configurations; no result-dependent extension or tuning."""
from copy import deepcopy
BASE=dict(arch='residual_psam',rank=128,blocks=2,heads=4,channels=2560,mask_weight=.2,
 source_class_weight=.5,real_class_weight=1.,presence_weight=.5,replay_weight=1.,
 source_epochs=20,real_epochs=100,source_batch=16,real_batch=8,replay_batch=8,
 source_lr=1e-4,real_lr=3e-5,weight_decay=1e-4,lr_floor=.1,scheduler='cosine',
 spatial=True,channel=True,attention_prior=True,full_bypass=True,local=True,
 regression_radius=1,bounded_offsets=False,giou_weight=1.,box_weight=1.,
 objectness_weight=1.,objectness_loss='focal',mask_target='curve',stage='adapt',
 gradient_clip=1.,sampling_seed=126,max_detections=1,threshold=.3)
def configurations():
    rows=[]
    def add(key,title,category='mechanism',**kw):rows.append(dict(id=key,title=title,category=category,config={**deepcopy(BASE),**kw}))
    add('B11','完整B：PSAM＋曲线掩膜＋真实presence＋回放','core')
    add('B00','直接定位头：无PSAM、无掩膜','core',arch='direct',mask_weight=0.)
    add('B10','有PSAM、无掩膜','core',mask_weight=0.)
    add('B01','无PSAM、有曲线掩膜','core',arch='direct')
    add('P0','完整B去真实presence','core',presence_weight=0.)
    add('R0','完整B去真实阶段合成回放','core',replay_weight=0.)
    add('MLP','用容量接近的残差MLP替换PPBlock',arch='mlp')
    add('SPATIAL','PSAM仅空间更新',channel=False)
    add('CHANNEL','PSAM仅通道更新',spatial=False)
    add('PRIOR0','关闭辅助P的耦合注意力先验',attention_prior=False)
    add('BYPASS0','去完整F旁路；保留零初始化修正',full_bypass=False)
    add('CLASS0','关闭独立图像分类损失',source_class_weight=0.,real_class_weight=0.)
    add('BOXMASK','辅助P由曲线掩膜改为生成框掩膜',mask_target='box')
    add('LOCAL0','关闭局部深度卷积模块',local=False)
    add('SOURCE_ONLY','只训练合成20轮，直接真实出图','transfer',real_epochs=0)
    add('PRETRAIN0','无独立合成预训练，真实阶段保留回放','transfer',source_epochs=0)
    add('SOURCE_CONTINUE','source20后同5100步继续合成训练','transfer',stage='source_continue')
    add('REG_CENTER','框回归只监督中心格','geometry',regression_radius=0)
    add('OFFSET_BOUND','框中心偏移改为半格tanh约束','geometry',bounded_offsets=True)
    add('GIOU0','框损失仅SmoothL1','geometry',giou_weight=0.)
    add('OBJ_BCE','中心图以BCE替换focal','geometry',objectness_loss='bce')
    add('RANK64','PSAM低秩64','sensitivity',rank=64)
    add('RANK256','PSAM低秩256','sensitivity',rank=256)
    add('MASK005','掩膜损失权重0.05','sensitivity',mask_weight=.05)
    add('MASK080','掩膜损失权重0.8','sensitivity',mask_weight=.8)
    add('REPLAY025','回放损失权重0.25（批量不变）','sensitivity',replay_weight=.25)
    add('LR1E4','真实阶段初始学习率1e-4','sensitivity',real_lr=1e-4)
    add('CONSTANT_LR','两阶段恒定学习率','optimization',scheduler='constant')
    add('SOURCE40','合成阶段40轮','optimization',source_epochs=40)
    add('REAL200','真实阶段200轮','optimization',real_epochs=200)
    add('BOXLOSS0','诊断：去框损失，框头不受坐标监督','diagnostic',box_weight=0.)
    add('OBJLOSS0','诊断：去合成objectness损失','diagnostic',objectness_weight=0.)
    assert len(rows)==32 and len({r['id'] for r in rows})==32
    return rows
def plan(suite='overnight',seeds=(26,27,28)):
    rows=configurations();core=[r for r in rows if r['category']=='core'];other=[r for r in rows if r['category']!='core']
    pairs=[(r,seeds[0]) for r in core]
    pairs += [(r,s) for s in seeds[1:] for r in core]
    pairs += [(r,seeds[0]) for r in other]
    if suite=='full':pairs += [(r,s) for s in seeds[1:] for r in other]
    if suite=='core':pairs=[(r,s) for s in seeds for r in core]
    return [dict(**r,seed=s,job=f"{r['id']}_seed{s}") for r,s in pairs]
if __name__=='__main__':
    import json
    print(json.dumps(plan(),ensure_ascii=False,indent=2))
