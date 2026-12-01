"""Prepare an explicitly documented, dimension-corrected author CATR adaptation."""
from pathlib import Path
import shutil
import json
import difflib

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'CATR'


def main():
    assert not (RUN/'review/freeze.json').exists()
    for n in ['code','data','review','logs','results','source_snapshot']:(RUN/n).mkdir(parents=True,exist_ok=True)
    cam=ROOT/'CAM'
    for n in ['train_5475.csv','validation_edited603.csv','original_5475_manifest.csv','localization_inputs.csv','paired_batches.npy']:
        p=RUN/'data'/n
        if p.exists():assert p.read_bytes()==(cam/'data'/n).read_bytes()
        else:shutil.copyfile(cam/'data'/n,p)
    for n in ['common.py','status.py','sample_order.py','supervise.py','audit_results.py','train_ppcam.py']:
        s=(ROOT/'BCAM/code'/n).read_text(encoding='utf-8-sig')
        if n=='train_ppcam.py':
            s=s.replace('FORMAL_TRAINING_STARTED BCAM','FORMAL_TRAINING_STARTED CATR')
            s=s.replace('"method": "BCAM_author_ResNet50_stagger"','"method": "CATR_author_cub_dimension_corrected"')
            s=s.replace('loss_parts["loss_ff"]','loss_parts["loss_x"]')
            s=s.replace('train_stagger_objective','train_CATR_objective')
        if n=='audit_results.py':
            s=s.replace('{"BCAM_object_score", "BCAM_background_score", "BCAM_binary_mask"}','{"CATR", "CATR_OCM_map"}')
            s=s.replace('arrays[name].shape == (28,28)','arrays[name].shape == (14,14)')
            s=s.replace('# B-CAM复现实验结果','# CATR复现实验结果')
            s=s.replace('39张历史定位图片保留B-CAM前景／背景得分和原生二值mask','39张历史定位图片保留CATR和学习到的OCM热图')
        p=RUN/'code'/n
        if p.exists() and p.read_text(encoding='utf-8')!=s:raise RuntimeError('Preserve prior prepared code before replacement')
        p.write_text(s,encoding='utf-8')
    diffs=[]
    for n in ['models.py','vision_transformer.py','att_CNN.py']:
        p=ROOT/'source_snapshot/CATR'/n;s=p.read_text(encoding='utf-8-sig');raw=RUN/'source_snapshot'/n;vendor=RUN/'code/vendor/catr'/n
        vendor.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,raw)
        adapted=s
        if n=='models.py':
            adapted=adapted.replace('import ipdb\n','')
            adapted=adapted.replace('from vision_transformer import VisionTransformer, _cfg','from .vision_transformer import VisionTransformer, _cfg')
            adapted=adapted.replace('import att_CNN','from . import att_CNN')
            adapted=adapted.replace('.to(torch.device("cuda"))','')
            adapted=adapted.replace('self.loss_mse(self.pre_map, pre_map_label)','self.loss_mse(self.pre_map, pre_map_label.unsqueeze(1))')
        if vendor.exists() and vendor.read_text(encoding='utf-8')!=adapted:raise RuntimeError('Preserve prior CATR vendor copy')
        vendor.write_text(adapted,encoding='utf-8')
        diffs.append(''.join(difflib.unified_diff(s.splitlines(True),adapted.splitlines(True),fromfile='pinned_author/'+n,tofile='runtime/'+n)))
    for p in [RUN/'code/vendor/__init__.py',RUN/'code/vendor/catr/__init__.py']:p.write_text('',encoding='utf-8')
    (RUN/'review/author_runtime.diff').write_text('\n'.join(diffs),encoding='utf-8')
    s=(ROOT/'BCAM/code/gpu_preflight.py').read_text(encoding='utf-8')
    s=s.replace("PREVIOUS=ROOT.parent/'CAM'","PREVIOUS=ROOT.parent/'TSCAM'")
    s=s.replace('CAM technical delivery','TSCAM technical delivery').replace('BCAM GPU work','CATR GPU work').replace('(8,1,28,28)','(8,1,14,14)')
    (RUN/'code/gpu_preflight.py').write_text(s,encoding='utf-8')
    p=json.loads((ROOT/'TSCAM/protocol.json').read_text(encoding='utf-8'))
    p.update(frozen_at=None,method='CATR_author_cub_dimension_corrected',
       model_source='Author zhiweichen0012/CATR commit9fefc914f35a3ea32a4971423f077f27f0294703 CATR_cub plus declared dimension correction and CPU/runtime compatibility diff',
       native_model={'backbone':'DeiT-small','embedding':384,'depth':12,'heads':6,'patch':16,'input':[3,224,224],
                     'CSM':True,'OCM':True,'OCM_learning_map_layers':'author block0..block8, exactly9','sparse_quantile':.25,'automatic_weighted_losses':4},
       implementation_correction={'original':'MSE([B,1,14,14],[B,14,14]) broadcasts across samples',
                                  'corrected':'MSE([B,1,14,14],[B,1,14,14]) using target.unsqueeze(1)',
                                  'timing':'before any CATR training or evaluation outcome','fixture':'review/MSE_dimension_fixture.json',
                                  'scope':'Preserves per-image source target values and gradient paths; no detach or coefficient/quantile change'},
       changed_from_historical_training='Freshseed26/noImageNet/100epochs/batch8/AdamW1e-4/WD.05/cosine; class-weighted CE for both classification heads; per-image MSE shape correction explicitly disclosed.',
       training_objective='Author CATR get_loss: primary CE + CSM CE + OCM sparse term + OCM per-image alignment, source AutomaticWeightedLoss. Primary CE and complete objective recorded separately.',
       native_input_difference_from_PPCAM='CATR224RGB/DeiTsmall384x12x6 vs PPCAM440gray/custom512x8x8; not a single-variable comparison',
       eval={'classification_every_epoch':603,'unaugmented_training_final':5475,'historical_localization_final_and_best_each':39,
             'maps':['CATR','CATR_OCM_map'],'CATR':'Author inference class1 map: mean-over-layers/sum-over-heads CLS attention x (semantic features + CSM map)',
             'CATR_OCM_map':'author sigmoid learning map, auxiliary category-agnostic diagnostic',
             'heatmap_threshold':0.2,'components':'8-connectivity,min_area1','automatic_localization_F1':False,'localization_correctness':'manual_only'},
       preflight_accounting={'actual_updates_discarded':0,'AMP_skips_total':0,'formal_updates_before_launch':0})
    (RUN/'protocol.json').write_text(json.dumps(p,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    (RUN/'README.md').write_text('''# CATR维度修正适配复现

基于作者CATR_cub固定commit，保留DeiT-small的224RGB／patch16／384维／12层6头、CSM、OCM、0.25分位稀疏规则、block0..block8九层学习图、四项AutomaticWeightedLoss；不退化成单CE。

作者原源不修改。独立运行副本只作包相对导入、删除未用ipdb、去掉loss构造的硬编码cuda放置，以及**MSE目标增加单通道维**。原[B,1,14,14]预测与[B,14,14]目标会跨样本广播为[B,B,14,14]，修为同图[B,1,14,14]，不增加detach、不改目标数值／loss系数。原始行为与修正fixture、最小diff保留；这是明示修复后的适配，不冒称逐字未改的官方运行结果。

固定同5475训练／603验证及PPCAM68400批次身份，不改图／标签。seed26新初态、无ImageNet预训练、100轮／batch8／AdamW1e-4／WD.05／cosine；两个分类CE都使用既定类权重。与作者原数据／预训练和PPCAM440灰度均有差异，不能当作完全公平的单模块因果实验或原Table I数值重现。

每轮主分类CE和完整CATR目标分开保存，原始分类logits、CATR与OCM原始图及原坐标保留；无定位F1／自动框正确性。8h／4GiB／剩余20GiB／最多256AMP跳步，不自动恢复。TSCAM完成技术交付并持久退出后才允许本组GPU预检；当前仅CPU准备。
''',encoding='utf-8')
    print('CATR declared shape-corrected runtime prepared; zero GPU work.')


if __name__=='__main__':main()
