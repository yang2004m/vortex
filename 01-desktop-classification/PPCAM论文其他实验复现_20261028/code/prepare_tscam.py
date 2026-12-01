"""Prepare pinned pure-spatial TS-CAM, not the local PPCAM-named directory."""
from pathlib import Path
import json
import shutil

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'TSCAM'


def main():
    assert not (RUN/'review/freeze.json').exists()
    for n in ['code','data','review','logs','results','source_snapshot']:(RUN/n).mkdir(parents=True,exist_ok=True)
    cam=ROOT/'CAM'
    for n in ['train_5475.csv','validation_edited603.csv','original_5475_manifest.csv','localization_inputs.csv','paired_batches.npy']:
        dst=RUN/'data'/n
        if dst.exists():assert dst.read_bytes()==(cam/'data'/n).read_bytes()
        else:shutil.copyfile(cam/'data'/n,dst)
    for n in ['common.py','status.py','sample_order.py','supervise.py','audit_results.py','train_ppcam.py']:
        s=(cam/'code'/n).read_text(encoding='utf-8-sig')
        if n=='train_ppcam.py':s=s.replace('FORMAL_TRAINING_STARTED CAM','FORMAL_TRAINING_STARTED TSCAM').replace('"method": "CAM_ResNet18_GAP"','"method": "TSCAM_author_DeiT_small"')
        if n=='audit_results.py':
            s=s.replace('{"CAM"}','{"TSCAM"}').replace('arrays[name].shape == (7,7)','arrays[name].shape == (14,14)')
            s=s.replace('# CAM复现实验结果','# TS-CAM复现实验结果').replace('39张历史定位图片保留CAM热图','39张历史定位图片保留TS-CAM热图')
        p=RUN/'code'/n
        if p.exists() and p.read_text(encoding='utf-8')!=s:raise RuntimeError('Preserve prepared code before replacement')
        p.write_text(s,encoding='utf-8')
    for n in ['deit.py','vision_transformer.py']:
        src=ROOT/'source_snapshot/TSCAM/lib/models'/n
        raw=RUN/'source_snapshot'/n;vendor=RUN/'code/vendor/tscam'/n
        vendor.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src,raw);shutil.copyfile(src,vendor)
    for p in [RUN/'code/vendor/__init__.py',RUN/'code/vendor/tscam/__init__.py']:p.write_text('',encoding='utf-8')
    s=(ROOT/'BCAM/code/gpu_preflight.py').read_text(encoding='utf-8')
    s=s.replace("PREVIOUS=ROOT.parent/'CAM'","PREVIOUS=ROOT.parent/'BCAM'")
    s=s.replace('CAM technical delivery','BCAM technical delivery').replace('BCAM GPU work','TSCAM GPU work')
    s=s.replace("(8,1,28,28)","(8,1,14,14)")
    (RUN/'code/gpu_preflight.py').write_text(s,encoding='utf-8')
    p=json.loads((cam/'protocol.json').read_text(encoding='utf-8'))
    for k in ['missing_original_source','reconstruction_reference','framework_source']:p.pop(k,None)
    p.update(frozen_at=None,method='TSCAM_author_DeiT_small',
       model_source='Author vasgaowei/TS-CAM commit25aece441978a40c22662b27ca3bf03c188a4249, deit.py+vision_transformer.py, unmodified runtime copies',
       native_model={'backbone':'DeiT-small','embedding':384,'depth':12,'heads':6,'patch':16,'input':[3,224,224],'pure_spatial':True},
       pretrained=False,fresh_initialization=True,
       changed_from_historical_training='Common seed26/100epochs/batch8/AdamW1e-4/WD.05/cosine/classweightedCE/HFlip+ColorJitter, no ImageNet pretraining; not original CUB/ILSVRC pretrained schedule',
       native_input_difference_from_PPCAM='TSCAM224RGB/DeiTsmall384x12x6 vs PPCAM440gray/custom512x8x8; not a single-variable architecture-only comparison',
       eval={'classification_every_epoch':603,'unaugmented_training_final':5475,'historical_localization_final_and_best_each':39,
             'maps':['TSCAM'],'TSCAM':'sum12layers(mean6heads attention)[CLS,patch] x raw class1 semantic feature map',
             'heatmap_threshold':0.2,'components':'8-connectivity,min_area1','automatic_localization_F1':False,'localization_correctness':'manual_only'},
       preflight_accounting={'actual_updates_discarded':0,'AMP_skips_total':0,'formal_updates_before_launch':0})
    (RUN/'protocol.json').write_text(json.dumps(p,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    (RUN/'README.md').write_text('''# TS-CAM有界复现

直接使用作者vasgaowei/TS-CAM固定commit的纯空间Transformer源码，不使用本地TS-CAM目录中混入的PPCAM通道版本。DeiT-small：224RGB、patch16、384维、12层6头，3×3类别卷积＋GAP。最终读出为逐层、逐头注意力与类别语义图相乘，保留原始有符号数组，固定class1，不用GT选通道。

相同5475训练／603验证清单、原PPCAM准确68400批次身份顺序；不改图／标签，不重抽。提前固定seed26新随机初态、无ImageNet预训练，100轮／batch8／AdamW1e-4／WD.05／cosine／类加权CE／HFlip与ColorJitter。它与作者原数据和预训练调度不同，与PPCAM440灰度／512维8层8头也不同；不伪称原论文完全同条件或已重现原Table I数值。

8小时／4GiB／剩余20GiB／最多256AMP跳步，无自动恢复或隐藏重放。每轮保存分类CE／accuracy与logits、完整初态及last／best／final，两状态各39图原始热图／框／原坐标；无定位F1、无自动框正确性。BCAM交付且持久退出全部为0后才允许本组GPU预检与正式训练；当前阶段仅CPU检查。
''',encoding='utf-8')
    print('TSCAM pure-spatial pinned runtime and protocol draft prepared; no GPU work.')


if __name__=='__main__':main()
