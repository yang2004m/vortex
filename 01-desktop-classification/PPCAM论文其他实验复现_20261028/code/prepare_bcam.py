"""Prepare the next method using pinned author code; no CUDA work or training."""
from pathlib import Path
from datetime import datetime
import json
import shutil
import difflib
import hashlib

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'BCAM'


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    assert not (RUN/'review/freeze.json').exists(), 'Do not modify a frozen method'
    for name in ['code','data','review','logs','results','source_snapshot']:(RUN/name).mkdir(parents=True,exist_ok=True)
    template=ROOT/'CAM'
    for name in ['train_5475.csv','validation_edited603.csv','original_5475_manifest.csv','localization_inputs.csv','paired_batches.npy']:
        dst=RUN/'data'/name
        if dst.exists():assert sha(dst)==sha(template/'data'/name)
        else:shutil.copyfile(template/'data'/name,dst)
    for name in ['common.py','status.py','sample_order.py','supervise.py','audit_results.py','train_ppcam.py']:
        s=(template/'code'/name).read_text(encoding='utf-8-sig')
        if name=='train_ppcam.py':
            s=s.replace('from sample_order import PairedBatchSampler','from sample_order import PairedBatchSampler\nfrom model_adapter import loss_from_outputs')
            s=s.replace('FORMAL_TRAINING_STARTED CAM','FORMAL_TRAINING_STARTED BCAM')
            s=s.replace('"method": "CAM_ResNet18_GAP"','"method": "BCAM_author_ResNet50_stagger"')
            s=s.replace('train_ce, train_correct, train_total = 0.0, 0, 0','train_ce, train_objective, train_correct, train_total = 0.0, 0.0, 0, 0')
            s=s.replace('logits = model(x)\n                loss = criterion(logits, y)', 'output_dict = model(x)\n                logits = output_dict["logits"]\n                loss, loss_parts = loss_from_outputs(output_dict, y, weights)\n                classification_ce = loss_parts["loss_ff"]')
            s=s.replace('actual_optimizer_updates=updates, amp_scale=scaler.get_scale(), loss=loss.item())','actual_optimizer_updates=updates, amp_scale=scaler.get_scale(), loss=loss.item(),\n                  classification_CE=classification_ce.item(), loss_components={k:v.item() for k,v in loss_parts.items()})')
            s=s.replace('train_ce += loss.item() * y.numel()', 'train_ce += classification_ce.item() * y.numel()\n            train_objective += loss.item() * y.numel()')
            s=s.replace('"validation_global_weighted_CE", "epoch_seconds"]','"validation_global_weighted_CE", "epoch_seconds", "train_stagger_objective"]')
            s=s.replace('val_metrics["global_class_weighted_CE"], elapsed])','val_metrics["global_class_weighted_CE"], elapsed, train_objective/train_total])')
            s=s.replace('train_CE=train_ce / train_total, train_accuracy=', 'train_CE=train_ce / train_total, train_stagger_objective=train_objective/train_total, train_accuracy=')
        elif name=='audit_results.py':
            s=s.replace('{"CAM"}', '{"BCAM_object_score", "BCAM_background_score", "BCAM_binary_mask"}')
            s=s.replace('arrays[name].shape == (7,7)', 'arrays[name].shape == (28,28)')
            s=s.replace('# CAM复现实验结果','# B-CAM复现实验结果')
            s=s.replace('39张历史定位图片保留CAM热图','39张历史定位图片保留B-CAM前景／背景得分和原生二值mask')
        dst=RUN/'code'/name
        if dst.exists() and dst.read_text(encoding='utf-8')!=s:raise RuntimeError('Preserve prior version before code replacement: '+str(dst))
        dst.write_text(s,encoding='utf-8')
    # Keep author source unchanged, with only an unused missing-import compatibility edit in a runtime copy.
    src=ROOT/'source_snapshot/BCAM/SingleObjectLocalization/wsol'
    for p in src.rglob('*.py'):
        rel=p.relative_to(src);raw=RUN/'source_snapshot/official_wsol'/rel;run=RUN/'code/vendor/wsol'/rel
        raw.parent.mkdir(parents=True,exist_ok=True);run.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(p,raw)
        s=p.read_text(encoding='utf-8-sig')
        if rel.as_posix()=='method/__init__.py':s=s.replace('from .mislabel import mislabel','')
        if run.exists() and run.read_text(encoding='utf-8')!=s:raise RuntimeError('Preserve prior vendor runtime copy')
        run.write_text(s,encoding='utf-8')
    (RUN/'code/vendor/__init__.py').write_text('',encoding='utf-8')
    diff=''.join(difflib.unified_diff((RUN/'source_snapshot/official_wsol/method/__init__.py').read_text(encoding='utf-8').splitlines(True),
                (RUN/'code/vendor/wsol/method/__init__.py').read_text(encoding='utf-8').splitlines(True),fromfile='pinned_author_source',tofile='runtime_compatibility_copy'))
    (RUN/'review/vendor_compatibility.diff').write_text(diff,encoding='utf-8')
    p=json.loads((template/'protocol.json').read_text(encoding='utf-8'))
    p.update(frozen_at=None,method='BCAM_author_ResNet50_stagger',
       model_source='Pinned author zh460045050/BCAM afed76652f0cbab3d49b66197c98ab9edb1e662c SingleObjectLocalization/wsol/resnet.py::ResNetBCAM',
       missing_original_source=None,reconstruction_reference=None,
       framework_source=None,pretrained=False,fresh_initialization=True,
       native_model={'backbone':'ResNet50','large_feature_map':True,'native_map_shape':[28,28],'MEA_heads':60,'classes':2},
       training_objective={'classification':'class-weighted CE on logits','stagger_rates':{'ff':1.0,'fb':0.3,'bf':0.3,'bb':0.2},
          'other_terms':'official multilabel soft-margin targets and detached feature paths unchanged',
          'source_difference':'Author released Train.sh gives all-one rates/defaultM100/pretrained; paper M60 and 1/.3/.3/.2 selected in advance. No search.'},
       changed_from_historical_training='Common seed26/100epochs/batch8/AdamW1e-4/WD.05/cosine; fresh initialization; class-weighted primary CE; no published ImageNet initialization or original20epochSGD schedule.',
       native_input_difference_from_PPCAM='BCAM224RGB vs PPCAM440gray, different backbone and map resolution; not a fully matched causal architecture comparison',
       evaluation_source_difference='Use direct forward per-pixel object/background classifiers as described by paper and return_cam interface. Author inference.py uses gradient-derived generator for CUB; not claimed identical to that wrapper.',
       eval={'classification_every_epoch':603,'unaugmented_training_final':5475,'historical_localization_final_and_best_each':39,
             'maps':['BCAM_object_score','BCAM_background_score','BCAM_binary_mask'],
             'object_score':'raw classifier_A(feature) for fixedclass1, no GT channel selection',
             'background_score':'raw classifier_B(feature) for fixedclass1',
             'binary_mask':'argmax([background_score,object_score]), ties background, no minmax normalization of binary mask',
             'heatmap_threshold':0.2,'components':'8-connectivity,min_area1',
             'automatic_localization_F1':False,'localization_correctness':'manual_only'},
       preflight_accounting={'actual_updates_discarded':0,'AMP_skips_total':0,'formal_updates_before_launch':0})
    (RUN/'protocol.json').write_text(json.dumps(p,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    (RUN/'README.md').write_text('''# B-CAM有界复现

使用作者公开ResNetBCAM源码，双互斥聚合器＋双分类器＋stagger四项损失和detach路径，不使用旧本地lightning替代版。作者原源保持，运行副本仅删除一个作者包中不存在且本方法未用到的mislabel导入，diff保留。

输入224RGB、原生28×28特征、large_feature_map=True，MEA头60；固定源自论文的loss四系数1/.3/.3/.2。作者Train.sh的M100／全1系数与论文不同，这里提前选择并留存，不能看结果切换。

本轮沿用5475训练／603验证原清单和旧PPCAM68400批次身份顺序，不改图与标签。预定seed26新随机初态、无ImageNet预训练；100轮／batch8／AdamW1e-4／WD.05／cosine／类加权主CE与HFlip/ColorJitter，其他三项保持官方soft-margin公式。上述与作者预训练／SGD／原数据设置不同，不能称原论文完整数值重现。与PPCAM的440灰度也存在输入与骨干差异。

保留直接前景／背景逐像素分类得分以及argmax二值mask；这是论文的前向读出与模型return_cam接口，不冒称等同作者inference.py中的CUB梯度生成器。固定class1，不用GT选热图，不计算定位F1或自动正确性。连续得分固定阈值0.2；原生二值mask保持0/1，不把全1mask归一化为全0。

每轮分类CE、正确率、logits和训练stagger目标分别记录；两种量不混称CE。完整初态／last／best／final、原始热图和原图xyxy保留。8小时／4GiB／C剩余20GiB，AMP跳步最多256、不重放，无自动恢复。当前仅CPU准备；CAM尚运行时不能做本组GPU预检或正式训练。
''',encoding='utf-8')
    print('BCAM source/runtime/protocol draft prepared; no GPU operation or formal update.')


if __name__=='__main__':main()
