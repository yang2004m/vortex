"""Prepare a bounded CAM run in a separate directory; never starts training."""
from pathlib import Path
import hashlib
import json
import shutil
import sys

ROOT=Path(__file__).resolve().parents[1]
OLD=ROOT.parent/'PPCAM原方案复现_20261027'
RUN=ROOT/'CAM'


def main():
    RUN.mkdir(exist_ok=True)
    for name in ['code','data','review','logs','results','source_snapshot']:
        (RUN/name).mkdir(exist_ok=True)
    for name in ['train_5475.csv','validation_edited603.csv','original_5475_manifest.csv','localization_inputs.csv']:
        dst=RUN/'data'/name
        if dst.exists():
            assert dst.read_bytes()==(OLD/'data'/name).read_bytes()
        else:
            shutil.copyfile(OLD/'data'/name,dst)
    for name in ['common.py','status.py','supervise.py','train_ppcam.py','audit_results.py']:
        src=(OLD/'code'/name).read_text(encoding='utf-8-sig')
        if name=='train_ppcam.py':
            src=src.replace('n, labels, stats', 'n, labels, stats')
            src=src.replace('(5 * 300, 325)','((len(arrays)+1) * 300, 325)')
            src=src.replace('FORMAL_TRAINING_STARTED fresh_seed26','FORMAL_TRAINING_STARTED CAM fresh_seed26')
            src=src.replace('"maps_per_checkpoint": map_counts,','"method": "CAM_ResNet18_GAP", "maps_per_checkpoint": map_counts,')
        elif name=='audit_results.py':
            src=src.replace('assert len(state["model"]) == 152','assert len(state["model"]) == read_json(ROOT / "review/cpu_check.json")["state_keys"]')
            src=src.replace('assert len(steps) == 152 and set(steps) == {state["actual_optimizer_updates"]}', 'assert len(steps) == read_json(ROOT / "review/cpu_check.json")["optimizer_parameters"] and set(steps) == {state["actual_optimizer_updates"]}')
            src=src.replace('{"M0_SAF", "M1_SA_x_SAF", "M2_PSA", "M3_PPCAM"}', '{"CAM"}')
            src=src.replace('arrays[name].shape == (20,20)','arrays[name].shape == (7,7)')
            src=src.replace('"state_keys": 152','"state_keys": len(state["model"])')
            src=src.replace('# PPCAM实验结果','# CAM复现实验结果')
            src=src.replace('39张历史定位图片保留四种热图','39张历史定位图片保留CAM热图')
        dst=RUN/'code'/name
        if dst.exists() and dst.read_text(encoding='utf-8')!=src:
            raise RuntimeError('Preserve prior prepared code before replacing: '+str(dst))
        dst.write_text(src,encoding='utf-8')
    copied={'local_train_resnet18.py':ROOT.parent/'classification/train_resnet18.py',
            'official_pytorch_CAM.py':ROOT/'source_snapshot/CAM/pytorch_CAM.py'}
    for name,p in copied.items():shutil.copyfile(p,RUN/'source_snapshot'/name)
    protocol=json.loads((OLD/'protocol.json').read_text(encoding='utf-8'))
    protocol.update(version=1,method='CAM_ResNet18_GAP_reconstructed',
        objective='Reproduce canonical CAM on the same user-approved image manifests; overfitting comparison',
        input_resolution=[224,224],input_channels=3,pretrained=False,fresh_initialization=True,
        model_source='torchvision 0.20.1 ResNet18 feature trunk, bias-free 1x1 class convolution, GAP; official CAM linear-weighted sum',
        missing_original_source='models/ResNetCAM.py absent; architecture inferred from historical tensor keys, not claimed identical to the lost forward source',
        reconstruction_reference='official zhoubolei/CAM pytorch_CAM.py at c63f2850a7a3dadc21fa1b021875e2d4d053ece5',
        native_input_difference_from_PPCAM='CAM224RGB vs PPCAM440gray; report explicitly, not a fully matched backbone-only causal comparison',
        changed_from_historical_training='20epochs/batch128/Adam/unweighted CE/random crop -> declared100epochs/batch8/AdamW/classweightedCE/cosine/HFlip+ColorJitter; no tuning on results',
        train_transforms='RGB,Resize224_bilinear,HFlip.5,ColorJitter(.2,.2,.2,.05),ToTensor,ImageNetNormalize',
        validation_transforms='RGB,Resize224_bilinear,ToTensor,ImageNetNormalize',
        wall_hours=8,new_results_budget_GiB=4,
        eval={'classification_every_epoch':603,'unaugmented_training_final':5475,
              'historical_localization_final_and_best_each':39,'CAM':'linear class1 convolution with no gradient-based localization',
              'heatmap_threshold':0.2,'components':'8-connectivity,min_area1','maps':['CAM'],
              'automatic_localization_F1':False,'localization_correctness':'manual_only'},
        scientific_scope='Same-image-manifest fitting and manual localization comparison; input/architecture differences documented; no original-paper numerical identity or independent generalization claim',
        preflight_accounting={'actual_updates_discarded':0,'AMP_skips_total':0,'formal_updates_before_launch':0})
    (RUN/'protocol.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    (RUN/'README.md').write_text('''# CAM复现实验

沿用已确认的5475训练／603验证清单，不重抽、不改图与标签。验证图来源关系保持。按已授权默认100轮、seed26、batch8、AdamW1e-4／WD.05／cosine、类加权CE和翻转／ColorJitter；训练前固定，不按结果调参。

旧CAM训练入口存在，但models/ResNetCAM.py丢失。这里根据其历史权重features.*和cam_conv.weight键恢复标准ResNet18特征＋1×1类别卷积＋GAP；CAM读出遵循作者公开线性加权公式。它是有来源的标准CAM重建，不冒称丢失的完整历史forward已找回。历史权重只用于CPU兼容性，不初始化正式训练。

CAM保留原输入224RGB／ImageNet归一化，PPCAM是440灰度；因此不是只改变方法模块的完全同配置因果对照，后续汇总必须保留该差异。无ImageNet预训练，seed26新初态。旧脚本20轮／batch128／Adam的设置没有偷偷照搬，当前统一训练预算的调整已明确写入protocol。

不算定位F1，不按参考框自动判定真假。保存每轮分类logits、CE、accuracy和完整状态，最终及选择权重各39图原始CAM、框及连续xyxy，语义由用户核查。AMP跳步单列、批次不重放，最多256跳步；8小时、4GiB、剩余磁盘20GiB，禁止自动恢复。
''',encoding='utf-8')
    print(json.dumps({'CAM_prepared':str(RUN),'formal_training_started':False},ensure_ascii=False))


if __name__=='__main__':main()
