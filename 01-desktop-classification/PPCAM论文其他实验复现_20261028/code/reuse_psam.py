"""Reuse the completed locked PPCAM readouts, without additional inference."""
import csv
import hashlib
import json
from datetime import datetime
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT.parent / 'PPCAM原方案复现_20261027'
OUT = ROOT / 'results' / 'PSAM_readout'


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    audit = json.loads((OLD / 'review/integrity_audit.json').read_text(encoding='utf-8'))
    assert audit['status'] == 'PASS'
    assert sha(OLD / 'review/freeze.json') == '9c04249f5c620a6e8304a2862821e7387f04e4c82070204b0bb4ef9e0f6b4601'
    cases, coord, inputs = [], [], []
    for tag in ['final', 'best']:
        src = OLD / f'results/maps_{tag}/predictions.json'
        predictions = json.loads(src.read_text(encoding='utf-8'))
        assert len(predictions) == 39
        inputs.append({'file': str(src), 'sha256': sha(src)})
        for p in predictions:
            npz_path = OLD / f'results/maps_{tag}' / (p['source_id']+'.npz')
            with np.load(npz_path, allow_pickle=False) as arrays:
                assert all(np.isfinite(arrays[k]).all() for k in ['M0_SAF', 'M1_SA_x_SAF', 'M2_PSA', 'M3_PPCAM'])
                assert all(arrays[k].shape == (20, 20) for k in ['M0_SAF', 'M1_SA_x_SAF', 'M2_PSA', 'M3_PPCAM'])
            inputs.append({'file': str(npz_path), 'sha256': sha(npz_path)})
            c = {'tag': tag, 'source_id': p['source_id'], 'image_path': p['image_path'],
                 'image_sha256': p['image_sha256'], 'checkpoint_sha256': p['checkpoint_sha256'],
                 'shared_classification_logits': p['logits'], 'width': p['width'], 'height': p['height'],
                 'without_PSAM': p['maps']['M1_SA_x_SAF'], 'with_PSAM': p['maps']['M3_PPCAM'],
                 'original_5panel_file': str(OLD / p['panel']), 'raw_npz_sha256': sha(npz_path)}
            cases.append(c)
            for name, k in [('without_PSAM', 'M1_SA_x_SAF'), ('with_PSAM', 'M3_PPCAM')]:
                boxes = p['maps'][k]['boxes_xyxy']
                for i, b in enumerate(boxes or [None], 1):
                    xyxy = b['xyxy'] if b else ['', '', '', '']
                    coord.append(dict(tag=tag, source_id=p['source_id'], readout=name, map=k,
                        box_count=len(boxes), box_number=i if b else '',
                        x1=xyxy[0], y1=xyxy[1], x2=xyxy[2], y2=xyxy[3],
                        component_area_pixels=b['area_pixels'] if b else '',
                        source_sha256=p['image_sha256'], checkpoint_sha256=p['checkpoint_sha256']))
    (OUT / 'raw_readout_records.json').write_text(json.dumps(cases, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    with (OUT / 'coordinates.csv').open('w', encoding='utf-8-sig', newline='') as f:
        w=csv.DictWriter(f, fieldnames=list(coord[0]));w.writeheader();w.writerows(coord)
    inventory = {t: {k: {'images':39, 'empty_outputs':sum(not c[k]['boxes_xyxy'] for c in cases if c['tag']==t),
                         'boxes':sum(len(c[k]['boxes_xyxy']) for c in cases if c['tag']==t)}
                       for k in ['without_PSAM','with_PSAM']} for t in ['final','best']}
    receipt={'time':datetime.now().astimezone().isoformat(),'status':'REUSED_LOCKED_RAW_OUTPUTS_PASS',
             'definition_without_PSAM':'SA x SAF, retaining the trained backbone channel-attention branch',
             'definition_with_PSAM':'PSA x SAF, retaining exactly the same classifier weights',
             'paper_evidence':'PPCAM_1.06.pdf page5: PSAM does not participate in classification',
             'source_mapping_evidence':'classification/codex/PPCAM_PAPER_EXPERIMENT_CODE_MAPPING.md',
             'new_optimization_updates':0,'new_forward_passes':0,'new_generated_model_outputs':0,
             'classification_not_retrained':True,'same_checkpoint_for_on_off':True,
             'source_inputs':inputs,'inventory':inventory,'automatic_localization_F1':False,
             'semantic_correctness':'manual_pending',
             'actual_viewing_reference':str(OLD/'review/technical_visual_acceptance.json'),
             'actual_viewing_reference_sha256':sha(OLD/'review/technical_visual_acceptance.json'),
             'actual_viewing_scope':'prior recorded final-weight four cases / 20 panels; not all39',
             'new_code_sha256':sha(Path(__file__))}
    (OUT/'reuse_receipt.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    text='''# PSAM有／无定位读出核对

本步骤复用已完成的PPCAM最终第100轮与选择第96轮各39张原始前向产物，新增训练0、前向0。两侧分类权重和logits相同。

无PSAM指原始空间注意力SA×SAF；有PSAM指通道调制后PSA×SAF。两侧都保留已经训练的骨干通道注意力，不能把“无PSAM”解释为删除骨干通道分支。

| 权重 | 读出 | 图像数 | 未输出框图像数 | 框总数 |
|---|---|---:|---:|---:|
'''
    for t in ['final','best']:
        for k in ['without_PSAM','with_PSAM']:
            v=inventory[t][k];text+=f"| {t} | {k} | 39 | {v['empty_outputs']} | {v['boxes']} |\n"
    text+='''
这些数量是输出清单，不是定位正确性结论。不计算F1，不按旧人工框自动打对错。四种原始热图和框仍保留在上一轮完整图册，M1为无PSAM，M3为有PSAM；M0／M2为补充读出。实际技术读图范围沿用上一轮的预选4张20面板，不声称已人工看完全部39张。

本目录coordinates.csv提供两侧完整原图连续xyxy，空输出同样保留。raw_readout_records.json保留来源SHA、权重SHA、共享logits及两侧原始框；reuse_receipt.json将全部NPZ与源记录签名。
'''
    (OUT/'PSAM读出核对.md').write_text(text,encoding='utf-8')
    print(json.dumps({'PSAM_reuse':'PASS','counts':inventory,'new_updates':0,'new_forward_passes':0},ensure_ascii=False))


if __name__=='__main__':
    main()
