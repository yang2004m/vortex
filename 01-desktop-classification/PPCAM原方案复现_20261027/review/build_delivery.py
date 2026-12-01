"""CPU-only delivery builder. Reads locked results; never trains or changes them."""
from __future__ import annotations

import csv
import hashlib
import html
import json
import math
import shutil
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'review' / 'delivery'
MAPS = ['M0_SAF', 'M1_SA_x_SAF', 'M2_PSA', 'M3_PPCAM']


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(2**20), b''):
            h.update(b)
    return h.hexdigest()


def readj(rel):
    return json.loads((ROOT / rel).read_text(encoding='utf-8-sig'))


def writej(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def writecsv(path, fields, rows):
    with Path(path).open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    OUT.mkdir(parents=True, exist_ok=True)
    summary = readj('results/summary.json')
    audit = readj('review/integrity_audit.json')
    assert audit['status'] == 'PASS'
    assert summary['attempts'] == 68400 and summary['actual_optimizer_updates'] == 68369
    for name in ['worker_exit', 'worker_process_exit', 'audit_exit', 'supervisor_exit']:
        assert readj(f'review/{name}.json')['exit_code'] == 0
    freeze = readj('review/freeze.json')
    frozen = {x['path'].replace('\\', '/'): x['sha256'] for x in freeze['files']}
    for rel in ['protocol.json', 'results/learning_curve.csv']:
        if rel in frozen:
            assert digest(ROOT / rel) == frozen[rel]

    with (ROOT / 'results/learning_curve.csv').open(encoding='utf-8-sig') as f:
        rows = [{k: float(v) for k, v in row.items()} for row in csv.DictReader(f)]
    assert len(rows) == 100 and [x['epoch'] for x in rows] == list(range(1, 101))
    assert all(math.isfinite(v) for r in rows for v in r.values())
    profile = {'rows': 100, 'epochs_unique': 100, 'epoch_range': [1, 100],
               'missing_values': 0, 'all_values_finite': True, 'independent_seeds': 1,
               'columns': {k: {'min': min(x[k] for x in rows), 'max': max(x[k] for x in rows)}
                           for k in rows[0]},
               'source_sha256': digest(ROOT / 'results/learning_curve.csv')}
    writej(OUT / 'curve_data_profile.json', profile)
    writej(OUT / 'figure_contract.json', {
        'claim': 'Display the complete 100-epoch fitting trajectory without smoothing or selecting only favorable epochs.',
        'evidence': {'a': 'Weighted classification CE', 'b': 'Existing-label classification accuracy'},
        'layout': 'quantitative grid, 1x2', 'backend': 'Python/matplotlib, CPU only',
        'export': {'size_inches': [7.2, 3.3], 'dpi': 300, 'formats': ['PNG', 'SVG', 'PDF'],
                   'journal': 'general experiment report; no specific submission journal assigned'},
        'choice': 'Line plots because epoch is an ordered optimization sequence.',
        'alternatives': ['Raw numeric CSV for exact values', 'Epoch table for selected milestones'],
        'statistics': 'One seed; no confidence bands or significance claims. All 100 epochs retained.',
        'scope': 'Learning-curve delivery only; existing localization images remain unchanged.'})

    skill = Path('C:/Users/DeepLearningGroup/.codex/skills/math-modeling/tools/figure/scripts')
    sys.path.insert(0, str(skill))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from setup_style import setup_style
    from export_figure import export_figure
    from visual_qa import audit_layout
    setup_style(journal='general', lang='zh', use_sciplots=False)
    plt.rcParams.update({'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 9,
                         'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7})
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3), layout='constrained')
    epochs = [x['epoch'] for x in rows]
    for ax, tr, va, title, ylabel, factor in [
        (axes[0], 'train_legacy_weighted_CE', 'validation_CE', '(a) 分类损失', '加权交叉熵（CE）', 1),
        (axes[1], 'train_augmented_accuracy', 'validation_accuracy', '(b) 分类正确率', '分类正确率（%）', 100)]:
        ax.plot(epochs, [r[tr]*factor for r in rows], color='#0072B2', lw=1.2, label='训练（随机增强）')
        ax.plot(epochs, [r[va]*factor for r in rows], color='#D55E00', ls='--', lw=1.2, label='验证（603张）')
        ax.axvline(96, color='0.4', lw=0.8, ls=':', label='选择：第96轮')
        ax.scatter([100], [rows[-1][va]*factor], color='black', s=16, marker='s', zorder=4, label='最终：第100轮')
        ax.set(xlim=(0, 103), xlabel='训练轮次', ylabel=ylabel, title=title)
        if factor == 100:
            ax.set_ylim(0, 100)
        else:
            ax.set_ylim(0, max(max(r[tr], r[va]) for r in rows)*1.10)
        ax.grid(axis='y', color='0.9', lw=0.6)
        ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.13), ncol=2, frameon=False)
    fig.supxlabel('seed=26；固定100轮终止；无平滑、无跨种子误差带。', fontsize=7)
    writej(OUT / 'figure_layout_audit.json', audit_layout(fig))
    export_figure(fig, str(OUT / 'learning_curves'), formats=['png', 'svg', 'pdf'],
                  dpi=300, size_inches=(7.2, 3.3), tight=False)
    # A preview only; no scientific image content is modified.
    from PIL import Image
    im = Image.open(OUT / 'learning_curves.png')
    im.convert('L').save(OUT / 'learning_curves_grayscale.png', dpi=(300, 300))
    plt.close(fig)
    shutil.copyfile(ROOT / 'results/learning_curve.csv', OUT / 'learning_curve.csv')

    image_rows, box_rows, gallery_rows = [], [], []
    inventories = {}
    for tag in ['final', 'best']:
        preds = readj(f'results/maps_{tag}/predictions.json')
        assert len(preds) == 39 and len({x['source_id'] for x in preds}) == 39
        epoch = 100 if tag == 'final' else 96
        inventories[tag] = {'images': 39, 'empty_PPCAM': 0, 'boxes_by_map': {k: 0 for k in MAPS}}
        for p in preds:
            counts = {k: len(p['maps'][k]['boxes_xyxy']) for k in MAPS}
            inventories[tag]['empty_PPCAM'] += counts['M3_PPCAM'] == 0
            for k in MAPS:
                inventories[tag]['boxes_by_map'][k] += counts[k]
                boxes = p['maps'][k]['boxes_xyxy']
                # Blank-coordinate rows explicitly preserve images with no boxes.
                for n, box in enumerate(boxes or [None], 1):
                    xyxy = box['xyxy'] if box else ['', '', '', '']
                    if box:
                        x1, y1, x2, y2 = xyxy
                        assert 0 <= x1 < x2 <= p['width'] and 0 <= y1 < y2 <= p['height']
                    box_rows.append(dict(checkpoint=tag, epoch=epoch, source_id=p['source_id'],
                        image_name=Path(p['image_path']).name, map=k, box_count=counts[k],
                        box_number=n if box else '', x1=xyxy[0], y1=xyxy[1], x2=xyxy[2], y2=xyxy[3],
                        component_area_pixels=box['area_pixels'] if box else '',
                        width=p['width'], height=p['height'], image_sha256=p['image_sha256'],
                        checkpoint_sha256=p['checkpoint_sha256'],
                        coordinate_convention='original_xyxy_right_bottom_exclusive'))
            image_rows.append(dict(checkpoint=tag, epoch=epoch, source_id=p['source_id'],
                image_name=Path(p['image_path']).name, width=p['width'], height=p['height'],
                logit_class0=p['logits'][0], logit_class1=p['logits'][1],
                **{k+'_box_count': v for k, v in counts.items()},
                image_sha256=p['image_sha256'], checkpoint_sha256=p['checkpoint_sha256']))
            gallery_rows.append(dict(tag=tag, epoch=epoch, id=p['source_id'], name=Path(p['image_path']).name,
                panel='../../'+p['panel'].replace('\\', '/'), counts=counts,
                boxes={k: [b['xyxy'] for b in p['maps'][k]['boxes_xyxy']] for k in MAPS},
                sha=p['image_sha256'], width=p['width'], height=p['height']))
    writecsv(OUT / 'image_inventory.csv', list(image_rows[0]), image_rows)
    writecsv(OUT / 'coordinates.csv', list(box_rows[0]), box_rows)
    writej(OUT / 'output_inventory.json', inventories)

    page = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>PPCAM 100轮结果图册</title><style>
body{font:16px/1.6 system-ui,"Microsoft YaHei",sans-serif;margin:0;background:#f3f5f7;color:#142533}header,main{max-width:1500px;margin:auto;padding:24px}h1{font-size:26px;margin:0}header{background:white}nav{display:flex;gap:18px;flex-wrap:wrap;align-items:center}select,input{font:inherit;padding:6px}article{background:white;border:1px solid #d6dfe4;border-radius:10px;padding:16px;margin:18px 0}img{width:100%;height:auto;display:block}code{font-size:13px;overflow-wrap:anywhere}summary{cursor:pointer}small{color:#4c6273}.links{display:flex;gap:18px;flex-wrap:wrap}pre{white-space:pre-wrap}a{color:#095dad}button{font:inherit}.notice{border-left:4px solid #0072B2;padding:8px 14px;background:#edf5ff}</style>
<header><h1>PPCAM：100轮结果图册</h1><p>5475张训练／603张验证。最终第100轮；按验证分类正确率选择的模型为第96轮。</p>
<p class="notice">每张从左至右：原图 → M0 SAF → M1 SA×SAF → M2 PSA → M3 PPCAM。框由固定阈值0.2得到。未输出框的图片也完整保留；正确与否由您人工核查。</p>
<p>最终分类正确率91.54%；第96轮为91.71%。分类正确率不能替代定位判断。验证图片由训练图片修改得到，来源关系保留在清单中。</p>
<nav><label>权重 <select id="tag"><option value="final">最终：第100轮</option><option value="best">选择：第96轮</option></select></label>
<label>查找 <input id="query" placeholder="L001 或图片名"></label><label><input type="checkbox" id="empty"> 仅看PPCAM没有框的图</label><span id="total"></span></nav>
<p class="links"><a href="PPCAM详细交付报告.md">详细报告</a><a href="learning_curves.png">100轮曲线</a><a href="learning_curve.csv">曲线数据</a><a href="coordinates.csv">原图坐标CSV</a><a href="image_inventory.csv">逐图清单CSV</a><a href="复现与使用说明.md">使用说明</a></p></header><main id="cases"></main>
<script>const rows=__DATA__;const e=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
function render(){const tag=document.getElementById('tag').value,q=document.getElementById('query').value.trim().toLowerCase(),empty=document.getElementById('empty').checked;
const shown=rows.filter(r=>r.tag===tag&&(!q||(r.id+' '+r.name).toLowerCase().includes(q))&&(!empty||r.counts.M3_PPCAM===0));
document.getElementById('total').textContent=`显示${shown.length}／39张`;document.getElementById('cases').innerHTML=shown.map(r=>`<article><h2>${e(r.id)} · ${e(r.name)}</h2><p>第${r.epoch}轮，${r.width}×${r.height}像素；各热图框数：${Object.entries(r.counts).map(([k,v])=>e(k)+': '+v).join(' ／ ')}</p><a href="${e(r.panel)}" target="_blank"><img loading="lazy" src="${e(r.panel)}" alt="${e(r.id)}原图及四种热图，点击查看原尺寸"></a><details><summary>原图连续xyxy坐标（右／下边界不包含）</summary><pre>${e(JSON.stringify(r.boxes,null,2))}</pre><code>原图SHA256：${e(r.sha)}</code></details></article>`).join('');}
for(const id of ['tag','query','empty'])document.getElementById(id).addEventListener('input',render);render();</script></html>'''
    page = page.replace('__DATA__', json.dumps(gallery_rows, ensure_ascii=False).replace('<', '\\u003c'))
    (OUT / 'gallery.html').write_text(page, encoding='utf-8')

    milestone_table = '\n'.join(f"| {n} | {rows[n-1]['train_legacy_weighted_CE']:.6f} | {rows[n-1]['train_augmented_accuracy']*100:.2f}% | {rows[n-1]['validation_CE']:.6f} | {rows[n-1]['validation_accuracy']*100:.2f}% |" for n in [1,10,25,50,75,96,100])
    inv_table = '\n'.join(f"| {t}（第{100 if t=='final' else 96}轮） | 39 | {inventories[t]['empty_PPCAM']} | "+' | '.join(str(inventories[t]['boxes_by_map'][k]) for k in MAPS)+' |' for t in ['final','best'])
    report = f'''# PPCAM原方案复现实验：详细交付报告

生成时间：{datetime.now().astimezone().isoformat()}。本报告整合原始结果和完成后的审查记录；原始实验结果.md、summary及数值核验源保持不变。

## 1. 完成情况与能得出的结论

训练、导出和CPU数值核验均完成。100轮共68400次批次开始与完成，其中68369次有效优化、31次AMP跳步。worker、worker_process、audit、supervisor的持久退出记录均为0。数值完整性核验为PASS；这里只表示记录和计算相符，定位正确性仍待用户人工核查。

| 结果口径 | 轮次 | 图片数 | 现有图像级标签正确数 | 分类正确率 | 加权CE（原脚本批次汇总） | 全局类加权CE |
|---|---:|---:|---:|---:|---:|---:|
| 最终验证 | 100 | 603 | 552 | 91.5423% | 0.226201 | 0.224581 |
| 按验证分类正确率选择 | 96 | 603 | 553 | 91.7081% | {rows[95]['validation_CE']:.6f} | {rows[95]['validation_global_weighted_CE']:.6f} |
| 最终模型，训练图无随机增强 | 100 | 5475 | 5011 | 91.5251% | 0.206864 | 0.205598 |
| 第100轮训练过程（随机增强，drop_last） | 100 | 5472次样本处理 | — | 89.6564% | 0.250769 | 未单独汇总 |

603组原图与修改图的分类预测有580组一致（96.1857%）。这反映固定修改下的输出一致性；一致不等于判断正确。

本轮显示模型在当前图像级标签上的拟合明显改善；训练图无增强正确率也未达到100%，不能称完全记忆了所有训练图片。第96轮与最终第100轮的正确数仅差1张，保留两种权重，不能把选择值替换最终值。单次实验尚不能说明PPCAM优于其他方法，也不能将分类正确率解释为定位框正确率。

## 2. 数据与来源

- 训练：原5475张，0类2382张、1类3093张，保持原图及标签。
- 验证：Random(26)从按source_id排序的5475项中固定选603项；0类268、1类335，涉及498个原始帧。先对比度1.05，再亮度0.90，另存PNG，没有改变几何位置。
- 按用户确认，603张原始父图及相关同帧版本仍在训练中。本轮是当前数据上的过拟合实验；验证集来源关系明确保存在清单和协议中，未增加独立观测。
- 原论文的原始5475／603具体名单没有恢复；本轮是根据现存程序与数据重建的实验。论文提及的更大定位集合未完整找回，本轮实际可用历史定位图39张，不能称完整复现150张定位评测。

## 3. 方法与固定训练配置

沿用保存的原PPCAM p2源码：灰度440×440、patch22、20×20图块、embed512、8层8头，模型34096642参数，152个状态键。seed26新随机初始化，没有使用历史最优权重或ImageNet预训练来启动训练。

训练100轮，batch8，每轮684批，随机drop_last丢尾3张；AdamW学习率1e-4、weight_decay0.05、余弦调度100轮。类权重为5475/(2×对应类别数量)。训练使用水平翻转和ColorJitter；验证仅确定性预处理。AMP跳步消耗该批次并单独计数，不重放，不记作有效更新。

PSAM作为定位读出，不另加分类训练目标。四种读出为M0 SAF、M1 SA×SAF、M2 PSA、M3 ReLU(PSA×class1 SAF)。固定class1通道，未用人工框选择通道。热图归一化后阈值0.2、8连通、最小区域1像素；阈值和小区域规则未按结果调整。连续xyxy回到原图坐标，右和下边界不包含。

## 4. 全程学习曲线

![100轮完整曲线](learning_curves.png)

| 轮次 | 训练加权CE | 训练分类正确率（随机增强） | 验证加权CE | 验证分类正确率 |
|---:|---:|---:|---:|---:|
{milestone_table}

训练CE从0.7210降到0.2508，验证CE从0.6855降到0.2262；不是每一轮都单调下降。后期波动减小，第96至100轮验证分类正确率略降0.1658个百分点。训练曲线含随机增强，最终5475图无增强评估是另一次无梯度前向，两者口径不同。曲线沿用原脚本的按批次类加权CE汇总；全局类加权CE另保留，二者不混写。仅一个seed，不绘制跨seed误差带或显著性结论。

## 5. 定位产物与实际读图

最终与选择权重各导出39张原图及四种热图，共78幅五面板图、312份20×20热图数组；原始logits、连续坐标和空输出全部保留。

| 状态 | 图像数 | M3未输出框的图像数 | M0总框数 | M1总框数 | M2总框数 | M3总框数 |
|---|---:|---:|---:|---:|---:|---:|
{inv_table}

以上是程序输出数量，不是正确性指标；没有计算定位F1、TP／FP／FN，也未按旧参考框自动判真伪。未输出框的记录同样出现在图册和坐标CSV中。

在数值核验后，实际查看了训练前按输入SHA固定的L039、L019、L026、L004，每张原图和四种热图，共20面板，仅最终第100轮权重。真实观察如下：

| 病例 | 可见内容及显示情况 | M3输出框数 | 核查范围 |
|---|---|---:|---|
| L039 | 上部偏右有较细光带；M0／M1／M3无框，M2一个局部框 | 0 | 原图、四热图与原始坐标对应 |
| L019 | 中下部可见波曲光带；M0／M1／M3无框，M2两个局部框 | 0 | 同上 |
| L026 | 倾斜弯曲亮带；M0覆盖整图，M1／M3多个局部框，M2一个局部框 | 5 | 同上 |
| L004 | 中部亮带及右下亮点；M0覆盖整图，M3三个框含右下局部区域 | 3 | 同上 |

这些观察只确认展示与原始结果的对应，未代替领域人员判断框是否为涡旋极光；未声称人工看完全部39张，最佳权重的其余面板也未作人工语义核查。技术读图单独记录在review/technical_visual_acceptance.json，原始数值审计中较早的pending状态保留。

## 6. 完整性与实际计数

本地同作者CPU完整性核验检查了5475原图SHA、68400批次记录、每轮5472唯一样本记录、60300条验证分类logits和NumPy交叉熵重算、5475条最终训练预测、两状态各152键／优化器有限状态及步数、39图各四种热图及坐标范围。它不是独立性能复核。

正式优化68369次、AMP跳步31次；预检另有3次有效更新（已丢弃）和2次AMP跳步。正式训练从同一新随机初态开始，预检权重没有用于正式训练。没有失败自动恢复、隐藏重放、重复生成或调整种子。

训练开始2026-10-27 21:53:57+08，训练100轮完成2026-10-28 01:27:08+08，worker导出完成01:28:41，audit／supervisor结束01:29:02。训练约3小时33分，含导出和数值核验约3小时35分，均在24小时上限内。原始结果约1.51GiB，交付文件很小，总目录的最终大小见completion_receipt.json，不能以估计代替最终盘点。

## 7. 当前值得改进的地方与后续对照

1. **先人工检查定位。** 14／39张最终M3无框、部分图输出碎片框或全图框，说明图像级分类拟合与空间定位需要分开观察。人工判错类型后才能决定是类特征、注意力读出还是阈值的问题；本轮不事后改规则。
2. **PSAM有／无优先在同一锁定权重上比较读出。** 四种读出已保存；若该模块不参与分类，不应重复训练并把相同分类输出包装成新增证据，也不应混淆读出PSAM与骨干通道注意力。
3. **其他论文方法需真实同条件复现。** CAM、B-CAM、TS-CAM、CATR各自核对原始实现、初始化与超参数；缺项明确登记，当前不预设PPCAM排名。
4. **若未来需要新图像能力证据，再设置来源隔离的数据。** 当前验证图来源与训练重叠，是用户明确选择的实验目标，保持该事实；本轮结果不用于证明未见日期、站点或相机上的泛化。

## 8. 交付文件

- gallery.html：39张可切换final／best的完整图册，可查ID、图片名和仅看M3无框的图片。
- coordinates.csv：两权重、四读出全部原图连续坐标；无框图片保留空坐标行。
- image_inventory.csv：78条逐图清单、logits、框数、源图与权重SHA。
- learning_curve.csv：原100轮曲线数据的逐字节副本；learning_curves.png／svg／pdf为对应图。
- 复现与使用说明.md：查看结果、权重、预处理和重建交付文件的步骤。
- review/completion_receipt.json：退出、计数、数值核验、实际读图与文件SHA的交付收据。

锁定final SHA：a57462a075c5c0920ecc17b9edf06bd3236abfefe4d9d61e06832da30359fc18。

锁定best SHA：31f9b48e8d3394d3ea0094d013511b387d2b22f6980cea0ef6080f45ed17ecd7。
'''
    (OUT / 'PPCAM详细交付报告.md').write_text(report, encoding='utf-8')
    guide = '''# 复现与使用说明

## 查看

1. 双击本目录gallery.html即可离线打开；不需要重新训练或启动GPU。
2. 默认显示第100轮最终结果。切换“权重”可看第96轮；输入L001或图片名筛选，勾选“仅看PPCAM没有框的图”可查空输出。
3. 每张图从左至右为原图／SAF／SA×SAF／PSA／PPCAM；点击图片打开原尺寸，展开下方坐标查看连续xyxy。
4. coordinates.csv可用Excel打开。checkpoint区分final／best，map区分四读出，box_count=0时坐标为空，表示保留的原始空输出。x2和y2为右、下边界不包含；component_area_pixels为连通区域像素数，不等于框面积。
5. 人工判断请保留原图ID及权重名称。图册不自动保存判断，也不会改变原标注或启动训练。

## 原始证据与权重

本目录位于实验根review/delivery；不要单独移动本目录，图册使用相对路径引用results/maps_final与maps_best原图。原始predictions.json、npz热图及五面板JPG均保留。best.pt与final.pt位于results/checkpoints；它们包含model、optimizer、scheduler、scaler和RNG，不能把完整checkpoint直接当纯model state_dict加载。

模型及预处理必须使用本轮冻结的code/model_adapter.py、source_snapshot/legacy_models和protocol.json。灰度440、归一化(.5,.5)、class1 CAM、阈值0.2及PSA×SAF读出均有固定定义。原程序训练命令仅供复现审查，不要在已完成目录重新启动。

## 安全重建交付文件

单独程序为review/build_delivery.py。它只读取现有数值与图像，不导入torch，不优化或生成预测。需要Python、numpy、matplotlib、Pillow及本机科研可视化工具脚本。中文路径请完整保留。

在PowerShell中进入实验根后运行：

```powershell
& 'D:/CodexEnvs/classification/python.exe' -B review/build_delivery.py
```

它会重建review/delivery内的派生图表、图册和CSV，不修改code、protocol、data、原始results或权重。若为存档，应先保存原delivery文件及签名；重建时间会改变报告SHA，旧completion receipt不再代表新派生文件，需要另行重新签署。真实读图记录必须由实际查看者更新，程序不会自动伪造读图通过。

## 复现核对清单

- [x] 633项原始绑定及源图清单留存，protocol与训练输入冻结。
- [x] 5475训练／603验证的随机选择、固定像素修改、来源关系留有清单。
- [x] 正式seed26新初态；预检3次有效更新与2跳步单列且预检权重丢弃。
- [x] 100轮68400批次完成，68369有效更新、31AMP跳步，无自动恢复。
- [x] 全100轮分类logits保留；NumPy重算CE及checkpoint／优化器状态核验PASS。
- [x] best／final各39张、四热图、logits、源SHA、原图连续xyxy和空输出保留。
- [x] 实际查看4个预选病例的20面板，仅技术对应核查；观察单独存档。
- [ ] 用户逐图判断预测框是否为涡旋极光：等待用户人工核查。
- [ ] 新观测上的泛化及其他方法优势：本轮不提供该结论。

本轮数值核验是同作者本地完整性核查，不是独立第三方审计。没有计算定位F1。
'''
    (OUT / '复现与使用说明.md').write_text(guide, encoding='utf-8')
    sources = ['results/summary.json', 'results/learning_curve.csv', 'results/maps_final/predictions.json',
               'results/maps_best/predictions.json', 'review/integrity_audit.json', 'review/checkpoint_lock.json',
               'review/pilot_visual_cases.json', 'protocol.json', 'data/train_5475.csv',
               'data/validation_edited603.csv', 'review/build_delivery.py']
    writej(OUT / 'delivery_build_receipt.json', {
        'time': datetime.now().astimezone().isoformat(), 'CPU_only': True, 'new_optimizer_updates': 0,
        'new_model_predictions': 0, 'original_results_modified': False,
        'input_sha256': {r: digest(ROOT / r) for r in sources},
        'gallery_entries': len(gallery_rows), 'inventory_rows': len(image_rows),
        'coordinate_rows_including_empty': len(box_rows), 'counts': inventories,
        'actual_figure_viewing': 'pending separate actual image inspection'})
    print(json.dumps({'delivery': str(OUT), 'counts': inventories, 'CPU_only': True}, ensure_ascii=False))


if __name__ == '__main__':
    main()
