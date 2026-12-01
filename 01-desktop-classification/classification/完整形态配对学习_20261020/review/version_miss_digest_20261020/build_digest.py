"""A new separately signed read-only analysis product. Frozen experiments stay unchanged."""
import base64
import csv
import hashlib
import json
import os
import re
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

OUT = Path(__file__).resolve().parent
os.environ['MPLCONFIGDIR'] = str(OUT / 'mplconfig')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image
sys.path.insert(0, r'C:\Users\DeepLearningGroup\.codex\skills\math-modeling\tools\figure\scripts')
from export_figure import export_figure
from setup_style import setup_style
from visual_qa import audit_layout


def ent(path):
    path = Path(path)
    b = path.read_bytes()
    return dict(path=str(path), bytes=len(b), sha256=hashlib.sha256(b).hexdigest())


def save_json(name, data):
    with (OUT / name).open('x', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)


def main():
    d = json.loads((OUT/'comparison_data.json').read_text(encoding='utf-8'))
    binding = json.loads((OUT/'source_binding.json').read_text(encoding='utf-8'))
    for e in binding['inputs']+[binding['script']]:
        assert ent(e['path']) == e
    save_json('presentation_binding.json', dict(created_utc=datetime.now(timezone.utc).isoformat(),
        script=ent(__file__), template=ent(OUT/'gallery_template.html'), data=ent(OUT/'comparison_data.json'),
        sources=ent(OUT/'source_binding.json'), scope='Post-result descriptive display; no training/inference or selection.'))
    save_json('figure_contract_and_profile.json', dict(
        conclusion='Identify every original448 GT missed in all3 fine-tuning repeats, plus occasional misses; not representative preselected cases.',
        evidence='All45 providedGT across39 images; versionv4 selected as existing best by already reported meanF1; images sorted by filename, every qualifying image included.',
        layout='Full native RGB image plates; orange solid selectedFN-GT, white dotted other providedGT. No model-prediction overlays in static sheets; interactive gallery carries all702 predictions.',
        backend='Matplotlib photo panels with vector boxes/text; embedded original images; Pillow gray preview.',
        export='Large review plates, 300dpi PNG + PDF/SVG + grayPNG; fixed score0.3/NMS0.3/strictIoU>0.5.',
        profile=dict(images=39, gt=45, date_groups=28, versions=6, fine_tuning_repeats_per_version=3, oof_records=702, per_gt_seed_rows=810,
                     persistent_v4_targets=9, persistent_v4_images=8, occasional_v4_targets=6, occasional_v4_images=6),
        statistical_scope='Historical repeated-development internal OOF; no event-level confidence interval or new expert review. No averaging foldF1.'))
    setup_style(journal='general', lang='en')
    plt.rcParams.update({'font.size':10, 'pdf.fonttype':42, 'ps.fonttype':42, 'svg.fonttype':'none'})
    freq=d['frequencies'];ims=d['images'];layout=[];exports=[]
    groups=[('persistent_misses_v4',True,4,(14.8,9.3)),('occasional_misses_v4',False,3,(11.2,9.1))]
    for name, persistent, cols, size in groups:
        selected=[f for f in freq if f['version']=='v4' and (f['missed_repeats']==3 if persistent else 0<f['missed_repeats']<3)]
        ids=sorted({f['id'] for f in selected},key=lambda k:ims[k]['file'])
        rows=(len(ids)+cols-1)//cols
        fig,axes=plt.subplots(rows,cols,figsize=size,squeeze=False)
        fig.subplots_adjust(left=.015,right=.985,bottom=.105,top=.875,wspace=.065,hspace=.14)
        for ax in axes.flat:ax.set_axis_off()
        for ax,ident in zip(axes.flat,ids):
            im=ims[ident]
            with Image.open(im['path']) as photo: ax.imshow(photo.convert('RGB'),extent=[0,im['width'],im['height'],0])
            chosen={f['gt_number']:f for f in selected if f['id']==ident}
            for i,b in enumerate(im['boxes'],1):
                hit=i in chosen;c='#D55E00' if hit else '#f2f2f2'
                ax.add_patch(Rectangle((b[0],b[1]),b[2]-b[0],b[3]-b[1],fill=False,edgecolor=c,lw=2 if hit else 1.2,ls='-' if hit else ':'))
                msg=f"GT{i}: FN {chosen[i]['missed_repeats']}/3" if hit else f'GT{i}'
                x=min(max(b[0],2),im['width']-125);y=min(max(b[1]-6,13),im['height']-4)
                ax.text(x,y,msg,color=c,fontsize=9.5,fontweight='bold',bbox=dict(facecolor='black',edgecolor='none',alpha=.82,pad=1.7))
            desc='; '.join(f"GT{g}: {chosen[g]['miss_seeds']}" for g in chosen)
            ax.set_title(im['file']+'\n'+desc,fontsize=10.2,pad=7)
            ax.set(xlim=(0,im['width']),ylim=(im['height'],0),aspect='equal')
        title=('Original448: 9 targets in 8 images missed in all3 repeats' if persistent else 'Original448: 6 targets in 6 images missed in only1 or2 repeats')
        fig.suptitle(title,fontsize=16,y=.976)
        fig.text(.5,.925,'Seeds 26 / 42 / 2026; each target evaluated with its entire date group held out.',ha='center',fontsize=10.5)
        fig.text(.5,.034,'Orange solid: selected missed GT, numbered from1. White dotted: other provided GT. Full original RGB photos.\nNo predictions drawn in this sheet. Score >=0.30; strict IoU >0.50. Post-result exhaustive list, not a new blind test.',ha='center',fontsize=10.3,linespacing=1.5)
        issues=audit_layout(fig);assert not any(level=='FAIL' for level,_ in issues),issues
        layout.append(dict(name=name,issues=issues))
        assert not (OUT/(name+'.png')).exists()
        export_figure(fig,str(OUT/name),formats=('png','pdf','svg'),size_inches=size,dpi=300,tight=False,grayscale_preview=False)
        plt.close(fig)
        with Image.open(OUT/(name+'.png')) as im: im.convert('L').save(OUT/(name+'_grayscale.png'),dpi=(300,300))
        exports += [ent(OUT/(name+s)) for s in ('.png','.pdf','.svg','_grayscale.png')]
    save_json('layout_audit.json',layout)
    img_data={ident:'data:image/jpeg;base64,'+base64.b64encode(Path(im['path']).read_bytes()).decode() for ident,im in ims.items()}
    template=(OUT/'gallery_template.html').read_text(encoding='utf-8')
    html=template.replace('__DATA__',json.dumps(d,ensure_ascii=False).replace('</','<\\/')).replace('__IMAGES__',json.dumps(img_data))
    with (OUT/'index.html').open('x',encoding='utf-8') as f:f.write(html)
    lines=['# 当前各版本F1及漏检图片','',
        '主表只比较同一39张历史真实图、45个已有框、28个日期组上的6个真实框微调版本。固定score≥0.3、NMS=0.3、严格IoU>0.5；每图使用排除了整日期组训练的OOF预测。每个微调seed先池化全部39图的TP/FP/FN，F1=2TP/(2TP+FP+FN)，最后平均3个seed的F1；不平均foldF1。',
        '', '三seed共享各版本固定预训练源，不是3次独立预训练；历史图已多次用于开发，不能当新事件盲测。图片数与目标数不同，一张图可以只漏其中一个目标。',
        '', '| 版本 | 平均F1 ± 微调seed SD（百分点） | precision均值 | recall均值 | 三次合计TP/FP/FN | 三次均漏目标 / 图 | 任一次漏过目标 / 图 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for s in d['summaries']:
        lines.append(f"| {s['version'].upper()} {s['label']} | {s['mean_f1']*100:.2f}% ± {s['sample_sd_f1']*100:.2f} | {s['mean_precision']*100:.2f}% | {s['mean_recall']*100:.2f}% | {s['tp_sum']}/{s['fp_sum']}/{s['fn_sum']} | {s['persistent_missed_targets']}/{s['persistent_missed_images']} | {s['any_seed_missed_targets']}/{s['any_seed_missed_images']} |")
    lines += ['', '三次合计只方便比较错误次数：135个GT计分记录来自同45个目标重复3seed，不是135个独立目标。SD仅描述微调重复差异，不是独立事件置信区间。',
              '', '## 每个seed的完整结果','', '| 版本 | seed | TP | FP | FN（目标） | 有FN的图片 | Precision | Recall | F1 |','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in d['seeds']:
        lines.append(f"| {r['version'].upper()} | {r['seed']} | {r['tp']} | {r['fp']} | {r['fn']} | {r['images_with_FN']} | {r['precision']*100:.2f}% | {r['recall']*100:.2f}% | {r['f1']*100:.2f}% |")
    lines += ['', 'V1与V2是不同预训练源的平行对照；V3沿用V2源并在真实微调时保留原合成几何回放；V4在V3基础上将真实整图输入224提高到448。V5、V6分别独立对照V4，V6没有叠加V5增强。复用的对照权重不是新的独立模型。',
        '', '## 最近三个版本逐目标漏检频次','', '数字0/1/2/3表示该目标在3次微调中漏掉的次数；GT编号为每张图中已有框的1起始序号。只列至少一个近期版本漏过的目标。完整6版本、每个seed的清单见gt_miss_frequency.csv与gt_by_seed.csv。',
        '', '| 原图 | GT编号 | 原448 V4 | 增强 V5 | 路径配对 V6 |','|---|---:|---:|---:|---:|']
    keys=sorted({(r['file'],r['id'],r['gt_number']) for r in freq if r['version'] in ('v4','v5','v6') and r['missed_repeats']>0})
    for fn,ident,gn in keys:
        vals=[next(r['missed_repeats'] for r in freq if r['version']==v and r['id']==ident and r['gt_number']==gn) for v in ('v4','v5','v6')]
        lines.append(f"| [{fn}]({Path(ims[ident]['path']).as_posix()}) | {gn} | {vals[0]} | {vals[1]} | {vals[2]} |")
    lines += ['', '## FN具体意味着什么','', '| 事后诊断：同45框重复3seed | V4原448 | V5增强 | V6路径配对 |','|---|---:|---:|---:|']
    labels=[('low_score_iou_compatible','已有IoU合格raw候选，最高合格分数不足0.3'),('output_center_inside_but_iou_failed','已输出框中心在GT内，但IoU不合格'),('raw_center_inside_but_iou_failed','raw候选中心在GT内，但IoU不合格且无该目标合格输出'),('no_raw_center_or_iou_compatible','raw-top10既无中心落GT内也无IoU合格框'),('competition_or_nms','有高于阈值的IoU合格raw候选但被竞争/NMS等影响')]
    for detail,label in labels:
        vv=[sum(r['version']==v and r['missed'] and r['detail']==detail for r in d['gt_rows']) for v in ('v4','v5','v6')]
        lines.append(f'| {label} | {vv[0]} | {vv[1]} | {vv[2]} |')
    lines += ['', '这五类互斥，分别加总为37、36、47次FN。中心在GT内是较宽松的事后位置线索，不是涡旋识别正确的充分证明；raw-top10不含合格框不等于完全没有响应。这里没有改模型、分数阈值或主指标。输出框IoU不足时，可能同时记为FP和FN，符合目标检测计分。',
        '', '## 固定预测、不同IoU的描述性对比','', '以下只改变计分容差，不改变预测，不从中挑选主结果。',
        '', '| 版本 | IoU>0.1 F1 | IoU>0.3 F1 | IoU>0.5 F1 | IoU>0.7 F1 |','|---|---:|---:|---:|---:|']
    with (OUT/'iou_series.csv').open(encoding='utf-8-sig',newline='') as f: ir=list(csv.DictReader(f))
    for v in ('v1','v2','v3','v4','v5','v6'):
        vv=[sum(float(r['f1']) for r in ir if r['version']==v and float(r['strict_iou'])==t)/3 for t in (.1,.3,.5,.7)]
        lines.append('| '+v.upper()+' | '+' | '.join(f'{x*100:.2f}%' for x in vv)+' |')
    lines += ['', '## 图片查看','', '[可切换六版本与三个seed的完整离线漏检图库](index.html)。原始RGB嵌入页面，不依赖外部网络。点击任一图片可比较六版本；橙色实线为当前seed漏检GT，青色实线为匹配GT，蓝色虚线为实际输出框。可勾选查看被0.3分数阈值挡下的IoU合格raw候选，候选仅供GT事后诊断。',
        '', '原448三次均漏的8张图（9个目标；仅画GT，不画预测）：', '', f'![原448三次均漏目标]({(OUT/"persistent_misses_v4.png").as_posix()})',
        '', '原448偶发漏检的6张图（6个目标）：', '', f'![原448偶发漏检目标]({(OUT/"occasional_misses_v4.png").as_posix()})',
        '', '## 更早的仅合成迁移版本：单独列示','', '在真实框微调之前，G0A0/G1A0/G0A1/G1A1四组（seed2026、score0.3）在同39图45框上的真实定位TP均为0，FN均45，F1均0；全部39张图都存在漏检。对应合成锁定测试F1分别为91.82%、93.33%、92.35%、92.06%，不可把合成指标当真实定位指标。该阶段没有真实框微调，和主表训练条件不同。',
        '', '来源：通用视觉与形态迁移_20261018/reports/首轮结果报告.md。主表不混入早期PPCAM的弱监督分类热图、开发/确认折或几何干预指标，因为训练与评估任务不同。',
        '', '## 核验与文件','', '本次没有训练或模型前向。读取702条既有OOF记录，以单独连续xyxy IoU及GT-bitmask匹配重算每条TP计数，核对原始一对一匹配及FN目标身份，18个seed汇总与源CSV一致；39个原始文件SHA、框坐标/编号/日期fold一致。完整输入SHA见source_binding.json，展示代码与数据签名见presentation_binding.json。',
        '', '源表：version_summary.csv、version_seed_metrics.csv、gt_miss_frequency.csv、gt_by_seed.csv、iou_series.csv。静态图仅按既有结果穷举筛选，不冒称评估前预选病例；模型性能及新事件泛化尚不能由此提高或证明。']
    legacy_report=OUT.parents[2]/'通用视觉与形态迁移_20261018/reports/首轮结果报告.md'
    assert legacy_report.is_file()
    assert 'TP均为0' in legacy_report.read_text(encoding='utf-8')
    save_json('legacy_zero_shot_reference.json',dict(source=ent(legacy_report),scope='Historical report reference, separate from six real-label OOF versions.'))
    with (OUT/'各版本F1与漏检图片.md').open('x',encoding='utf-8') as f:f.write('\n'.join(lines)+'\n')
    env=dict(os.environ)
    env['PATH']=os.pathsep.join(p for p in env['PATH'].split(os.pathsep) if Path(p).is_dir())
    exe=Path(r'C:\Program Files\MiKTeX\miktex\bin\x64\pdffonts.exe')
    fonts=[]
    for name,_,_,_ in groups:
        p=subprocess.run([str(exe),str(OUT/(name+'.pdf'))],capture_output=True,text=True,encoding='utf-8',errors='replace',env=env)
        (OUT/(name+'_pdffonts.stdout.txt')).write_text(p.stdout,encoding='utf-8')
        (OUT/(name+'_pdffonts.stderr.txt')).write_text(p.stderr,encoding='utf-8')
        assert p.returncode==0 and 'Type 3' not in p.stdout and 'Type3' not in p.stdout
        assert p.stdout.splitlines()[2:] and all(re.search(r'\byes\s+yes\s+yes\b',x) for x in p.stdout.splitlines()[2:] if x.strip()),p.stdout
        fonts.append(dict(pdf=ent(OUT/(name+'.pdf')),actual_pdffonts=p.stdout,no_Type3=True))
    checker=Path(r'C:\Users\DeepLearningGroup\.codex\skills\math-modeling\tools\figure\scripts\check_figure.py')
    env['PATH']=str(exe.parent)+os.pathsep+env['PATH']
    check=subprocess.run([sys.executable,'-B',str(checker),*[e['path'] for e in exports],'--strict','--min-dpi','300'],capture_output=True,text=True,encoding='utf-8',errors='replace',env=env)
    (OUT/'strict_export_audit.stdout.txt').write_text(check.stdout,encoding='utf-8')
    (OUT/'strict_export_audit.stderr.txt').write_text(check.stderr,encoding='utf-8')
    assert check.returncode==0,(check.stdout,check.stderr)
    save_json('export_audit.json',dict(status='PASS_PROGRAMMATIC_EXPORTS_ACTUAL_PDFFONTS',files=exports,fonts=fonts,strict_exit_code=0,actual_visual_review_still_required=4))
    print(json.dumps(dict(report=str(OUT/'各版本F1与漏检图片.md'),gallery=str(OUT/'index.html'),static_color_gray_views=4,source_records=702,model_forwards=0),ensure_ascii=False))


if __name__=='__main__':main()
