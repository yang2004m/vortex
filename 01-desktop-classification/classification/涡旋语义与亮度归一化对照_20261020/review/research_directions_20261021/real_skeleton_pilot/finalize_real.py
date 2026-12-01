import json
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from PIL import Image
from real_core import METHODS, dump, sha

ROOT=Path(__file__).resolve().parent


def exports():
    figs=ROOT/'figures'; review=ROOT/'review'; review.mkdir(exist_ok=True)
    pdfs=sorted(figs.glob('*.pdf'))
    if len(pdfs)!=5 or len(list(figs.glob('*.svg')))!=5 or len(list(figs.glob('*.png')))!=10:
        raise AssertionError('Expected 5figures x PNG/PDF/SVG and grayscale PNG')
    check=Path(r'C:\Users\DeepLearningGroup\.codex\skills\math-modeling\tools\figure\scripts\check_figure.py')
    files=sorted(p for p in figs.iterdir() if p.suffix in ('.png','.pdf','.svg'))
    result=subprocess.run([sys.executable,'-B',str(check),*[str(p) for p in files],'--strict'],capture_output=True,timeout=60)
    (review/'strict_figure_audit.log').write_bytes(result.stdout+result.stderr)
    font_tool=Path(r'C:\Program Files\MiKTeX\miktex\bin\x64\pdffonts.exe')
    font_rows=[]
    for p in pdfs:
        f=subprocess.run([str(font_tool),str(p)],capture_output=True,timeout=30)
        output=f.stdout.decode('utf-8','replace')+f.stderr.decode('utf-8','replace')
        (review/(p.stem+'_pdffonts.txt')).write_text(output,encoding='utf-8')
        has_type3=bool(re.search(r'\bType\s*3\b',output,re.I))
        font_rows.append(dict(file=p.name,exit_code=f.returncode,type3=has_type3,
                              nonempty_font_table=len(output.strip().splitlines())>2,pdf_sha256=sha(p)))
    png_rows=[]
    for p in figs.glob('*.png'):
        with Image.open(p) as im:
            dpi=im.info.get('dpi',(0,0))
            png_rows.append(dict(file=p.name,width=im.width,height=im.height,dpi=list(dpi),sha256=sha(p)))
            if min(dpi)<299:
                raise AssertionError('PNG DPI below300')
    passed=result.returncode==0 and all(r['exit_code']==0 and not r['type3'] and r['nonempty_font_table'] for r in font_rows)
    dump(review/'exports_audit.json',dict(status='PASS' if passed else 'FAIL',strict_checker_exit=result.returncode,
                                         strict_checker_source_sha256=sha(check),pdffonts_path=str(font_tool),
                                         actual_pdffonts_executed=True,pdf_records=font_rows,png_records=png_rows,
                                         total_exports=20,expected_svg_photograph_raster_warning=True,
                                         actual_visual_QA_not_replaced=True))
    if not passed:
        raise AssertionError('Export audit failed; retained logs')
    print(json.dumps(dict(status='EXPORTS_PASS',pdfs=5,actual_pdffonts=True,type3=False,exports=20)))


def finalize():
    out=ROOT/'results'; review=ROOT/'review'
    status=json.loads((out/'status.json').read_text(encoding='utf-8'))
    if status['status']!='computations_complete_pending_actual_visual_QA':
        raise AssertionError('Unexpected pipeline state')
    p=json.loads((ROOT/'protocol.json').read_text(encoding='utf-8'))
    for name,expected in p['frozen_files'].items():
        if sha(ROOT/name)!=expected:
            raise AssertionError('Frozen file changed')
    if sha(p['original_binding']['path'])!=p['original_binding']['sha256'] or sha(p['fitting']['source'])!=p['fitting']['source_sha256']:
        raise AssertionError('Old source binding changed')
    ea=json.loads((review/'exports_audit.json').read_text(encoding='utf-8'))
    if ea['status']!='PASS': raise AssertionError('Export QA incomplete')
    visual=json.loads((review/'actual_visual_review.json').read_text(encoding='utf-8'))
    if len(visual['views'])!=10 or not visual['actually_opened_color_and_grayscale']:
        raise AssertionError('Actual visual QA incomplete')
    for record in visual['views']:
        if sha(ROOT/record['file'])!=record['sha256']:
            raise AssertionError('Visually reviewed image changed')
    numeric=json.loads((out/'local_numeric_audit.json').read_text(encoding='utf-8'))
    if not numeric['status'].startswith('PASS'): raise AssertionError('Numeric audit incomplete')
    s=json.loads((out/'summary.json').read_text(encoding='utf-8'))['methods']
    table=['| 方法 | gamma0.7整图重复性中位数 | gamma1.3 | 轻微噪声 | 无骨架的旧框 | 无半框对角线长轨迹的旧框 |',
           '|---|---:|---:|---:|---:|---:|']
    for method in METHODS:
        r=s[method]; v=r['whole_repeatability']
        table.append(f"| {method} | {v['gamma07']['median']:.3f} | {v['gamma13']['median']:.3f} | {v['noise001']['median']:.3f} | "
                     f"{r['box_support']['empty']}/45 | {r['box_support']['no_half_diag_trace']}/45 |")
    graph_table=['| 方法 | 骨架像素中位数 | 连通分量中位数 | 分叉团中位数 | 长度≥8轨迹中位数 |', '|---|---:|---:|---:|---:|']
    dense_table=['| 方法 | 容差 | 合格轨迹拟合数 | 原始骨架顶点超容差的轨迹 | 原始顶点最大误差(px) |', '|---|---:|---:|---:|---:|']
    for method in METHODS:
        n=s[method]['nominal']
        graph_table.append(f"| {method} | {n['skeleton_pixels']['median']:.0f} | {n['components']['median']:.0f} | "
                           f"{n['branch_clusters']['median']:.0f} | {n['paths_length_ge8']['median']:.0f} |")
        for eps in ('1.0','2.0'):
            a=s[method]['fit'][eps]
            dense_table.append(f"| {method} | {eps} | {a['paths']} | {a['paths_with_dense_tolerance_violation']} | {a['dense_error']['maximum']:.3f} |")
    observations='\n'.join('- '+r for r in visual['scientific_findings'])
    case_links='\n'.join(f"- [{v['filename']}](figures/{next(q['file'].split('/')[-1] for q in visual['views'] if v['filename'].split('.')[0] in q['file'] and '_grayscale' not in q['file'])})" for v in p['selected_visual_cases'])
    report=f'''# 真实极光骨架可用性：首轮固定CPU检查

已完成39张历史真实图、45旧框、28日期的检查。不是新的独立测试，不是新模型训练，没有新的自然涡旋检测F1。数值复核及10个实际彩色/灰度视图已完成；结论来自同作者本地核验。

## 核心结论

{visual['overall_conclusion']}

{observations}

不能把先前合成理想骨架上的98.61%当作真实成绩。此轮甚至没有将那个六类程序分类器应用到真实图：类别语义及输入骨架条件均不相同。

## 固定规则

- 原生整图PIL灰度，未缩放、未GT裁剪；固定圆形视场半径0.47倍短边，用于排除视场边界。视场限制可能漏掉边缘结构，不能声称全图无遗漏。旧框内视场覆盖比例在源表中完整保存。
- 共同使用视场内p01/p99灰度归一化、sigma0.8轻微平滑。E0使用sigma12局部均值/方差与0.03方差下限，固定滞后阈值0.25/0.5；E1使用Sato亮脊线(sigma1/2/3)，按响应p99.5归一化，固定阈值0.15/0.35。
- 小于24像素的前景分量移除，再Zhang细化；没有闭运算、自动补线或连接断口。方法差异包含多个固定处理步骤，不把差异归因于单一因素，也不声称两者经过公平最优调参。
- 每图原图/gamma0.7/gamma1.3/灰度标准差0.01固定噪声，两方法共312次整图提取。灰度阈值未使用框或真实成绩调参。
- 8邻域图去除有正交路径时的对角捷径；每条边只走一次，分叉处分段，保留闭环、孤点和短片段。短于8像素的路径只不参加圆弧拟合，仍保留在图与统计里。
- 39张整图提取完成并签名锁定后，evaluate_real.py才读取分离的旧框文件，计算局部支持与稳定性代理指标。

## 重复性与局部支持

表中“重复性”是两次骨架在3原生像素容差下的双向匹配F1，两者都不是真值；高重复性可以是稳定地提取了错误亮弧。它不是极光检测F1，也不是曲线提取准确率。

{chr(10).join(table)}

“无半框对角线长轨迹”只说明该框没有一条足够长的未分叉路径，不是对象漏检数；分叉会切断路径，框内也可能存在无关的长亮弧。45框不提供真实骨架或曲线语义真值。所有框的semantic_retention保留unknown，未伪造成功标签。

整图图结构概况：

{chr(10).join(graph_table)}

此处39图来自28日期，45框和多个扰动高度相关。没有独立样本显著性检验，没有把312次处理当312个独立事件。

## 圆弧表示自身的损失

对两方法所有原图中长度≥8像素的路径进行有限圆弧拟合，仍使用先前锁定的候选图DP，采样间隔2、最多65点，容差1/2像素，最小半径2。所有拟合采样点均满足容差，但这不自动保证采样间的原骨架顶点也满足。

{chr(10).join(dense_table)}

因此分别记录两种问题：提取阶段可能删掉、切断或错误连接真实结构；表示阶段可能因采样上限及分段逼近再丢失已有骨架信息。后者可以用原骨架顶点数值核查，前者仍缺曲线真值，只能用稳定性和有限实际读图作可用性诊断。本轮没有为了消除超差记录而回调算法。

## 实际读图范围

预选4例，包含用户讨论的N20080120G055940及按源SHA选取的3个不同日期样例；不根据结果挑案例。每例上排原图/E0/E1整图，下排同一结果的旧框区域展示放大；放大只用于读图，不进入提取。另有1张重复性散点图；共5张彩色和5张灰度实际打开核对。不能将这4例的观察外推成全部45框的专家验收。

{case_links}

actual_visual_review.json记录每个视图的实际观察与最终SHA。图中照片本来是栅格，SVG保留可编辑文字/骨架点并嵌入原照片，不声称整图完全矢量。20个导出文件通过严格格式检查，5份PDF实际执行MiKTeX pdffonts，无Type3字体。

## 本地数值核验与复现

312张骨架的图重建、156次实际输入变换SHA、90行框内支持、270行局部重复性记录已核对。8个预选原图/方法骨架进行了完整提取重放，未冒称全部312次提取重放。{numeric['arc_path_fit_records_rechecked']}条拟合事务、{numeric['pieces_rechecked']}段及所有原骨架顶点误差已复核。所有提取缓存及原实验binding签名通过，旧代码/权重/标注和旧F1保留。

源数据位于results/graph_metrics.csv、whole_repeatability.csv、box_support_proxies.csv、box_repeatability.csv、arc_metrics.csv及maps/*.npz。冻结规则在protocol.json，复现签名在复现清单.json。本轮CPU约{status['cpu_seconds']:.1f}秒；没有GPU或新深度训练。

## 下一步的依据与停止点

{visual['recommended_next_step']}

本轮到此停止，未启动参数搜索、真实分类器、学习式骨架提取器或新GPU训练，也未恢复图库/自动化。下一次学习实验需要单独冻结比较、语义定义及评价规则，不能把这里的代理指标优化当作真实涡旋识别改善。

传统算法接口依据：[scikit-image Sato官方文档](https://scikit-image.org/docs/0.24.x/api/skimage.filters.html#skimage.filters.sato)、[细化官方文档](https://scikit-image.org/docs/0.24.x/api/skimage.morphology.html#skimage.morphology.skeletonize)。使用它们作可用性检查，不主张这些算法是本项目创新。
'''
    (ROOT/'真实骨架可用性报告.md').write_text(report,encoding='utf-8')
    decision=dict(status='complete_local_real_skeleton_pilot_only',conclusion=visual['overall_conclusion'],
                  real_detection_f1=None,new_model_trained=False,independent_acceptance=False,
                  next_step=visual['recommended_next_step'],automatic_continuation=False,
                  source_protocol_sha256=sha(ROOT/'protocol.json'))
    dump(out/'decision.json',decision)
    status.update(status='complete_local_real_skeleton_pilot_only',actual_visual_views=10,
                  exports_audited=20,actual_pdffonts_pdfs=5,independent=False)
    dump(out/'status.json',status)
    files={str(f.relative_to(ROOT)).replace('\\','/'):dict(sha256=sha(f),bytes=f.stat().st_size)
           for f in ROOT.rglob('*') if f.is_file() and f.name!='复现清单.json'}
    if sum(v['bytes'] for v in files.values())>p['limits']['bytes']:
        raise AssertionError('Artifact budget exceeded')
    dump(ROOT/'复现清单.json',dict(status='complete_local_real_skeleton_pilot_only',files=files,
                                written_utc=datetime.now(timezone.utc).isoformat(),manifest_self_hash_excluded=True,
                                old_binding_unchanged=True,neural_updates=0,actual_visual_views=10,independent=False))
    print(json.dumps(dict(status='COMPLETE_LOCAL_REAL_SKELETON_PILOT',files=len(files),visual_views=10)))


if __name__=='__main__':
    if sys.argv[1:]==['--exports']: exports()
    elif sys.argv[1:]==['--finalize']: finalize()
    elif sys.argv[1:]==['--verify']:
        m=json.loads((ROOT/'复现清单.json').read_text(encoding='utf-8'))
        for name,value in m['files'].items():
            if sha(ROOT/name)!=value['sha256'] or (ROOT/name).stat().st_size!=value['bytes']:
                raise AssertionError('Final manifest differs: '+name)
        print(json.dumps(dict(status='MANIFEST_PASS',files=len(m['files']))))
    else: raise SystemExit('Use --exports, --finalize, or --verify')
