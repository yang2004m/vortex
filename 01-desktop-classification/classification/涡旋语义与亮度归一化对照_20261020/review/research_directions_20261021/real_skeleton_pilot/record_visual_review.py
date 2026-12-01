"""Persist observations after the root agent actually opened all ten PNG views."""
from datetime import datetime, timezone
from pathlib import Path
from real_core import dump, sha

ROOT=Path(__file__).resolve().parent
path=ROOT/'review'/'actual_visual_review.json'
if path.exists():
    raise RuntimeError('Existing visual observations retained')
case_notes={
 'case_01_N20080120G055940':dict(
    color='已实际打开。中央旧框内宽亮半口形可见；E0保留一条主要C形弯曲及左侧接入，并有小分叉；E1在同一亮团给出多枝/近环连接，与E0拓扑不同。整图还提取顶部饱和亮源及外围亮弧，不能按曲线存在判断为涡旋。文字、虚线框、上下排坐标对应可读，没有裁切。',
    gray='已实际打开灰度图。中央C形点线和E1多枝轮廓在放大图中仍可辨，虚线框可与点线分开；整图细线偏淡，需结合彩色和下排细节核对。脚注与x轴标签间隔较紧但没有重叠裁切。'),
 'case_02_N20091126G065140':dict(
    color='已实际打开。主体长亮弧两方法均保留。E0下半视场另有锯齿/碎枝；旧框放大区E0为横向主线加向下分叉，E1出现多个三角/环状接续及邻近纤维连接。源图宽亮曲线并不提供唯一可证实的中心线组织，无法宣布这些闭合连接正确。各面板尺度与同一框一致。',
    gray='已实际打开灰度图。标题、坐标、虚线框正常；旧框内两种骨架差异在放大区可见，整图E1细线较淡。颜色缺失不会混淆方法，因为方法分列标明；不据灰度全图细线单独判断语义。'),
 'case_03_N20080111G052920':dict(
    color='已实际打开。两个旧框均包含被提取的线；E0沿亮带连贯并在左亮团形成分叉/折返，E1在两个亮团内形成三角或环状局部结构。宽亮区的分段和分叉组织依赖提取器，存在骨架不能证明两个目标的卷曲均完整保留。下排同时展示两框，不是重新裁剪提取。',
    gray='已实际打开灰度图。两框位置、上下排坐标与原图一致，数字和面板文字清晰；细骨架在浅色亮团上可读，在暗背景上较淡。E1闭合轮廓与E0较开放的分叉仍可从细节比较。'),
 'case_04_N20080128G173840':dict(
    color='已实际打开。原图为斜向多条亮纤维；两方法均沿亮条提线，旧框内E0偏长Y形接续，E1增加侧枝及近闭合多边结构。可见曲线属性有提取基础，但不能从这些结果确定哪条跨分支路径才是目标卷曲。图中没有把长弧自动标为涡旋；坐标与虚线框可核对。',
    gray='已实际打开灰度图。亮纤维上的点线和虚线框可辨，E1附加接续在细节区可见；整图线较细。标题、面板编号、像素量纲一致，无数据出界或文字裁切。')}
views=[]
for stem,notes in case_notes.items():
    for kind,suffix in [('color',''),('gray','_grayscale')]:
        file='figures/'+stem+suffix+'.png'
        views.append(dict(file=file,sha256=sha(ROOT/file),actually_opened=True,
                          observation=notes[kind],layout_status='readable_with_faint_whole_field_line_note',
                          semantic_success='not_confirmed_no_skeleton_truth'))
for suffix,kind in [('', 'color'),('_grayscale','gray')]:
    file='figures/repeatability'+suffix+'.png'
    views.append(dict(file=file,sha256=sha(ROOT/file),actually_opened=True,
                      observation=('已实际打开'+('彩色' if kind=='color' else '灰度')+
                       '散点图。三面板分别gamma0.7、gamma1.3、噪声0.01，均为39点；点集中右上且有重叠，源CSV保留全部点。坐标0..1一致，灰虚线为相等线。第三面板多数点在虚线上方。标题/脚注明确是3像素重复性而非检测F1，无显著性标注。文字完整，灰度下单一数据类别仍可辨。'),
                      layout_status='PASS_readable',semantic_success='not_a_semantic_figure'))
dump(path,dict(
    reviewer='root agent, same author; actual tools.view_image inspection',
    recorded_utc=datetime.now(timezone.utc).isoformat(),actually_opened_color_and_grayscale=True,
    independent=False,views=views,
    checklist=dict(glyphs='PASS',text_clipping='PASS',overlap='PASS_with_tight_but_separate_footer',
                   panel_alignment='PASS',coordinate_scales='PASS_whole_and_posthoc_detail_labeled',
                   grayscale='Readable in detail views; whole-field fine lines faint; use color and detail jointly',
                   boxes='All are old annotations displayed only; do not supply curve truth',
                   no_selected_success_case_claim=True),
    overall_conclusion='真实整图可以提取到可拟合的弯曲线段，但当前硬骨架的连接和分叉组织仍不够可靠，不能把它当作唯一确定的形态真值直接接到理想骨架分类器上。提取可用性有基础，真实涡旋语义与跨分支路径仍待验证。',
    scientific_findings=[
      'E1的gamma0.7整图像素重复性中位数约0.944，但端点重复性仅约0.632；像素位置稳定没有保证连接组织稳定。E0同项约0.934/0.626。',
      '在预选N20080120G055940中，E0给出主要C形曲线，E1对同一宽亮团产生更复杂的多枝/近环组织；N20080111G052920及N20080128G173840也存在明显方法间拓扑差异。没有曲线真值，不能直接给这些连接判对错。',
      '两方法45个旧框都非空，但分别有19/45和18/45没有达到半框对角线长度的未分叉轨迹。该指标只是碎片/分叉代理，不是漏检数；框内有线也不等于有正确涡旋结构。',
      '传统提取仍会响应整图外围长亮弧、宽亮团和饱和亮源；几何表示必须保留不确定性，不能把所有提到的线自动视为目标证据。',
      '圆弧拟合覆盖了采样点，但在容差1像素下E0的217/1809条、E1的163/1423条路径在某些原骨架顶点超差。最大分别1.659和1.322像素；不能把采样点保证冒称整条连续骨架保证。'],
    recommended_next_step='若继续，优先做一个有界的“多候选曲线与连接置信度”验证：保留稠密脊线响应、局部方向和若干可选接续，不在预处理阶段强制指定唯一骨架；在合成结构中检验分叉/缺口/噪声下的正确接续，再用少量真实曲线复核及既有图级标签/框约束检验迁移。该建议是待验证假设，不是已证明的新算法；当前不启动新训练。'))
print('ACTUAL_VISUAL_OBSERVATIONS_SAVED: 10 previously opened views; no expert semantic labels created')
