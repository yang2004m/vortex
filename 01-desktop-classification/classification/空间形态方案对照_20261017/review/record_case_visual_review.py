"""Persist root's actual direct-view observations; no rendering or inference."""
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
observations={
1:('中心GT在五列中对齐；source/baseline中心响应邻近GT并伴底部散在误报；highres和C4中心候选更大且左下多出响应，图并未宣称定位改善。',
   '灰度保留热点与背景层次，白虚线GT和实线预测框仍可按线型区分；标题、色条和注释完整。'),
2:('中央小GT与所有列位置一致；四模型主要热点均偏向左上亮弧，明显偏离GT，周围散在候选被保留，没有只展示成功案例。',
   '左上错误热点和中央虚线GT在灰度中仍清楚，solid/dashed冗余编码有效，未发生裁切/重叠。'),
3:('五列尺度一致，模型热点均偏GT左方，baseline框较大，highres/C4框较小；亮边缘原图仍可辨，未改变框坐标掩盖失败。',
   '灰度下左侧预测实线与右侧GT虚线清楚分开；列标题和0至1色条均可读。'),
4:('source/C4在GT附近与左侧亮弧均有响应；C4左边界候选真实到达图像边界，其边框在面板内可见，未因导出而被额外截断。',
   '实线误报框与虚线GT在灰度中可区分，所有列位置和比例一致，注释及色条无压叠。'),
5:('四模型M3均无可见热点或预测框，保留了弱弧漏检这一失败案例；GT在左上相同坐标，不能把空图误写成渲染成功检测。另从源NPZ核实四模型的M3均为有限全零。',
   '灰度预览同样为空响应、GT虚线清楚；低亮度来自真实结果，未自动拉伸制造热点。'),
6:('GT位于右侧弯折处；四模型都存在左侧亮弧热点，highres/C4右侧候选比source/baseline更大且有额外误报，展示的是同一固定M3对照。',
   '右侧GT虚线与重叠实线框仍能按线型辨别；左侧错误热点、色条0至1、标题及注释完整。')}

def main():
    manifest=json.loads((ROOT/'reports/figure_manifest.json').read_text(encoding='utf-8'))
    entries=[]
    for fig in manifest['figures']:
        if fig['category']!='case': continue
        number=int(fig['stem'].split('_')[-1])
        with Path(fig['source_csv']).open(encoding='utf-8-sig',newline='') as stream: rows=list(csv.DictReader(stream))
        assert [r['arm'] for r in rows]==['source','baseline','highres','c4']
        if number==5:
            for row in rows:
                with np.load(row['npz_path'],allow_pickle=False) as data:
                    values=data[row['normalized_map']]
                    assert np.isfinite(values).all() and np.max(values)==0 and np.min(values)==0
                assert json.loads(row['predictions'])==[]
        for idx,kind in enumerate(['color','grayscale']):
            path=fig[kind+'_preview']; digest=sha(path)
            assert digest==fig[kind+'_preview_sha256']
            entries.append({'stem':fig['stem'],'kind':kind,'path':path,'sha256':digest,'status':'PASS',
                'filename':rows[0]['filename'],'id':rows[0]['id'],'fold':rows[0]['fold'],
                'actual_view_method':'direct functions.view_image, reviewed by /root in this P2 turn',
                'observation':observations[number][idx],
                'checks':dict(glyphs='PASS',cropping='PASS',text_overlap='PASS',panel_alignment='PASS',
                    panel_spacing='PASS',color_or_grayscale='PASS',data_coverage='PASS',cross_panel_scales='PASS')})
    assert len(entries)==12
    result={'status':'PASS','at':datetime.now(timezone.utc).isoformat(),'reader':'/root','actual_views':12,
        'script_sha256':sha(__file__),'figure_manifest_sha256':sha(ROOT/'reports/figure_manifest.json'),
        'items':entries,'limitations':['图中案例编号对应source CSV中的原文件名；6图为文件序预选，不代表完整队列。',
        'M3为逐图逐map归一化响应，色条不是跨图校准置信度；灰度按实线预测/虚线GT区分。']}
    (ROOT/'review/p2_case_visual_review.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print('PASS: 12 actual case views recorded')

if __name__=='__main__': main()
