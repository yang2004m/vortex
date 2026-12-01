import csv,json,zipfile,hashlib
from pathlib import Path
R=Path(__file__).parent;O=R/'中文参考版';C=O/'translation_cache.json';cache=json.loads(C.read_text(encoding='utf-8'))
en=[json.loads(x)for x in(R/'aurora_embedding_texts.jsonl').read_text(encoding='utf-8').splitlines()]
zh=(R/'zh_description_review.txt').read_text(encoding='utf-8').splitlines();assert len(zh)==len(en)==80
for a,b in zip(en,zh):cache[a['description']]=b
overrides={
'Curls are small-scale (<10 km) vortices embedded in auroral arcs':'卷曲是嵌入极光弧中的小尺度（<10 km）涡旋',
'folds are distorted arcs with an intermediate scale size':'褶皱是发生形变、具有中间尺度的极光弧',
'Vortex-like spiral forms embedded in auroral arcs.':'嵌入极光弧中的涡旋状螺旋形态。',
'Localized vortical deformations embedded in arcs; scale is not a single-frame pixel criterion.':'嵌入极光弧的局部涡旋状形变；物理尺度不能直接作为单帧像素判据。',
'Distorted auroral arcs; binary fold assignment needs an operational convention.':'发生形变的极光弧；褶皱的二分类归属需要事先约定操作性判据。',
'Fine curl structures at a multiple-arc boundary; multiple arcs can contain curls.':'多重极光弧边界处的细微卷曲结构；多重极光弧可以包含卷曲。',
'One or multiple extended bands; sharply defined edges in the classification definition.':'一条或多条延伸光带；该分类定义强调边缘轮廓清晰。',
'Large diffuse patches with fuzzy boundaries; absence of a vortex is an additional experiment-specific restriction.':'边界模糊的大型弥散斑块；不存在涡旋是本实验另加的限制，不能直接从原分类推得。',
'Diffuse aurora may be patchy, stripy or irregular; it is not necessarily spatially homogeneous.':'弥散极光可以呈斑块状、条带状或不规则状，并不一定在空间上均匀。',
'Hook-like structures occur in an observed spiral-formation sequence; an isolated hook need not prove a full spiral.':'在观测到的螺旋形成序列中出现钩状结构；单独的钩形并不必然证明存在完整螺旋。',
'Winding motion examined in a subset of time-resolved events.':'在部分具有时间分辨观测的事件中研究了卷绕运动。',
'FAC-sheet interpretation discussed; not inferable from a still image.':'文献讨论了场向电流片解释；无法仅凭静态图像推断。',
'Azimuthal propagation reported.':'文献报告了沿方位方向的传播。',
'ULF-wave connection proposed from multi-instrument observations.':'根据多仪器观测提出其与超低频波有关。',
'Pulsation and drifting are time-series properties.':'脉动和漂移属于需要时间序列确认的特征。',
'Possible precipitation and cold-plasma interpretations are discussed.':'文献讨论了粒子沉降及冷等离子体相关的可能解释。',
'Hook extension and turning precede spiral-arm formation.':'钩状结构的延伸和转折先于螺旋臂形成。',
'Constructive magnetic-fracture interpretation proposed.':'文献提出了建设性磁断裂解释。'
};cache.update(overrides);C.write_text(json.dumps(cache,ensure_ascii=False,indent=2),encoding='utf-8')
print('Updated core translations and glossary')
