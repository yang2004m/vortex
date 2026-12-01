"""Project-specific appearance vocabulary for similarity retrieval."""

VERSION='morphology-2'
TAXONOMY={
 'F01':dict(name='螺旋内卷',family='inward',family_name='同中心内卷',
            definition='外弧、弯头和内收末端围绕同一局部暗隙组织，可辨别向内卷入的路径。',
            bend='单心内卷'),
 'F02':dict(name='钩状卷头',family='return',family_name='单次钩回或回折',
            definition='亮脊端部明显钩回，弯头旁有短返回段；完整同中心螺旋尚未清楚展开。',
            bend='端部钩回'),
 'F03':dict(name='C/U形回折',family='return',family_name='单次钩回或回折',
            definition='两侧亮段经一个弯头折回，围出开口暗隙，整体接近 C 或 U 形。',
            bend='单次回折'),
 'F04':dict(name='S形双弯',family='opposite',family_name='反向双弯',
            definition='连续两次反向、较圆滑的弯折，暗隙在亮带两侧交替开口。',
            bend='圆滑反向双弯'),
 'F05':dict(name='Z形折返',family='opposite',family_name='反向双弯',
            definition='亮段经相对较尖或较急的两个反向折点连接，整体接近 Z/N 形。',
            bend='较急反向折返'),
 'F06':dict(name='多重波褶',family='multiple',family_name='多段弯折或交叠',
            definition='选区内可见重复的波峰、波谷或多个折回单元，局部弯折超过一个简单双弯。',
            bend='多段重复弯折'),
 'F07':dict(name='复合交叠',family='multiple',family_name='多段弯折或交叠',
            definition='多条亮脊靠近、分叉或交叠，难以用一条简单 C/S/Z 路径概括。',
            bend='多脊复合'),
 'F08':dict(name='团块弥散',family='diffuse',family_name='团块或连接不清',
            definition='发光主要呈团块、宽亮片或弥散结构，细亮脊连接不够清楚。',
            bend='线状连接不清'),
 'F09':dict(name='近平直/平行弧',family='arc',family_name='近平直或平行结构',
            definition='选区主要由近直亮脊或相邻平行弧构成，明显回卷连接尚未显现。',
            bend='近直或平行'),
 'F00':dict(name='形态不清',family='unclear',family_name='形态难判',
            definition='受弱对比、过小尺寸或模糊影响，无法稳定区分亮脊连接形态。',
            bend='无法稳定判读'),
}
TYPES={code:spec['name'] for code,spec in TAXONOMY.items()}

EXTENTS={
 'compact':('较紧凑','亮区长短轴比 < 1.65'),
 'moderate':('中等伸展','亮区长短轴比 1.65–2.30'),
 'elongated':('明显拉长','亮区长短轴比 ≥ 2.30'),
}
AXES={'横向':'horizontal','纵向':'vertical','左上—右下斜向':'diagonal_down','左下—右上斜向':'diagonal_up'}

def tag(code,name,group,source='geometry'):
    return dict(code=code,name=name,group=group,source=source)

def attributes(features,code,extra):
    spec=TAXONOMY[code]
    elong=features['foreground_elongation']
    extent='compact' if elong<1.65 else 'moderate' if elong<2.3 else 'elongated'
    axis=AXES[features['orientation']]
    width=extra['ridge_width_relative']
    width_bin='fine' if width<.065 else 'medium' if width<.14 else 'broad'
    widths={'fine':'相对细脊','medium':'中等宽脊','broad':'相对宽亮带'}
    contrast='weak' if features['contrast']<35 else 'medium' if features['contrast']<100 else 'strong'
    white='many' if features['saturation']>=.22 else 'some' if features['saturation']>=.05 else 'few'
    white_names={'many':'白亮覆盖较多','some':'局部白亮','few':'白亮覆盖较少'}
    levels={'weak':'低灰度对比','medium':'中等灰度对比','strong':'高灰度对比'}
    shape_tags=[tag('shape:'+code,spec['name'],'主形态','visual_reference'),
                tag('family:'+spec['family'],spec['family_name'],'形态家族','taxonomy'),
                tag('extent:'+extent,EXTENTS[extent][0],'伸展程度'),
                tag('axis:'+axis,features['orientation'],'主轴方向'),
                tag('bend:'+code,spec['bend'],'弯折方式','visual_reference'),
                tag('width:'+width_bin,widths[width_bin],'亮脊宽度'),
                tag('contrast:'+contrast,levels[contrast],'灰度对比'),
                tag('white:'+white,white_names[white],'白亮覆盖')]
    gap=extra.get('opening_gap') if code in ('F02','F03') else None
    if gap:
        shape_tags.append(tag('gap:'+gap,extra['opening_name']+'缺口估计','开口方向估计'))
    return shape_tags,dict(extent=extent,axis=axis,ridge_width=width_bin,
                           contrast=contrast,white_coverage=white,opening_gap=gap)
