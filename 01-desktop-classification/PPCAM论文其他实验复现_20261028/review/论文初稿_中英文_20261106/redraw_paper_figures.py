"""Original editable vector figures, using the supplied decks only as style references."""
from pathlib import Path
import base64,hashlib,html,json,shutil
import numpy as np
import win32com.client
R=Path(__file__).resolve().parent;P=R.parents[1];O=R/'figures_v2';O.mkdir(exist_ok=True);(O/'assets').mkdir(exist_ok=True)
B=P/'B方案_云端完整消融_20261104/aurora_b_cloud'
D=P/'review/354图_105模型综合评估_20261106/run_20261106_153704_008732'
read=lambda p:json.loads(Path(p).read_text(encoding='utf-8'))
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
C={'ink':'263342','line':'536271','blue':'DCEAF4','blue2':'8FB5D1','navy':'385C85','violet':'EAE3F2','purple':'9A82B4','green':'E7F0DE','gold':'FAECD3','orange':'D9B46F','gray':'ECEFF1','white':'FFFFFF','pink':'F5E2E1','red':'C8544A'}
class Scene:
    def __init__(self,name,lang,h=790):self.name=name;self.lang=lang;self.w=1400;self.h=h;self.items=[]
    def rect(self,x,y,w,h,fill='white',stroke='line',lw=1,dash=False):
        self.items.append(dict(kind='rect',x=x,y=y,w=w,h=h,fill=C.get(fill,fill) if fill else None,stroke=C.get(stroke,stroke) if stroke else None,lw=lw,dash=dash))
    def poly(self,pts,fill,stroke='line',lw=1):self.items.append(dict(kind='poly',pts=pts,fill=C.get(fill,fill),stroke=C.get(stroke,stroke),lw=lw))
    def line(self,pts,color='ink',lw=1.7,arrow=True,dash=False):self.items.append(dict(kind='line',pts=pts,stroke=C.get(color,color),lw=lw,arrow=arrow,dash=dash))
    def text(self,x,y,w,h,t,size=19,bold=False,align='center',color='ink',italic=False):self.items.append(dict(kind='text',x=x,y=y,w=w,h=h,t=t,size=size,bold=bold,align=align,color=C.get(color,color),italic=italic))
    def image(self,x,y,w,h,p):self.items.append(dict(kind='image',x=x,y=y,w=w,h=h,path=str(p)))
    def circle(self,x,y,d,fill='white',t=None):
        self.items.append(dict(kind='ellipse',x=x,y=y,w=d,h=d,fill=C[fill],stroke=C['ink'],lw=1.4,dash=False))
        if t:self.text(x,y-1,d,d,t,24)
    def block(self,x,y,w,h,t,fill='blue',size=20):self.rect(x,y,w,h,fill);self.text(x+4,y+2,w-8,h-4,t,size)
    def panel(self,x,y,w,h,label,fill=None):
        self.rect(x,y,w,h,fill or 'white','line',1,dash=True);self.text(x+15,y+10,w-25,29,label,24,True,'left')
    def stack(self,x,y,w=62,h=80,fill='blue',grid=True):
        for dx,dy in [(16,-12),(8,-6),(0,0)]:self.rect(x+dx,y+dy,w,h,fill,'line',.9)
        if grid:
            for j in range(1,4):self.line([(x+j*w/4,y),(x+j*w/4,y+h)],'blue2',.65,False)
            for i in range(1,4):self.line([(x,y+i*h/4),(x+w,y+i*h/4)],'blue2',.65,False)
    def matrix(self,x,y,n=5,cell=8,fill='blue'):
        palette=['EDF3F8','DBE8F3','ADC7DF','6F9BC5','385C85'] if fill=='blue' else ['F3EFF8','E1D7ED','C5B3DC','A58AC5','775C9B']
        for i in range(n):
            for j in range(n):self.rect(x+j*cell,y+i*cell,cell,cell,palette[(i*3+j*2)%5],'white',.4)
    def lock(self,x,y):
        self.rect(x,y+8,16,15,'navy',None);self.line([(x+4,y+8),(x+4,y),(x+12,y),(x+12,y+8)],'navy',2.1,False)
    def svg(self):
        a=[f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="190mm" height="{190*self.h/self.w:.3f}mm" viewBox="0 0 {self.w} {self.h}">','<defs><marker id="arrow" markerWidth="7" markerHeight="7" refX="6" refY="3.5" orient="auto"><path d="M0,0 L7,3.5 L0,7 Z" fill="#263342"/></marker></defs>']
        for v in self.items:
            k=v['kind']
            if k in ['rect','ellipse']:
                shape='rect' if k=='rect' else 'ellipse';pos=f'x="{v["x"]}" y="{v["y"]}" width="{v["w"]}" height="{v["h"]}"' if k=='rect' else f'cx="{v["x"]+v["w"]/2}" cy="{v["y"]+v["h"]/2}" rx="{v["w"]/2}" ry="{v["h"]/2}"'
                fill='#'+v['fill'] if v['fill'] else 'none';stroke='#'+v['stroke'] if v['stroke'] else 'none'
                a.append(f'<{shape} {pos} fill="{fill}" stroke="{stroke}" stroke-width="{v["lw"]}"'+(' stroke-dasharray="6 4"' if v.get('dash') else '')+'/>')
            elif k in ['line','poly']:
                pts=' '.join(f'{x},{y}' for x,y in v['pts']);tag='polyline' if k=='line' else 'polygon';fill='none' if k=='line' else '#'+v['fill']
                a.append(f'<{tag} points="{pts}" fill="{fill}" stroke="#{v["stroke"]}" stroke-width="{v["lw"]}"'+(' marker-end="url(#arrow)"' if v.get('arrow') else '')+(' stroke-dasharray="6 4"' if v.get('dash') else '')+'/>')
            elif k=='image':
                p=Path(v['path']);mime='image/png' if p.suffix=='.png' else 'image/jpeg';s=base64.b64encode(p.read_bytes()).decode();a.append(f'<image x="{v["x"]}" y="{v["y"]}" width="{v["w"]}" height="{v["h"]}" xlink:href="data:{mime};base64,{s}"/>')
            else:
                lines=v['t'].split('\n');lh=v['size']*1.15;y=v['y']+(v['h']-len(lines)*lh)/2+v['size']*.88;x=v['x'] if v['align']=='left' else v['x']+v['w']/2
                for n,t in enumerate(lines):a.append(f'<text x="{x}" y="{y+n*lh}" font-family="Arial,Microsoft YaHei,SimSun,sans-serif" font-size="{v["size"]}" font-weight="{"bold" if v["bold"] else "normal"}" font-style="{"italic" if v["italic"] else "normal"}" text-anchor="{"start" if v["align"]=="left" else "middle"}" fill="#{v["color"]}">{html.escape(t)}</text>')
        (O/(self.name+'.svg')).write_text('\n'.join(a)+'\n</svg>',encoding='utf-8')

def prepare_assets():
    manifest=read(B/'data/manifest.json');seen=set();rr=[]
    for r in manifest:
        if r['domain']=='synthetic' and r['split']=='train' and r.get('label')==1 and r['parent_group_id'] not in seen:
            seen.add(r['parent_group_id']);rr.append(r)
    assert len(rr)==3
    assets=[]
    for i,r in enumerate(rr):
        src=B/r['image'];dest=O/'assets'/f'synthetic_{i+1}.png';shutil.copyfile(src,dest);assets.append((dest,r))
    real=D/'data/images/target_T0001.jpg';shutil.copyfile(real,O/'assets/real_T0001.jpg')
    pred=read(D/'data/models/B11_seed26.json')[0];assert pred['key']=='target_T0001'
    return assets,O/'assets/real_T0001.jpg',pred

def arch(lang,real,pred):
    zh=lang=='zh';tr=lambda a,b:a if zh else b;s=Scene('architecture_'+lang,lang)
    s.text(25,8,1350,35,tr('Qwen–PSAM：完整特征旁路与残差结构适配','Qwen–PSAM: native-feature bypass and residual pattern adaptation'),28,True,'left')
    s.panel(25,57,1350,355,tr('(a) 网络总览','(a) Network overview'))
    s.image(43,155,119,119,real);s.text(38,285,130,48,tr('真实极光图像','Real aurora\nimage'),20)
    s.line([(164,214),(195,214)])
    s.rect(195,133,125,154,'gray');s.lock(249,146);s.text(205,178,105,88,tr('Qwen\n视觉编码器','Qwen\nvisual\nencoder'),20,True);s.text(185,297,145,48,tr('冻结视觉先验','Frozen\nvisual prior'),18)
    s.line([(320,214),(355,214)]);s.stack(355,167,62,90);s.text(331,275,130,55,'F\n14 × 14 × 2560',16)
    s.line([(435,214),(716,214)]);s.text(470,174,220,30,tr('完整特征旁路','Full-width bypass'),20)
    s.line([(455,214),(455,324),(488,324)]);s.block(488,296,190,56,tr('残差 PSAM','Residual PSAM'),'violet',22)
    s.line([(678,324),(730,324),(730,228)]);s.text(684,343,89,28,'ΔF',20,False,'center',italic=True);s.circle(716,200,28,'white','+')
    s.line([(744,214),(780,214)]);s.stack(780,175,51,77);s.text(785,267,60,26,'G',20,False,'center',italic=True)
    s.line([(814,170),(814,115),(963,115)]);s.block(963,92,142,46,tr('独立图像分类','Image\nclassifier'),'green',20)
    s.line([(1105,115),(1224,115)]);s.block(1224,95,132,40,tr('分类概率','Class probability'),'green',17)
    s.line([(846,214),(878,214)]);s.block(878,176,76,76,tr('局部\n细化','Local\nrefine'),'blue',20)
    s.line([(954,214),(969,214),(969,181),(983,181)]);s.line([(969,214),(969,257),(983,257)])
    s.block(983,158,112,46,'Objectness','gold',19);s.block(983,234,112,46,tr('框回归','Box\nregression'),'gold',19)
    s.line([(1095,181),(1112,181),(1112,214),(1127,214)]);s.line([(1095,257),(1112,257),(1112,214)],arrow=False)
    s.block(1127,177,80,74,tr('单框\n解码','Single-box\ndecoder'),'pink',19);s.line([(1207,214),(1224,214)])
    s.image(1232,155,119,119,real);b=pred['prediction_box'];s.rect(1232+b[0]/440*119,155+b[1]/440*119,(b[2]-b[0])/440*119,(b[3]-b[1])/440*119,None,'red',2.2)
    s.text(1216,286,150,48,tr('至多1个框\n允许空输出','At most one box\nEmpty allowed'),19)
    s.text(405,367,590,28,tr('无 S 分支；不进行 P × S 热图乘法','No S branch and no P × S heatmap gate'),19,False,'center')
    s.panel(25,435,850,302,tr('(b) 残差 PSAM 内部','(b) Inside the residual PSAM'),'white')
    s.stack(48,535,43,73);s.text(40,622,65,30,'F',20,italic=True)
    s.line([(107,571),(133,571)])
    s.poly([(133,517),(194,540),(194,603),(133,626)],'blue');s.text(134,539,57,64,'LN\n1 × 1',19);s.text(115,650,105,44,'2560 → 128',18)
    s.line([(194,571),(245,571)])
    s.rect(245,484,370,209,'violet','purple',1.2,True);s.text(262,492,335,28,'PPBlock × 2',22,True)
    s.block(265,534,103,63,tr('空间\n注意力','Spatial\nattention'),'blue',20);s.block(387,534,103,63,tr('通道\n注意力','Channel\nattention'),'violet',20);s.block(512,534,83,63,'FFN','green',21)
    s.line([(368,565),(387,565)]);s.line([(490,565),(512,565)])
    s.matrix(295,615,5,9,'blue');s.matrix(415,615,5,9,'purple');s.text(511,614,84,47,'r = 128\nheads = 4',18)
    s.line([(615,571),(656,571)]);s.poly([(656,540),(716,517),(716,626),(656,603)],'blue');s.text(656,548,60,48,'1 × 1',19)
    s.text(625,650,125,46,tr('零初始化升维','Zero-init up\nprojection'),18)
    s.line([(716,571),(772,571)]);s.stack(772,535,43,73,'violet');s.text(763,622,76,30,'ΔF',20,italic=True)
    s.panel(902,435,473,302,tr('(c) 辅助模式约束','(c) Auxiliary pattern supervision'),'white')
    s.stack(926,525,45,64);s.text(922,604,65,27,'H',20,italic=True);s.line([(986,558),(1018,558)])
    s.block(1018,532,109,52,tr('模式读出','Pattern\nreadout'),'violet',19);s.circle(1150,543,28,'white','+');s.line([(1127,558),(1150,558)]);s.line([(1178,558),(1217,558)])
    s.matrix(1217,527,7,9,'purple');s.text(1213,604,75,28,'P',22,italic=True)
    s.line([(1164,499),(1164,543)],'purple',1.7,True,True);s.text(1037,477,250,30,tr('PSAM 注意力先验','PSAM attention prior'),18,color='purple')
    s.text(928,654,420,54,tr('仅约束训练与提供可视化\n不参与最终框门控','Training constraint and visualization\nNot a gate for box decoding'),19)
    s.text(25,749,1350,28,tr('灰：冻结视觉编码器     蓝／紫：可训练结构修正     金：定位读出     特征与注意力矩阵为示意','Gray: frozen encoder   Blue/purple: trainable structural correction   Gold: localization heads   Tensors/matrices are schematic'),17)
    return s

def training(lang,assets,real):
    zh=lang=='zh';tr=lambda a,b:a if zh else b;s=Scene('training_'+lang,lang,790)
    s.text(25,8,1350,35,tr('合成空间监督 → 真实图像级弱监督适配','Synthetic spatial supervision → real image-level adaptation'),28,True,'left')
    s.panel(25,60,642,622,tr('(a) 合成预训练 · 20 epochs','(a) Synthetic pretraining · 20 epochs'))
    s.panel(733,60,642,622,tr('(b) 真实适配 · 100 epochs','(b) Real adaptation · 100 epochs'))
    for i,(p,r) in reversed(list(enumerate(assets))):s.image(48+i*13,145-i*11,125,125,p)
    s.text(40,293,171,67,tr('ChatGPT 辅助\n程序渲染假图','ChatGPT-assisted\nprocedural rendering'),20)
    s.line([(202,211),(246,211)])
    s.rect(246,137,177,175,'gray','line',1);s.lock(323,148);s.text(255,181,159,48,tr('Qwen\n视觉编码器','Qwen\nvisual encoder'),20,True);s.block(265,240,139,51,'PSAM + heads','violet',20)
    s.line([(423,211),(461,211)]);s.stack(461,175,55,75,'blue');s.text(444,273,101,49,tr('分类＋定位','Class +\nlocalization'),19)
    s.line([(667,211),(733,211)]);s.text(660,145,80,53,tr('参数\n传递','Transfer\nweights'),17)
    s.image(753,148,121,121,real);s.text(740,289,147,46,tr('真实极光图像','Real aurora images'),20)
    s.line([(879,211),(926,211)]);s.rect(926,137,177,175,'gray','line',1);s.lock(1003,148);s.text(935,181,159,48,tr('Qwen\n视觉编码器','Qwen\nvisual encoder'),20,True);s.block(945,240,139,51,'PSAM + heads','violet',20)
    s.line([(1103,211),(1140,211)]);s.stack(1140,175,55,75);s.text(1122,273,119,49,tr('分类＋定位','Class +\nlocalization'),19)
    s.text(42,365,587,32,tr('合成标注直接提供空间监督','Synthetic annotations supply spatial targets'),22,True,'left')
    # Explicit source annotation icons are generated targets, not real labels.
    s.block(52,423,77,42,'0 / 1','green',24);s.line([(144,444),(197,444)]);s.text(204,416,397,55,tr('图像类别 → 分类损失','Image labels → classification loss'),20,False,'left')
    p,r=assets[0];s.image(52,483,77,77,p);b=r['boxes'][0];s.rect(52+b[0]/440*77,483+b[1]/440*77,(b[2]-b[0])/440*77,(b[3]-b[1])/440*77,None,'red',1.8)
    s.line([(144,522),(197,522)]);s.text(204,494,398,55,tr('生成框 → 中心＋框回归损失','Generated boxes → center + box losses'),20,False,'left')
    targets=np.load(B/'data/targets.npz',allow_pickle=False)['mask_curve'][r['index']]
    for i in range(14):
        for j in range(14):
            v=targets[i,j];s.rect(52+j*5.5,584+i*5.5,5.5,5.5,'purple' if v==1 else 'gray' if v==-1 else 'white',None,.1)
    s.line([(144,622),(197,622)]);s.text(204,592,398,55,tr('局部曲线掩膜 → 辅助 P 损失','Local curve masks → auxiliary P loss'),20,False,'left')
    s.block(754,374,596,72,tr('真实标签：分类损失 + presence 约束\n不使用真实框或真实掩膜','Real labels: classification + presence\nNo real boxes or masks'),'green',22)
    s.line([(1014,374),(1014,315)],'navy',1.8,True)
    s.rect(754,470,596,176,'gold','orange',1.1,True)
    s.image(772,506,94,94,assets[0][0]);s.text(880,485,448,51,tr('合成回放 · 每步 8 张','Synthetic replay · 8 images per update'),22,True)
    s.text(880,545,448,64,tr('继续使用类别、生成框与曲线掩膜\n提供持续的合成空间约束','Retain labels, generated boxes and masks\nMaintain synthetic spatial constraints'),20)
    s.line([(1350,550),(1360,550),(1360,335),(1087,335),(1087,313)],'orange',1.9,True,True)
    s.text(28,702,1344,57,tr('两个阶段使用同一网络：B11 冻结 Qwen，训练 PSAM 与任务头。\n合成图由用户描述及人工形态参考设计，非真实观测；不是逐张调用图像生成模型。','Same network in both stages: B11 freezes Qwen and trains PSAM/task heads.\nSynthetic images follow user descriptions and morphology references; not observations or individually generated AI images.'),19)
    return s

def rgb(h):return int(h[:2],16)+256*int(h[2:4],16)+65536*int(h[4:],16)
def style(sh,v):
    if v.get('fill'):sh.Fill.Visible=-1;sh.Fill.Solid();sh.Fill.ForeColor.RGB=rgb(v['fill'])
    else:sh.Fill.Visible=0
    if v.get('stroke'):sh.Line.Visible=-1;sh.Line.ForeColor.RGB=rgb(v['stroke']);sh.Line.Weight=v.get('lw',1);sh.Line.DashStyle=4 if v.get('dash') else 1
    else:sh.Line.Visible=0
def render_ppt(scenes):
    app=win32com.client.DispatchEx('PowerPoint.Application');app.DisplayAlerts=1;p=app.Presentations.Add(WithWindow=0)
    try:
        p.PageSetup.SlideWidth=1400;p.PageSetup.SlideHeight=790
        for scene in scenes:
            slide=p.Slides.Add(p.Slides.Count+1,12);slide.FollowMasterBackground=0;slide.Background.Fill.ForeColor.RGB=rgb('FFFFFF')
            for v in scene.items:
                k=v['kind']
                if k in ['rect','ellipse']:
                    sh=slide.Shapes.AddShape(1 if k=='rect' else 9,v['x'],v['y'],v['w'],v['h']);style(sh,v)
                elif k=='poly':
                    pts=v['pts'];ff=slide.Shapes.BuildFreeform(0,*pts[0])
                    for q in pts[1:]+[pts[0]]:ff.AddNodes(0,0,*q)
                    sh=ff.ConvertToShape();style(sh,v)
                elif k=='line':
                    for n,(a,b) in enumerate(zip(v['pts'][:-1],v['pts'][1:])):
                        if a==b:continue
                        sh=slide.Shapes.AddLine(*a,*b);sh.Line.ForeColor.RGB=rgb(v['stroke']);sh.Line.Weight=v['lw'];sh.Line.DashStyle=4 if v.get('dash') else 1
                        if v.get('arrow') and n==len(v['pts'])-2:sh.Line.EndArrowheadStyle=3
                elif k=='image':slide.Shapes.AddPicture(v['path'],0,-1,v['x'],v['y'],v['w'],v['h'])
                else:
                    sh=slide.Shapes.AddTextbox(1,v['x'],v['y'],v['w'],v['h']);tf=sh.TextFrame
                    for side in ['MarginLeft','MarginRight','MarginTop','MarginBottom']:setattr(tf,side,0)
                    tf.AutoSize=0;tf.WordWrap=0;tf.VerticalAnchor=3;tr=tf.TextRange;tr.Text=v['t'];tr.Font.Name='Arial';tr.Font.NameFarEast='Microsoft YaHei';tr.Font.Size=v['size'];tr.Font.Bold=-1 if v['bold'] else 0;tr.Font.Italic=-1 if v['italic'] else 0;tr.Font.Color.RGB=rgb(v['color']);tr.ParagraphFormat.Alignment=1 if v['align']=='left' else 2
                    sh.Left=v['x'];sh.Top=v['y'];sh.Width=v['w'];sh.Height=v['h']
                    if callable(globals().get('TEXT_FORMATTER')):TEXT_FORMATTER(tr,v)
            slide.Export(str(O/(scene.name+'.png')),'PNG',2800,1580)
            print('Rendered '+scene.name,flush=True)
        p.SaveAs(str(O/'Qwen_PSAM_架构与训练_可编辑.pptx'),24)
        p.SaveAs(str(O/'all_figures.pdf'),32)
    finally:p.Close();app.Quit()

def main():
    assets,real,pred=prepare_assets();scenes=[]
    for lang in ['en','zh']:scenes.extend([arch(lang,real,pred),training(lang,assets,real)])
    for s in scenes:
        (O/(s.name+'.scene.json')).write_text(json.dumps(dict(width=s.w,height=s.h,items=s.items),ensure_ascii=False,indent=2),encoding='utf-8')
        s.svg()
    render_ppt(scenes)
    import sys
    sys.path.insert(0,str(R.parent/'354图_105模型综合评估_20261106/tool_deps'))
    from pypdf import PdfReader,PdfWriter
    reader=PdfReader(O/'all_figures.pdf');assert len(reader.pages)==4
    for page,s in zip(reader.pages,scenes):
        w=PdfWriter();w.add_page(page)
        with (O/(s.name+'.pdf')).open('wb') as f:w.write(f)
    receipt=dict(status='FIGURES_READY',style_references=['001.pptx slide2','003.pptx slide1','012.pptx slide1','015.pptx slide1'],reference_files_modified=False,new_optimization=0,new_inference=0,real_example=dict(key=pred['key'],image_sha256=sha(real),model='B11_seed26',prediction_box=pred['prediction_box']),synthetic_examples=[dict(id=r['id'],image_sha256=sha(p),source_image_sha256=r['image_sha256']) for p,r in assets],matrices_and_feature_tensors='schematic; not measured activations',figures=[s.name for s in scenes])
    (O/'figure_receipt.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8')
if __name__=='__main__':main()
