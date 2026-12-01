"""Eight-page vector architecture atlas, with stable colors and embedded Chinese font."""
from pathlib import Path
import sys, json, hashlib, math, textwrap
BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE/'.pdf_tools'))
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A4,landscape
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor,Color
import fitz
from PIL import Image,ImageOps,ImageDraw,ImageFont

OUT=BASE/'六组架构图_PDF汇总'
OUT.mkdir(exist_ok=True)
PDF=OUT/'六组涡旋极光定位_架构与差异图册.pdf'
pdfmetrics.registerFont(TTFont('CJK','C:/Windows/Fonts/simhei.ttf'))
W,H=landscape(A4)
C={
 'base':('#596B7A','#F0F3F6','共用骨干 / 分类'),
 'qwen':('#0072B2','#E7F3FA','冻结Qwen前端'),
 's':('#D55E00','#FFF0E5','原S与P×S读出'),
 'p':('#00815E','#E3F5ED','P / PSAM结构线索'),
 'obj':('#8052A0','#F1EAF7','objectness / 框头'),
 'syn':('#A87500','#FFF5D6','合成阶段 / 回放')}
INK='#203247';MUTED='#5B6A7A'
cv=canvas.Canvas(str(PDF),pagesize=(W,H),pageCompression=1)
cv.setTitle('六组涡旋极光定位：架构与差异图册')
cv.setAuthor('项目实验架构整理')
cv.setSubject('A / C / A′ / C′ / B / Q；实际实现，颜色区分模块与监督差异')
layout=[]

def txt(x,y,s,size=10,color=INK,align='left'):
    cv.setFillColor(HexColor(color));cv.setFont('CJK',size)
    if align=='center':cv.drawCentredString(x,H-y-size*.82,s)
    elif align=='right':cv.drawRightString(x,H-y-size*.82,s)
    else:cv.drawString(x,H-y-size*.82,s)
    width=pdfmetrics.stringWidth(s,'CJK',size)
    left=x-width/2 if align=='center' else x-width if align=='right' else x
    assert left>=10 and left+width<=W-10,(s,left,width)

def rect(x,y,w,h,fill='#FFFFFF',stroke='#D7E0E8',radius=8,dash=False):
    cv.saveState();cv.setFillColor(HexColor(fill));cv.setStrokeColor(HexColor(stroke));cv.setLineWidth(.9)
    if dash:cv.setDash(4,2)
    cv.roundRect(x,H-y-h,w,h,radius,stroke=1,fill=1);cv.restoreState()

def box(x,y,w,h,lines,kind='base',size=10,dash=False):
    stroke,fill,_=C[kind];rect(x,y,w,h,fill,stroke,6,dash)
    if isinstance(lines,str):lines=[lines]
    leading=size*1.35;top=y+(h-len(lines)*leading)/2+1
    assert len(lines)*leading<h-3,(lines,h)
    for i,line in enumerate(lines):
        assert pdfmetrics.stringWidth(line,'CJK',size)<w-10,(line,w,size)
        txt(x+w/2,top+i*leading,line,size,align='center')
    layout.append({'page':cv.getPageNumber(),'box':list(lines),'kind':kind,'xywh':[x,y,w,h]})
    return (x,y,w,h)

def arrow(points,color='#718294',dash=False):
    cv.saveState();cv.setStrokeColor(HexColor(color));cv.setLineWidth(1.1)
    if dash:cv.setDash(3,2)
    p=cv.beginPath();p.moveTo(points[0][0],H-points[0][1])
    for x,y in points[1:]:p.lineTo(x,H-y)
    cv.drawPath(p)
    x,y=points[-1];a,b=points[-2];angle=math.atan2(y-b,x-a);l=5
    cv.setDash();cv.setFillColor(HexColor(color));p=cv.beginPath();p.moveTo(x,H-y)
    for theta in [angle-2.7,angle+2.7]:p.lineTo(x+l*math.cos(theta),H-(y+l*math.sin(theta)))
    p.close();cv.drawPath(p,fill=1,stroke=0);cv.restoreState()

def down(a,b):
    x=a[0]+a[2]/2;y=a[1]+a[3];x2=b[0]+b[2]/2;y2=b[1]
    mid=(y+y2)/2
    arrow([(x,y),(x,mid),(x2,mid),(x2,y2)])

def header(code,title,subtitle):
    txt(28,20,code,19,C['qwen'][0] if code=='Q' else INK)
    txt(75,20,title,19)
    txt(28,53,subtitle,9.5,MUTED)
    cv.setStrokeColor(HexColor('#D7E0E8'));cv.line(28,H-75,W-28,H-75)
    cv.bookmarkPage('p'+str(cv.getPageNumber()))
    cv.addOutlineEntry(code+' '+title,'p'+str(cv.getPageNumber()),level=0)

def footer():
    x=28
    for k in ['base','qwen','s','p','obj','syn']:
        rect(x,547,10,10,C[k][1],C[k][0],2)
        txt(x+14,547,C[k][2],8.3,MUTED);x+=132
    txt(28,573,'颜色表示模块类型与监督差异，不表示性能优劣；虚线框表示冻结。',8.2,MUTED)
    txt(W-28,573,f'{cv.getPageNumber():02d} / 08  ·  2026-11-04',8.2,MUTED,'right')
    cv.showPage()

def wrap(s,width,size):
    out=[];line=''
    for ch in s:
        if pdfmetrics.stringWidth(line+ch,'CJK',size)>width:
            out.append(line);line=ch
        else:line+=ch
    if line:out.append(line)
    return out

def notes(title,items):
    x,y,w,h=586,94,228,338
    rect(x,y,w,h,fill='#F8FAFC')
    txt(x+13,y+13,title,11)
    cur=y+42
    for label,body,kind in items:
        txt(x+13,cur,label,10,C[kind][0]);cur+=18
        for ln in wrap(body,w-26,9.2):txt(x+13,cur,ln,9.2);cur+=14
        cur+=12
    assert cur<y+h-4,cur

def timeline(source=False,method='A'):
    txt(28,451,'训练流程',10.5)
    if source:
        label=['合成20轮：仅类别'] if method in ['C','C′'] else ['合成20轮：框＋掩膜＋类别']
        a=box(105,446,270,42,label,'syn',10)
        b=box(410,446,403,42,['本次source final20 → 真实类别100轮'],'base',10)
        arrow([(375,467),(410,467)])
        detail='C：真实lr=3e-5；C′：真实lr=1e-4；两者均无合成回放。' if method in ['C','C′'] else '真实每批8张＋合成回放8张；真实只用类别/presence，框与掩膜损失来自合成回放。'
    else:
        a=box(105,446,708,42,['无合成阶段 → 真实类别100轮 → 固定final100出图'],'base',10)
        detail='A′另有图像级presence损失；A/Q使用类别CE。每张图均至多一个框，允许空输出。'
    txt(28,504,detail,8.8,MUTED)
    txt(28,522,'所有组均未使用真实框训练；不按F1或人工看图结果回选权重。',8.8,MUTED)

def original_graph(q=False):
    x,w=45,515
    if not q:
        a=box(x,94,w,37,['440×440灰度 → patch22 → 20×20×512'],'base')
        b=box(x,153,w,39,['加入CLS/位置编码 → 8层空间/通道耦合骨干'],'base')
        down(a,b);start=b
    else:
        a=box(x,90,w,38,['官方Qwen视觉前端：冻结；输出2560×14×14'],'qwen',10,True)
        b=box(x,145,w,38,['LayerNorm＋Linear 2560→512；新197位置编码'],'base',9.6)
        start=box(x,200,w,38,['保留原PPCAM 8层耦合模块：任务部分可训练'],'base',9.6)
        down(a,b);down(b,start)
    branch_y=232 if not q else 270
    p=box(45,branch_y,238,48,['P：耦合注意力汇总','patch→patch入向关联'],'p',9.7)
    s=box(322,branch_y,238,48,['S：原3×3两类卷积','正类S用于热图'],'s',9.7)
    down(start,p);down(start,s)
    if not q:
        cls=box(330,310,222,31,['S全局平均 → 类别CE'],'base',9.5)
        down(s,cls)
        r=box(45,365,515,34,['R = ReLU(P × S正类)'],'s',10)
        arrow([(164,280),(164,351),(302,351),(302,365)])
        arrow([(441,280),(570,280),(570,352),(302,352),(302,365)])
        out=box(45,414,515,24,['逐图min-max / 阈值>0.2 / 最大连通域单框'],'base',9)
        down(r,out)
    else:
        cls=box(325,340,230,30,['S全局平均 → 类别CE'],'base',9)
        down(s,cls)
        r=box(45,389,515,39,['R=ReLU(P×S正类) → min-max → 最大连通域单框'],'s',9.4)
        arrow([(164,318),(164,378),(302,378),(302,389)])
        arrow([(441,318),(570,318),(570,378),(302,378),(302,389)])

def nos_graph():
    a=box(45,94,515,37,['440灰度 → 原PPCAM骨干；F：512×20×20'],'base')
    p=box(45,153,150,57,['P：耦合注意力','detach停止梯度','除均值、截断0—2'],'p',9)
    corr=box(215,153,160,57,['Correction(F)','深度卷积/GN/Tanh'],'p',9)
    full=box(395,153,165,57,['完整F旁路','骨干仍可训练'],'base',9.5)
    down(a,p);down(a,corr);down(a,full)
    g=box(45,244,515,36,['G = F ＋ tanh(γ) × Correction(F) × 相对P'],'p',10)
    down(p,g);down(corr,g);down(full,g)
    o=box(45,309,242,46,['1×1 objectness头','有效网格20×20'],'obj',10)
    cl=box(322,309,238,46,['独立分类：均值/LN/Linear','图像BCE'],'base',9.6)
    down(g,o);down(g,cl)
    pre=box(45,383,242,45,['presence：log-mean-exp','0.5×图像级BCE'],'obj',9.5)
    out=box(322,383,238,45,['objectness热图取框','无S / 无框回归头'],'obj',9.6)
    down(o,pre)
    arrow([(287,332),(304,332),(304,374),(441,374),(441,383)])

def b_graph():
    a=box(45,89,515,37,['官方Qwen视觉编码器冻结；F：2560×14×14'],'qwen',10,True)
    p=box(45,153,330,61,['LN → 1×1降到128 → 2个PPBlock','1×1升回2560，升维层初始为0'],'p',9.5)
    full=box(402,153,158,61,['完整F旁路','不压缩主通道'],'base',9.5)
    down(a,p);down(a,full)
    g=box(45,246,515,33,['G = F ＋ γ×残差PSAM修正'],'p',10)
    down(p,g);down(full,g)
    local=box(45,306,340,32,['局部深度卷积 / GroupNorm / GELU'],'base',9.3)
    cls=box(416,306,144,62,['独立整图分类','不门控最终框'],'base',9.1)
    down(g,local);down(g,cls)
    o=box(45,370,103,42,['objectness','候选打分'],'obj',9)
    bb=box(163,370,103,42,['框回归','中心/宽高'],'obj',9)
    pp=box(281,370,104,42,['辅助P','形态监督'],'p',9)
    down(local,o);down(local,bb);down(local,pp)
    txt(45,426,'取最高分有效框；objectness≥0.3；不使用P×S。',9.1,MUTED)

# Page 1: six small, directly comparable architecture cards.
header('01','六组架构总览','按实际运行实现整理；相同颜色始终表示同一类模块。每组的监督方式见卡片底部。')
cards=[('A','原版PPCAM / 真实类别','native','真实类别100；无合成'),
       ('C','原版PPCAM / 合成→真实','native','合成类别20 → 真实100'),
       ('Q','Qwen前端＋原PPCAM','q','真实类别100；无合成'),
       ('A′','去S PPCAM / 真实类别','nos','真实类别＋presence 100'),
       ('C′','去S PPCAM / 合成→真实','nos','合成类别20 → 真实100'),
       ('B','Qwen＋PSAM＋定位头','b','合成框/掩膜20 → 真实100＋回放')]
for i,(code,name,kind,stage) in enumerate(cards):
    x=28+(i%3)*267;y=92+(i//3)*215;w=250
    rect(x,y,w,199)
    txt(x+11,y+10,code+'  '+name,10.5)
    if kind=='native':
        a=box(x+12,y+36,226,30,['原像素骨干：20×20×512'],'base',9)
        p=box(x+12,y+81,103,29,['P结构图'],'p',9)
        s=box(x+135,y+81,103,29,['S类别图'],'s',9)
        down(a,p);down(a,s)
        r=box(x+12,y+125,226,30,['P×S → 最大连通域单框'],'s',9)
        down(p,r);down(s,r)
    elif kind=='nos':
        a=box(x+12,y+36,226,30,['原像素骨干：20×20×512'],'base',9)
        p=box(x+12,y+81,226,29,['完整F＋P轻量软修正'],'p',9)
        r=box(x+12,y+125,226,30,['objectness取框；无S、无框头'],'obj',8.8)
        down(a,p);down(p,r)
    elif kind=='q':
        a=box(x+12,y+36,226,30,['冻结Qwen → 2560×14×14'],'qwen',9,True)
        p=box(x+12,y+81,226,29,['映射到512＋原8层耦合模块'],'base',8.8)
        r=box(x+12,y+125,226,30,['保留P×S → 最大连通域单框'],'s',8.8)
        down(a,p);down(p,r)
    else:
        a=box(x+12,y+36,226,30,['冻结Qwen → 完整2560维特征'],'qwen',9,True)
        p=box(x+12,y+81,226,29,['完整F旁路＋低秩残差PSAM'],'p',8.8)
        r=box(x+12,y+125,226,30,['objectness＋框回归；无S'],'obj',9)
        down(a,p);down(p,r)
    txt(x+12,y+172,stage,8.5,C['syn'][0] if code in ['B','C','C′'] else MUTED)
txt(28,527,'共同输出：同100张真实图的单框与热图。框/掩膜只用于B的合成数据；六组真实阶段均不读真实框。',9,MUTED)
footer()

header('A','原版PPCAM：真实类别弱监督','灰色：原图像骨干与分类；绿色：P结构线索；橙色：保留的S与P×S定位读出。')
original_graph()
notes('本组的核心特征',[
 ('从头训练','整个PPCAM随机初始化；34,096,642个可训练参数。','base'),
 ('S保留','两类S图全局平均后做类别CE。定位图用正类S，不是类别差分。','s'),
 ('P不是人工轮廓','汇总8层、各头的耦合patch入向关联；不是简单取CLS一行。','p'),
 ('空间监督缺失','只给整图标签；没有框、掩膜、P损失或检测头。','base')])
timeline(method='A');footer()

header('C','原版PPCAM：合成类别预训练 → 真实微调','架构与A相同；金色标出新增的合成阶段。合成图虽有框和掩膜，本组不读取它们。')
original_graph()
notes('与A的不同点',[
 ('新增合成阶段','相同随机初态，先用1536张合成训练图的类别标签训练20轮。','syn'),
 ('阶段交接','保留本次source final20模型，重新建立真实阶段优化器。','base'),
 ('真实学习率不同','A真实初始lr=1e-4；C为3e-5。两组不是只差预训练。','base'),
 ('S及取框规则不变','仍用P×S取最大连通域；真实阶段无合成回放。','s')])
timeline(True,'C');footer()

header('A′','去S PPCAM：完整特征＋轻量P修正','绿色：新增软修正；紫色：objectness；原二维S头与P×S被移除，但仍有图像分类。')
nos_graph()
notes('与A的不同点',[
 ('不再以P×S画图','完整F始终可用，P只调节修正项；不把原特征硬性裁掉。','p'),
 ('分类与定位分开读出','分类BCE＋0.5×presence BCE；presence只用图像标签。','obj'),
 ('明确没有框头','objectness热图归一化后取最大连通域；没有框回归监督。','obj'),
 ('骨干仍可训练','detach只作用于额外P先验计算；F路径照常反向传播。','base')])
timeline(method='A′');footer()

header('C′','去S PPCAM：合成类别预训练 → 真实微调','架构与A′相同；金色标出合成阶段。两阶段均为图像级监督，均不读取框或掩膜。')
nos_graph()
notes('与A′ / C的不同点',[
 ('相对A′','额外合成类别＋presence训练20轮；模型参数来自本次新训练。','syn'),
 ('保持去S架构','完整特征、P修正、objectness与独立分类头均与A′一致。','p'),
 ('不加合成框监督','C′刻意不使用合成框/掩膜；同样没有框回归头。','obj'),
 ('真实lr与原C不同','C′真实lr=1e-4，与A′一致；原C为3e-5。无合成回放。','base')])
timeline(True,'C′');footer()

header('B','冻结Qwen＋残差PSAM＋objectness / 框头','蓝色：官方冻结特征；绿色：可训练残差PSAM；紫色：定位头；金色：合成定位监督与回放。')
b_graph()
notes('与其他五组的关键差异',[
 ('保留完整2560维旁路','低秩128分支只学习修正；任务模块约111万参数，Qwen不更新。','p'),
 ('合成空间监督','中心打分＋框回归＋类别＋辅助P掩膜；只有本组使用合成框。','syn'),
 ('真实阶段合成回放','真实类别＋presence；继续用合成定位损失约束框头。','syn'),
 ('不等于原生P图','辅助P含可学习pattern与CLS耦合注意力项；不与S相乘。','p')])
timeline(True,'B');footer()

header('Q','冻结Qwen前端＋原版PPCAM：保留S','蓝色替换原像素前端；原8层耦合模块仍保留并训练。橙色S及P×S读出继续使用。')
original_graph(True)
notes('与A / B的不同点',[
 ('相对A：换视觉前端','官方Qwen冻结，输出14×14×2560；在线编码增强后的图像。','qwen'),
 ('不是完整2560维旁路','用LN＋Linear映射到512，再进入原8层PPCAM耦合模块。','base'),
 ('相对B：保留S','没有objectness/框头；只用真实类别CE，没有合成预训练。','s'),
 ('任务堆栈仍较大','35,060,226个可训练参数，另有约4.15亿冻结视觉参数。','base')])
timeline(method='Q');footer()

header('08','差异矩阵与读图边界','比较不同模块、监督和读出流程；颜色不能用来判断哪种方法更好。')
heads=['比较项目','A','C','A′','C′','B','Q']
rows=[
 ('视觉前端',['原PPCAM','原PPCAM','原PPCAM','原PPCAM','冻结Qwen','冻结Qwen'],['base']*4+['qwen']*2),
 ('任务网格',['20×20','20×20','20×20','20×20','14×14','14×14'],['base']*6),
 ('原二维S / P×S',['保留','保留','移除','移除','移除','保留'],['s','s','obj','obj','obj','s']),
 ('结构使用方式',['原耦合P','原耦合P','P软修正','P软修正','残差PSAM','原耦合P'],['p']*6),
 ('合成20轮',['无','仅类别','无','类别/presence','框/掩膜/类别','无'],['base','syn','base','syn','syn','base']),
 ('真实100轮',['类别CE','类别CE','类别/presence','类别/presence','类别＋合成回放','类别CE'],['base']*4+['syn','base']),
 ('框回归头',['无','无','无','无','有','无'],['base']*4+['obj','base']),
 ('最终单框',['P×S连通域','P×S连通域','obj连通域','obj连通域','obj最高分框','P×S连通域'],['s','s','obj','obj','obj','s']),
 ('真实初始lr',['1e-4','3e-5','1e-4','1e-4','3e-5','1e-4'],['base']*6)]
x=28;y=94;cw=[105]+[113]*6;rh=33
for j,label in enumerate(heads):
    xx=x+sum(cw[:j]);rect(xx,y,cw[j],32,'#E9EFF5','#D6E0E9',0);txt(xx+cw[j]/2,y+10,label,10,align='center')
for i,(label,vals,ks) in enumerate(rows):
    yy=y+32+i*rh
    rect(x,yy,cw[0],rh,'#F7F9FB','#D6E0E9',0);txt(x+9,yy+11,label,9)
    for j,(val,k) in enumerate(zip(vals,ks)):
        xx=x+sum(cw[:j+1]);rect(xx,yy,cw[j+1],rh,C[k][1],'#D6E0E9',0);txt(xx+cw[j+1]/2,yy+11,val,8.9,C[k][0],'center')
txt(28,444,'共同条件',11)
txt(28,466,'固定真实415训练 / 93验证；同100张出图；不读真实框；不继承历史任务权重；固定final100。',9.4)
txt(28,486,'官方Qwen基础视觉预训练在B/Q保留。B是“合成域定位监督＋真实域弱监督”，其余五组仅类别级监督。',9.2)
txt(28,506,'对照限制：A/C真实学习率不同；A/A′同时改变多个模块；B/Q监督与头不同，均不能当作严格单变量消融。',9.0,MUTED)
txt(28,524,'来源：六组正式配置、network/worker/infer及收据；详见《六组实验架构与流程详细说明》。',8.8,MUTED)
footer()
cv.save()

# Validate PDF structure/text and render every page for visual review.
doc=fitz.open(PDF)
assert len(doc)==8
page_text=[]
for i,page in enumerate(doc):
    text=page.get_text();assert len(text)>180
    page_text.append(text)
    page.get_pixmap(matrix=fitz.Matrix(1.7,1.7),alpha=False).save(OUT/f'page_{i+1:02d}.png')
assert all(s in '\n'.join(page_text) for s in ['A′','C′','B','Q','框回归','真实','合成','冻结'])
assert not any('\ufffd' in s for s in page_text)
thumbs=[]
for i in range(8):
    im=Image.open(OUT/f'page_{i+1:02d}.png').convert('RGB');im.thumbnail((842,596));thumbs.append(im)
sheet=Image.new('RGB',(1704,8+4*612),'#DCE3EB')
for i,im in enumerate(thumbs):sheet.paste(im,(6+(i%2)*852,6+(i//2)*612))
sheet.save(OUT/'全部8页预览.png')
source=BASE/'六组实验架构与流程详细说明.md'
receipt={'status':'STRUCTURE_PASS_PENDING_VISUAL_REVIEW','pdf':str(PDF),'pages':8,
 'method_pages':['A','C','A′','C′','B','Q'],'color_legend':{k:v[2] for k,v in C.items()},
 'embedded_font':'SimHei (TrueType subset)','vector_text_and_diagrams':True,
 'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
 'pdf_sha256':hashlib.sha256(PDF.read_bytes()).hexdigest(),'new_training_updates':0,'new_model_forwards':0,
 'layout_boxes':len(layout),'minimum_diagram_font_pt':8.8}
(OUT/'交付检查.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8')
(OUT/'diagram_layout.json').write_text(json.dumps(layout,ensure_ascii=False,indent=2),encoding='utf-8')
(OUT/'PDF文字提取.txt').write_text('\n\n'.join(page_text),encoding='utf-8')
print(json.dumps(receipt,ensure_ascii=False,indent=2))
