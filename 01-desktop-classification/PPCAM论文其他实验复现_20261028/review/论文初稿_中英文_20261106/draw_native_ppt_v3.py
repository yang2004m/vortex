"""PPT-native neural-network schematics. No new training or inference."""
from pathlib import Path
import json,sys,zipfile
import redraw_paper_figures as d
R=Path(__file__).resolve().parent;O=R/'PPT原生重绘_v3';O.mkdir(exist_ok=True);(O/'assets').mkdir(exist_ok=True)
d.O=O
C=d.C;C.update(teal='D6EAE8',teal_dark='397E83',lavender='DBD3EC',purple_dark='77619B',peach='F5DEC4',pale='F5F8FB',ice='EAF2F8')
S=d.Scene

def volume(s,x,y,w,h,depth=18,color='blue',grid=0):
    f=C[color];s.poly([(x,y),(x+depth,y-depth),(x+w+depth,y-depth),(x+w,y)],f,'line',.9)
    s.poly([(x+w,y),(x+w+depth,y-depth),(x+w+depth,y+h-depth),(x+w,y+h)],f,'line',.9)
    s.rect(x,y,w,h,color,'line',1)
    if grid:
        for j in range(1,grid):s.line([(x+w*j/grid,y),(x+w*j/grid,y+h)],'blue2',.5,False)
        for i in range(1,grid):s.line([(x,y+h*i/grid),(x+w,y+h*i/grid)],'blue2',.5,False)

def layer(s,x,y,w,h,color,label=None):
    volume(s,x,y,w,h,10,color)
    if label:s.text(x-2,y+3,w+4,h-6,label,17,True)

def tag(s,x,y,w,t,color='ink',size=19):s.text(x,y,w,30,t,size,False,'center',color)
def paneltitle(s,x,y,w,t):s.text(x,y,w,32,t,23,True,'left')

def main_net(lang,real,pred):
    z=lang=='zh';T=lambda a,b:a if z else b;s=S('network_'+lang,lang)
    paneltitle(s,30,18,1300,T('Qwen–PSAM：结构先验驱动的极光定位','Qwen–PSAM: structure-guided auroral vortex localization'))
    # Main forward path: images, visual transformer, native tensor, correction, spatial heads.
    s.image(30,211,110,110,real);tag(s,22,335,130,T('极光图像','Aurora image'))
    s.line([(141,266),(181,266)])
    s.rect(181,151,223,221,'ice','navy',1.3,True)
    s.lock(196,163);tag(s,215,156,175,T('冻结 Qwen','Frozen Qwen'),'navy',20)
    volume(s,196,230,35,73,10,'blue',4)
    s.line([(241,266),(267,266)])
    for x in [271,301,331]:layer(s,x,217,20,96,'blue')
    s.line([(362,266),(390,266)])
    tag(s,185,324,214,T('视觉 Transformer','Visual Transformer'),size=18)
    s.line([(404,266),(437,266)]);volume(s,437,222,48,89,18,'blue',4)
    tag(s,425,330,90,'F',size=21);tag(s,401,358,145,'14 × 14 × 2560',size=16)
    # Full feature bypass and low-rank residual are separate paths.
    s.line([(503,263),(523,263),(523,137),(936,137),(936,248)],'navy',1.8)
    tag(s,608,104,270,T('完整特征恒等旁路','Full-feature identity bypass'),'navy',19)
    s.line([(503,266),(557,266)])
    s.rect(557,200,258,135,'violet','purple_dark',1.1)
    volume(s,576,234,26,58,10,'lavender',3)
    for x in [628,661,694]:layer(s,x,228,20,69,'lavender')
    volume(s,747,236,25,58,10,'lavender',3)
    s.line([(612,265),(625,265)]);s.line([(724,265),(742,265)])
    tag(s,558,339,258,T('残差 PSAM','Residual PSAM'),'purple_dark',21)
    s.line([(815,266),(848,266)]);volume(s,848,232,30,68,13,'lavender',3)
    tag(s,829,314,74,'ΔF',size=21)
    s.line([(891,266),(922,266)]);s.circle(922,252,28,'white','+')
    s.line([(950,266),(983,266)]);volume(s,983,222,41,88,15,'teal',4);tag(s,978,328,61,'G',size=21)
    # Independent image classifier; its probability does not gate boxes.
    s.line([(1002,207),(1002,120),(1127,120)],'teal_dark',1.8)
    layer(s,1127,94,35,53,'teal');s.line([(1172,120),(1230,120)],'teal_dark')
    s.rect(1231,95,15,52,'teal',None);s.rect(1256,120,15,27,'gray',None)
    tag(s,1073,51,174,T('独立图像分类','Image classification'),'teal_dark',19)
    tag(s,1200,157,115,T('类别概率','Class probability'),size=17)
    # Local refinement and output heads.
    s.line([(1039,266),(1070,266)]);layer(s,1070,232,20,68,'teal');s.text(1063,204,44,23,'H',17,False,italic=True)
    tag(s,1033,328,110,T('局部细化','Local refine'),size=18)
    s.line([(1100,266),(1120,266),(1120,222),(1140,222)])
    s.line([(1120,266),(1120,322),(1140,322)])
    s.matrix(1140,199,5,9,'blue');tag(s,1117,165,95,'Objectness',size=17)
    for x in [1140,1151,1162,1173]:layer(s,x,301,6,43,'peach')
    tag(s,1108,361,110,T('框回归','Box regression'),size=17)
    s.line([(1185,222),(1210,222),(1210,265),(1230,265)])
    s.line([(1190,322),(1210,322),(1210,265)],arrow=False)
    s.rect(1230,243,29,45,'pink','line');s.text(1231,245,27,41,'D',19,True)
    s.line([(1259,265),(1280,265)]);s.image(1280,219,90,90,real)
    b=pred['prediction_box'];s.rect(1280+b[0]/440*90,219+b[1]/440*90,(b[2]-b[0])/440*90,(b[3]-b[1])/440*90,None,'red',1.7)
    tag(s,1248,328,140,T('单框定位','Single-box output'),size=18)
    # Detail band. No giant border around whole figure.
    s.line([(30,434),(1370,434)],'gray',1,False)
    paneltitle(s,30,451,1050,T('残差 PSAM 细节','Residual PSAM detail'))
    s.line([(685,386),(685,427)],'purple_dark',1.2,False,True)
    volume(s,41,543,40,90,14,'blue',4);tag(s,34,655,65,'F',size=21)
    s.line([(95,588),(134,588)])
    s.poly([(134,529),(185,550),(185,629),(134,649)],'blue');s.text(134,553,51,71,'LN\n1×1',18)
    tag(s,107,677,116,'2560 → 128',size=17)
    s.line([(185,588),(225,588)])
    s.rect(225,511,544,171,'violet','purple_dark',1,True)
    tag(s,360,513,255,'PPBlock × 2','purple_dark',21)
    # Attention and FFN updates are represented as tensor transformations.
    s.matrix(250,555,6,12,'blue');s.circle(340,574,25,'white','×');volume(s,381,557,24,66,10,'blue',3)
    s.text(337,546,31,22,'V',16,False,italic=True);s.line([(352,569),(352,574)],lw=1)
    s.line([(322,588),(340,588)]);s.line([(365,588),(381,588)])
    tag(s,235,638,184,T('空间注意力','Spatial attention'),size=18)
    s.line([(415,588),(443,588)])
    s.matrix(443,567,4,13,'purple');s.circle(509,574,25,'white','×');volume(s,549,557,24,66,10,'lavender',3)
    s.text(503,546,37,22,'V꜀',16,False,italic=True);s.line([(521,569),(521,574)],lw=1)
    s.line([(495,588),(509,588)]);s.line([(534,588),(549,588)])
    tag(s,438,638,170,T('通道注意力','Channel attention'),size=18)
    s.line([(583,588),(629,588)]);layer(s,629,553,16,73,'green');layer(s,657,541,22,97,'green');layer(s,693,553,16,73,'green')
    tag(s,615,647,117,'FFN',size=18);s.line([(719,588),(805,588)])
    s.poly([(805,550),(857,529),(857,649),(805,629)],'blue');s.text(804,567,53,47,'1×1',18)
    tag(s,783,677,104,T('零初始化','Zero init.'),size=17)
    s.line([(857,588),(900,588)]);volume(s,900,543,40,90,14,'lavender',4);tag(s,887,655,78,'ΔF',size=21)
    # Auxiliary P is explicitly distinct from localization decoding.
    s.line([(1000,499),(1000,700)],'gray',1,False)
    s.text(1020,474,342,40,T('辅助模式约束','Auxiliary pattern constraint'),21,True)
    volume(s,1031,560,30,61,10,'teal',3);tag(s,1017,637,62,'H',size=19)
    s.line([(1071,588),(1105,588)]);layer(s,1105,561,18,55,'lavender')
    s.line([(1133,588),(1163,588)]);s.circle(1163,575,26,'white','+')
    s.line([(1176,534),(1176,575)],'purple_dark',1.5,True,True)
    tag(s,1112,504,203,T('注意力先验','Attention prior'),'purple_dark',17)
    s.line([(1189,588),(1225,588)]);s.matrix(1225,559,6,10,'purple');tag(s,1220,636,69,'P',size=19)
    tag(s,1019,681,334,T('不参与输出框门控','No multiplicative box gate'),size=17)
    s.text(30,739,1340,29,T('B11：Qwen 冻结；PSAM 与任务头可训练。张量及注意力矩阵为示意，红框为既有预测。','B11: frozen Qwen; trainable PSAM and task heads. Tensors/attention are schematic; red box is a saved prediction.'),16)
    return s

def train_net(lang,assets,real):
    z=lang=='zh';T=lambda a,b:a if z else b;s=S('training_'+lang,lang)
    paneltitle(s,30,18,1300,T('两阶段训练：从合成形态到真实极光','Two-stage learning: synthetic morphology to real aurora'))
    for x,bg,edge,title in [(30,'gold','orange',T('01  合成预训练 · 20 epochs','01  Synthetic pretraining · 20 epochs')),(730,'ice','blue2',T('02  真实图适配 · 100 epochs','02  Real adaptation · 100 epochs'))]:
        s.rect(x,86,640,535,'white',edge,1.2);s.rect(x,86,640,55,bg,None);s.text(x+17,96,606,34,title,23,True,'left')
    for i,(p,r) in reversed(list(enumerate(assets))):s.image(56+i*9,202-i*9,119,119,p)
    tag(s,40,345,174,T('合成极光图','Synthetic images'),size=19)
    s.line([(199,264),(235,264)])
    def network(x):
        s.rect(x,185,208,164,'ice','navy',1,True);s.lock(x+10,196)
        for k in range(3):layer(s,x+49+k*33,211,19,75,'blue')
        tag(s,x+14,306,180,'Qwen visual prior',size=18)
        s.line([(x+208,264),(x+239,264)]);layer(s,x+239,223,19,83,'lavender')
        tag(s,x+208,348,121,'PSAM + heads',size=17)
    network(235);s.image(755,203,119,119,real);tag(s,739,345,150,T('真实极光图','Real images'),size=19)
    s.line([(878,264),(935,264)]);network(935)
    s.line([(670,264),(730,264)],'purple_dark',2);tag(s,649,198,101,T('迁移','Transfer'),'purple_dark',17)
    # Label icons and constraint routes.
    s.rect(55,422,76,45,'green',None);s.text(55,422,76,45,'0 / 1',22,True)
    s.line([(141,444),(184,444)]);s.text(196,417,433,54,T('类别标签 → 分类','Image labels → classification'),21,False,'left')
    s.image(55,492,76,76,assets[0][0]);b=assets[0][1]['boxes'][0];s.rect(55+b[0]/440*76,492+b[1]/440*76,(b[2]-b[0])/440*76,(b[3]-b[1])/440*76,None,'red',1.6)
    s.line([(141,531),(184,531)]);s.text(196,501,433,64,T('生成框 / 曲线掩膜\n→ Objectness、Box、P','Generated boxes / curve masks\n→ objectness, box and P'),20,False,'left')
    s.rect(754,423,590,66,'green',None);s.text(767,429,562,54,T('真实标签 → 分类 + presence\n不使用真实框与掩膜','Real labels → classification + presence\nNo real boxes or masks'),21)
    s.rect(754,511,590,87,'gold','orange',1,True);s.image(768,522,64,64,assets[0][0]);s.text(845,523,480,62,T('合成回放：每步 8 张\n保留框与掩膜的空间监督','Synthetic replay: 8 images / update\nRetain box and mask supervision'),20)
    s.line([(1344,555),(1353,555),(1353,376),(1173,376),(1173,315)],'orange',1.7,True,True)
    s.line([(1037,423),(1037,395),(1197,395),(1197,315)],'teal_dark',1.7)
    s.text(42,660,1316,70,T('合成图来源：依据用户对涡旋极光的描述与人工形态参考，由 ChatGPT 辅助编写程序渲染。\n合成图并非真实观测；两个阶段均冻结 B11 的 Qwen，训练 PSAM 和任务头。','Synthetic source: ChatGPT-assisted procedural rendering from user descriptions and morphology references.\nSynthetic images are not observations. Both stages freeze B11 Qwen and train PSAM/task heads.'),20)
    return s

def main():
    assets,real,pred=d.prepare_assets();scenes=[]
    for lang in ['en','zh']:scenes.extend([main_net(lang,real,pred),train_net(lang,assets,real)])
    for s in scenes:
        s.svg();(O/(s.name+'.scene.json')).write_text(json.dumps(dict(width=s.w,height=s.h,items=s.items),ensure_ascii=False,indent=2),encoding='utf-8')
    d.render_ppt(scenes)
    old=O/'Qwen_PSAM_架构与训练_可编辑.pptx';new=O/'Qwen_PSAM_深度学习架构_原生PPT_v3.pptx';old.replace(new)
    sys.path.insert(0,str(R.parent/'354图_105模型综合评估_20261106/tool_deps'))
    from pypdf import PdfReader,PdfWriter
    for page,s in zip(PdfReader(O/'all_figures.pdf').pages,scenes):
        w=PdfWriter();w.add_page(page)
        with (O/(s.name+'.pdf')).open('wb') as f:w.write(f)
    (O/'receipt.json').write_text(json.dumps(dict(status='GENERATED_PENDING_VISUAL_REVIEW',format='Native editable PowerPoint shapes/text/connectors; photographs embedded',new_inference=0,new_optimization=0,reference_files_modified=False,model='Frozen B11',matrices='schematic, not measured heatmaps',saved_prediction_model='B11_seed26',source_image_sha256=d.sha(real),pptx_sha256=d.sha(new)),ensure_ascii=False,indent=2),encoding='utf-8')
    print(str(new))
if __name__=='__main__':main()
