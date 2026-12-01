"""Semantically explicit B11 diagrams, composed as editable PowerPoint primitives."""
from pathlib import Path
import json,sys,zipfile,xml.etree.ElementTree as ET
import redraw_paper_figures as d
from draw_native_ppt_v3 import volume
R=Path(__file__).resolve().parent;O=R/'PPT论文重绘_v4';O.mkdir(exist_ok=True);(O/'assets').mkdir(exist_ok=True);d.O=O
S=d.Scene
def mathematical_subscripts(tr,v):
    import re
    for match in re.finditer(r'Lpresence|Lcls|Lobj|Lbox|LP|Ls|Lr|θs|θr',v['t']):
        tr.Characters(match.start()+2,len(match.group())-1).Font.Subscript=-1
d.TEXT_FORMATTER=mathematical_subscripts
def label(s,x,y,w,h,t,size=19,color='ink',bold=False):s.text(x,y,w,h,t,size,bold,'center',color)
def op(s,x,y,w,h,t,fill='gray',size=19):s.block(x,y,w,h,t,fill,size)
def title(s,t):s.text(28,15,1340,36,t,25,True,'left')
def net(lang,real,pred):
    zh=lang=='zh';T=lambda a,b:a if zh else b;s=S('architecture_'+lang,lang)
    title(s,T('Qwen–PSAM：完整特征旁路与可训练结构修正','Qwen–PSAM: full-feature bypass with trainable structural correction'))
    # Only data tensors are shown as volumes; all operations have explicit names.
    s.image(28,174,90,90,real);label(s,15,275,118,54,T('输入图像\nRGB 448 × 448','Input image\nRGB 448 × 448'),18)
    s.line([(119,219),(150,219)])
    op(s,150,160,144,117,T('Qwen\n视觉编码器\n+ 主 merger','Qwen vision\n+ main merger'),'gray',19);s.lock(213,128)
    label(s,150,285,144,28,T('冻结','Frozen'),18,'line')
    s.line([(294,219),(333,219)]);volume(s,333,180,42,79,13,'blue',0)
    label(s,308,277,94,25,'F',21);label(s,294,308,130,25,'14 × 14 × 2560',17)
    s.line([(388,219),(445,219)])
    op(s,445,160,224,117,T('残差 PSAM\n低秩结构修正','Residual PSAM\nLow-rank correction'),'violet',22)
    s.rect(445,160,224,117,None,'purple_dark',1.6)
    label(s,438,121,236,27,T('可训练结构修正','Trainable structural correction'),17,'purple_dark')
    s.line([(669,219),(711,219)]);volume(s,711,185,33,68,10,'violet',0);label(s,695,276,66,27,'ΔF',21)
    s.line([(754,219),(796,219)]);s.circle(796,205,28,'white','+')
    s.line([(399,219),(411,219),(411,107),(810,107),(810,205)],'navy',1.9)
    label(s,460,71,304,28,T('完整特征恒等旁路','Full-feature identity bypass'),19,'navy')
    s.line([(824,219),(866,219)]);volume(s,866,180,40,79,12,'teal',0);label(s,853,278,68,27,'G',21)
    # Classifier reads G; spatial heads read local H. No class-gated decoding.
    s.line([(885,168),(885,88),(1050,88)],'teal_dark',1.7)
    op(s,1050,63,141,50,T('独立图像分类','Image classifier'),'green',18)
    s.line([(1191,88),(1270,88)],'teal_dark',1.7);label(s,1260,65,115,45,'p(y = 1)',20)
    s.line([(918,219),(954,219)])
    op(s,954,179,91,80,T('局部\n细化','Local\nrefine'),'teal',20)
    s.line([(1045,219),(1062,219),(1062,174),(1080,174)])
    s.line([(1062,219),(1062,259),(1080,259)])
    op(s,1080,150,112,48,'Objectness','gold',18);label(s,1080,201,112,25,'14 × 14 × 1',18)
    op(s,1080,235,112,48,T('框回归','Box\nregression'),'gold',18);label(s,1080,287,112,25,'14 × 14 × 4',18)
    s.line([(1192,174),(1206,174),(1206,219),(1221,219)]);s.line([(1192,259),(1206,259),(1206,219)],arrow=False)
    op(s,1221,185,70,68,T('单框\n解码','Box\ndecoder'),'pink',16)
    s.line([(1291,219),(1310,219)]);s.image(1310,186,64,64,real)
    b=pred['prediction_box'];s.rect(1310+b[0]/440*64,186+b[1]/440*64,(b[2]-b[0])/440*64,(b[3]-b[1])/440*64,None,'red',1.5)
    label(s,1219,272,160,43,T('≤1 个框；允许为空','≤1 box\nEmpty allowed'),16)
    # The auxiliary branch shows its actual two inputs and no connection to decoder.
    s.line([(1000,259),(1000,366),(1044,366)],'purple_dark',1.5);label(s,975,280,39,29,'H',19)
    op(s,1044,343,104,46,T('模式读出','Pattern\nreadout'),'violet',18)
    s.line([(1148,366),(1183,366)],'purple_dark',1.5);s.circle(1183,353,26,'white','+')
    s.line([(557,277),(557,330),(1196,330),(1196,353)],'purple_dark',1.3,True,True)
    label(s,615,344,350,26,T('加权对数注意力先验','Weighted log-attention prior'),17,'purple_dark')
    s.line([(1209,366),(1264,366)],'purple_dark',1.5);label(s,1261,340,112,50,'P = σ(p)',19,'purple_dark')
    label(s,759,397,612,27,T('辅助 P：仅训练约束与可视化，不门控输出框','Auxiliary P: training / visualization; no box gating'),17,'purple_dark')
    # Expanded correction is operator-level; attention internals are named, not half drawn.
    s.line([(28,450),(1372,450)],'gray',1,False);s.text(28,462,900,30,T('残差修正路径：算子与参数对应','Residual correction: operators and parameters'),22,True,'left')
    label(s,26,578,65,40,'F',24);s.line([(91,598),(119,598)])
    op(s,119,568,69,60,'LN','blue',20);s.line([(188,598),(215,598)])
    op(s,215,568,92,60,'Down\n1×1','blue',18);label(s,204,639,115,25,'2560 → 128',18)
    s.line([(307,598),(335,598)]);op(s,335,557,147,82,T('展平/坐标编码\n+ 结构 token','Flatten + position\n+ structure token'),'blue',18)
    s.line([(482,598),(519,598)])
    s.rect(519,521,485,171,'violet','purple_dark',1.2,True);label(s,635,526,250,30,'PPBlock × 2  ·  4 heads',20,'purple_dark',True)
    for x,w,tx in [(535,147,T('空间注意力\n+ 残差更新','Spatial attention\n+ residual')),(696,147,T('通道注意力\n+ 残差更新','Channel attention\n+ residual')),(857,131,T('FFN\n+ 残差更新','FFN\n+ residual'))]:op(s,x,570,w,62,tx,'white',17)
    s.line([(682,601),(696,601)]);s.line([(843,601),(857,601)])
    label(s,542,651,441,25,T('Pre-norm；有效圆内区域注意力','Pre-norm; valid-region attention'),18)
    s.line([(1004,598),(1035,598)]);op(s,1035,559,102,78,T('Patch 重排\nUp 1×1','Patch reshape\nUp 1×1'),'blue',15)
    label(s,1021,649,130,45,T('128 → 2560\n零初始化 W,b','128 → 2560\nZero-init W,b'),18)
    s.line([(1137,598),(1171,598)]);op(s,1171,568,62,60,'× γ','violet',20)
    s.line([(1233,598),(1271,598)]);label(s,1271,576,97,43,'ΔF',24)
    label(s,31,734,1338,45,T('B11：冻结 Qwen；训练 PSAM、局部细化及预测头；框解码无可训练参数。\n特征体表示张量，不代表层数；红框为既有 B11_seed26 预测。','B11: frozen Qwen; trainable PSAM, local refinement and prediction heads; parameter-free box decoding.\nVolumes denote tensors, not layer counts. Red box: saved B11_seed26 prediction.'),18)
    return s

def training(lang,assets,real):
    zh=lang=='zh';T=lambda a,b:a if zh else b;s=S('training_'+lang,lang)
    title(s,T('两阶段优化：合成空间监督 → 真实图像级适配','Two-stage optimization: synthetic spatial supervision → real image-level adaptation'))
    def model(y):
        op(s,294,y,135,100,T('Qwen\n视觉编码器\n冻结','Qwen vision\nFrozen'),'gray',18);s.lock(350,y-31)
        s.line([(429,y+50),(464,y+50)])
        op(s,464,y,156,100,T('PSAM + 任务头\n可训练参数 θ','PSAM + heads\nTrainable θ'),'violet',18)
    s.rect(28,82,1344,251,'white','line',1);s.rect(28,82,1344,45,'gold',None)
    s.text(43,87,1250,35,T('01  合成预训练 · 20 epochs · batch 16','01  Synthetic pretraining · 20 epochs · batch 16'),22,True,'left')
    p,r=assets[0];s.image(52,156,92,92,p);b=r['boxes'][0];s.rect(52+b[0]/440*92,156+b[1]/440*92,(b[2]-b[0])/440*92,(b[3]-b[1])/440*92,None,'red',1.4)
    label(s,36,263,219,50,T('合成图 + 类别\n生成框 + 曲线掩膜','Synthetic image + label\nGenerated box + curve mask'),17)
    s.line([(147,202),(294,202)]);model(152)
    s.line([(620,202),(754,202)]);label(s,631,162,111,30,T('模型预测','Predictions'),17)
    op(s,754,157,383,111,T('合成损失 Ls\n0.5 Lcls + Lobj + Lbox + 0.2 LP','Synthetic objective Ls\n0.5 Lcls + Lobj + Lbox + 0.2 LP'),'gold',19)
    label(s,748,278,403,30,T('类别 / 中心响应 / 框几何 / 辅助模式','Class / center / box geometry / pattern'),16)
    s.line([(1137,211),(1190,211)]);op(s,1190,168,153,88,'AdamW\nθ → θs','violet',21)
    # A transfer of parameters, not a connection between dataset boxes.
    label(s,574,343,623,29,T('预训练参数 θs 初始化第二阶段 PSAM 与任务头','θs initializes stage-2 PSAM and task heads'),18,'purple_dark')
    s.rect(28,410,1344,305,'white','line',1);s.rect(28,410,1344,45,'blue',None)
    s.text(43,415,550,35,T('02  真实图适配 · 100 epochs','02  Real adaptation · 100 epochs'),22,True,'left')
    label(s,765,415,579,35,T('每步 8 张真实图 + 8 张合成图','8 real + 8 synthetic images per update'),20)
    s.image(52,478,68,68,real);label(s,127,476,118,65,T('真实批次\n仅类别标签','Real batch\nImage labels'),17,'teal_dark')
    s.image(52,608,68,68,p);label(s,124,608,126,66,T('合成回放\n类别、框、掩膜','Replay batch\nLabels + boxes\n+ masks'),16,'orange')
    s.line([(245,510),(270,510),(270,560),(294,560)],'teal_dark',1.6)
    s.line([(245,643),(270,643),(270,560)],'orange',1.6,False,True)
    model(510)
    s.line([(620,560),(683,560),(683,508),(754,508)],'teal_dark',1.7)
    s.line([(683,560),(683,626),(754,626)],'orange',1.7,True,True)
    op(s,754,473,383,74,T('真实损失 Lr = Lcls + 0.5 Lpresence\n不使用真实框或真实掩膜','Real objective Lr = Lcls + 0.5 Lpresence\nNo real box or mask targets'),'green',18)
    op(s,754,589,383,74,T('回放损失 Ls\n继续提供合成空间监督','Replay objective Ls\nRetain synthetic spatial supervision'),'gold',18)
    s.line([(1137,508),(1167,508),(1167,565),(1194,565)],'teal_dark',1.6)
    s.line([(1137,626),(1167,626),(1167,579),(1194,579)],'orange',1.6,True,True)
    op(s,1194,530,150,84,'AdamW\nLr + Ls\nθ → θr','violet',20)
    label(s,310,665,1031,30,T('每次更新仅优化 PSAM 与任务头；Qwen 在两个阶段均冻结','Every update optimizes PSAM/task heads only; Qwen remains frozen in both stages'),18,'purple_dark')
    s.line([(1266,256),(1266,373),(655,373),(655,490),(543,490),(543,510)],'purple_dark',1.7,True,True)
    label(s,28,730,1344,55,T('合成图：依据用户描述与人工形态参考，由 ChatGPT 辅助编写程序渲染；非真实观测。\nθs / θr 分别表示两个阶段完成后的可训练参数。','Synthetic images: ChatGPT-assisted procedural rendering from user descriptions and morphology references.\nNot real observations. θs / θr denote the trainable parameters after each stage.'),18)
    return s

def main():
    assets,real,pred=d.prepare_assets();scenes=[]
    for lang in ['en','zh']:scenes.extend([net(lang,real,pred),training(lang,assets,real)])
    for s in scenes:
        s.svg();(O/(s.name+'.scene.json')).write_text(json.dumps(dict(width=s.w,height=s.h,items=s.items),ensure_ascii=False,indent=2),encoding='utf-8')
    d.render_ppt(scenes)
    new=O/'Qwen_PSAM_论文架构与监督流程_v4.pptx';(O/'Qwen_PSAM_架构与训练_可编辑.pptx').replace(new)
    sys.path.insert(0,str(R.parent/'354图_105模型综合评估_20261106/tool_deps'))
    from pypdf import PdfReader,PdfWriter
    for page,s in zip(PdfReader(O/'all_figures.pdf').pages,scenes):
        w=PdfWriter();w.add_page(page)
        with (O/(s.name+'.pdf')).open('wb') as f:w.write(f)
    (O/'receipt.json').write_text(json.dumps(dict(status='PENDING_VISUAL_REVIEW',native_editable_powerpoint=True,new_inference=0,new_optimization=0,configuration='B11',source_code=[str(d.B/'model.py'),str(d.B/'reference/network_original.py'),str(d.B/'experiments.py')],pptx_sha256=d.sha(new),changes=['No arbitrary layer-count illustrations','Explicit operators and tensor dimensions','Named decoder and feature H','No invented measured attention/probability displays','Transfer arrow connects trained parameters','Real and synthetic loss paths show shared trainable parameters']),ensure_ascii=False,indent=2),encoding='utf-8')
    print(new)
if __name__=='__main__':main()
