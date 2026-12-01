"""Package the source-checked explanation as a standalone offline reading document."""
from pathlib import Path
import datetime, hashlib, html, json, re
import xml.etree.ElementTree as ET
import markdown

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / '六组实验架构与流程详细说明.md'

def diagram(nodes, edges, height, label):
    colors = {'data':('#e8f1ff','#2255a0'),'module':('#f0f6f8','#40677a'),
              'output':('#e6f5ed','#286f50'),'loss':('#fff3df','#98630f')}
    out = [f'<svg viewBox="0 0 1000 {height}" role="img" aria-label="{html.escape(label)}" xmlns="http://www.w3.org/2000/svg">',
           '<defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="#698092"/></marker></defs>']
    by = {n[0]:n for n in nodes}
    for start,end in edges:
        a,b = by[start],by[end]
        x1,y1=a[1]+a[3]/2,a[2]+a[4]
        x2,y2=b[1]+b[3]/2,b[2]
        mid=(y1+y2)/2
        out.append(f'<path d="M{x1} {y1} C{x1} {mid} {x2} {mid} {x2} {y2}" fill="none" stroke="#698092" stroke-width="2" marker-end="url(#arrow)"/>')
    for key,x,y,w,h,lines,kind in nodes:
        bg,border=colors[kind]
        out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="{bg}" stroke="{border}" stroke-width="1.5"/>')
        top=y+h/2-(len(lines)-1)*11+6
        for i,line in enumerate(lines):
            out.append(f'<text x="{x+w/2}" y="{top+i*22}" text-anchor="middle" font-size="17" fill="#183044">{html.escape(line)}</text>')
    out.append('</svg>')
    return '<figure class="flow">'+''.join(out)+f'<figcaption>{html.escape(label)}。箭头表示数据或特征流，损失与训练细节见正文。</figcaption></figure>'

def n(key,x,y,w,h,*lines,kind='module'):
    return (key,x,y,w,h,lines,kind)

flows=[]
flows.append(diagram([
    n('d',80,10,840,60,'固定真实/合成清单；各组只读取其协议允许的标签',kind='data'),
    n('a',20,110,300,80,'A：真实类别100轮','原PPCAM，保留S'),
    n('c',350,110,300,80,'C：合成类别20 → 真实100','原PPCAM，保留S'),
    n('q',680,110,300,80,'Q：真实类别100轮','冻结Qwen前端＋原PPCAM'),
    n('ap',20,240,300,80,'A′：真实类别100轮','去S＋objectness，无框头'),
    n('cp',350,240,300,80,'C′：合成类别20 → 真实100','去S＋objectness，无框头'),
    n('b',680,240,300,80,'B：合成定位20 → 真实100','冻结Qwen＋PSAM＋框头'),
    n('v',80,380,840,70,'六组分别训练；共同100张真实图 → 600组框和热图',kind='output')
], [('d','a'),('d','c'),('d','q'),('d','ap'),('d','cp'),('d','b'),('a','v'),('c','v'),('q','v'),('ap','v'),('cp','v'),('b','v')],470,
    '六组总览（两行均为独立方法；下行不是上行的续训）'))

flows.append(diagram([
    n('i',220,10,560,50,'440×440灰度 → 20×20个512维patch＋CLS',kind='data'),
    n('k',220,100,560,60,'原PPCAM：8层空间/通道耦合Transformer'),
    n('p',30,210,390,65,'耦合注意力汇总 → P','patch到patch入向关联'),
    n('s',570,210,390,65,'最终特征 → 3×3卷积','两类S图'),
    n('l',590,320,350,60,'S全局平均 → 类别CE',kind='loss'),
    n('r',80,400,840,60,'R = ReLU(P × S正类)',kind='output'),
    n('o',80,510,840,60,'插值到原图 → 逐图归一化 → 阈值 → 最大连通域单框',kind='output')
], [('i','k'),('k','p'),('k','s'),('s','l'),('p','r'),('s','r'),('r','o')],590,
    'A/C共用架构：训练以类别CE为目标，推理读出P×S'))

flows.append(diagram([
    n('k',170,10,660,60,'440灰度 → 原PPCAM骨干 → 完整特征F（512×20×20）',kind='data'),
    n('p',20,120,290,80,'耦合P：停止梯度','相对化并限制0—2'),
    n('c',355,120,290,80,'轻量Correction(F)','深度卷积＋归一化＋Tanh'),
    n('f',690,120,290,80,'完整特征F旁路','不被P硬性裁掉'),
    n('g',150,260,700,60,'G = F ＋ tanh(γ) × Correction(F) × 相对P'),
    n('o',40,370,420,60,'objectness头 → 空间候选图'),
    n('cl',540,370,420,60,'有效区域平均 → 独立图像分类'),
    n('pr',40,480,420,60,'log-mean-exp → presence BCE',kind='loss'),
    n('ce',540,480,420,60,'图像类别BCE',kind='loss'),
    n('out',80,590,840,60,'推理：objectness归一化 → 最大连通域；没有框回归头',kind='output')
], [('k','p'),('k','c'),('k','f'),('p','g'),('c','g'),('f','g'),('g','o'),('g','cl'),('o','pr'),('cl','ce'),('o','out')],670,
    'A′/C′共用架构：完整特征＋P软修正，去掉原S及P×S'))

flows.append(diagram([
    n('q',130,10,740,60,'官方448RGB → 冻结Qwen → F（2560×14×14）',kind='data'),
    n('p',25,120,580,80,'LN → 2560降到128 → 2个PPBlock（4头）','→ 升回2560；升维层零初始化'),
    n('f',680,120,290,80,'完整F旁路','保留全部2560通道'),
    n('g',180,260,640,60,'G = F ＋ γ × 低秩结构修正'),
    n('local',20,370,590,60,'局部深度卷积 → objectness / 框 / 辅助P'),
    n('cl',680,370,290,60,'独立图像分类头'),
    n('loss',20,480,950,80,'合成：中心打分＋框回归＋类别＋掩膜形态损失','真实：类别＋presence，并回放合成定位数据',kind='loss'),
    n('out',120,620,760,60,'推理：按objectness排序 → 对应回归框 → 最高分有效单框',kind='output')
], [('q','p'),('q','f'),('p','g'),('f','g'),('g','local'),('g','cl'),('local','loss'),('cl','loss'),('local','out')],700,
    'B架构：无S，合成空间监督与真实图像级适配并存'))

flows.append(diagram([
    n('i',110,10,780,60,'真实图像增强 → 官方448预处理 → 冻结Qwen在线编码',kind='data'),
    n('e',170,120,660,60,'2560×14×14 → LayerNorm＋Linear（2560→512）'),
    n('k',130,230,740,70,'196个位置＋CLS＋新位置编码','保留原PPCAM的8层空间/通道耦合模块'),
    n('p',20,350,420,60,'原生注意力汇总P（14×14）'),
    n('s',560,350,420,60,'原3×3两类S头'),
    n('ce',600,460,350,60,'全局平均 → 类别CE',kind='loss'),
    n('r',80,550,840,60,'ReLU(P × S正类) → 归一化 → 最大连通域单框',kind='output')
], [('i','e'),('e','k'),('k','p'),('k','s'),('s','ce'),('p','r'),('s','r')],630,
    'Q架构：替换像素前端；保留原耦合堆栈、S和P×S'))

text=SOURCE.read_text(encoding='utf-8')
blocks=re.findall(r'```mermaid\n.*?```',text,re.S)
assert len(blocks)==len(flows)==5
for flow in flows:
    ET.fromstring(re.search(r'<svg.*?</svg>',flow,re.S).group(0))
# Offline diagrams replace Mermaid only in HTML; editable Mermaid stays in Markdown.
for block,flow in zip(blocks,flows): text=text.replace(block,flow,1)
md=markdown.Markdown(extensions=['tables','fenced_code','toc'],extension_configs={'toc':{'toc_depth':'2-2','permalink':False}})
body=md.convert(text)
style='''
:root{color-scheme:light;--ink:#213548;--muted:#5a6b79;--line:#dbe4eb;--blue:#2359a0}
*{box-sizing:border-box}body{margin:0;background:#edf2f6;color:var(--ink);font:17px/1.9 "Microsoft YaHei","Noto Sans CJK SC",sans-serif}
.shell{max-width:1460px;margin:auto;display:grid;grid-template-columns:260px minmax(0,1fr);gap:26px;padding:28px}
nav{position:sticky;top:20px;align-self:start;max-height:94vh;overflow:auto;font-size:13px;background:white;padding:19px;border:1px solid var(--line);border-radius:12px}nav ul{padding-left:18px}nav li{margin:8px 0}nav strong{font-size:17px}nav a{text-decoration:none}
main{min-width:0;background:white;padding:45px 50px;border:1px solid var(--line);border-radius:14px}
h1{font-size:31px;line-height:1.5;margin:0 0 20px}h2{font-size:25px;margin:50px 0 20px;padding-top:18px;border-top:2px solid #e3edf5;scroll-margin-top:20px}h3{font-size:20px;margin-top:30px}
p{margin:15px 0}a{color:var(--blue)}strong{font-weight:700}li{margin:8px 0}hr{border:0;border-top:1px solid var(--line);margin:35px 0}
table{display:block;width:100%;overflow-x:auto;border-collapse:collapse;font-size:14px;line-height:1.7;margin:22px 0}th,td{border:1px solid var(--line);padding:10px 12px;vertical-align:top;min-width:72px}th{background:#eaf2fa;text-align:left}tr:nth-child(even){background:#f8fafc}
code{font:14px/1.8 Consolas,"Microsoft YaHei",monospace;background:#f0f4f8;border-radius:4px;padding:2px 5px;overflow-wrap:anywhere}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f0f4f8;padding:16px;border-radius:8px}
.flow{margin:26px 0;padding:14px;background:#fbfdff;border:1px solid var(--line);border-radius:10px}.flow svg{display:block;width:100%;height:auto;font-family:"Microsoft YaHei",sans-serif}.flow figcaption{font-size:13px;color:var(--muted);text-align:center;margin-top:10px}
.banner{background:#eaf2fa;padding:12px 16px;font-size:14px;border-radius:8px;margin-bottom:30px}footer{font-size:13px;color:var(--muted);margin-top:50px}
@media(max-width:1050px){.shell{display:block;padding:10px}nav{position:static;max-height:260px;margin-bottom:16px}main{padding:25px 20px}}@media print{body{background:white;font-size:10pt}.shell{display:block;padding:0}nav,.banner{display:none}main{border:0;padding:0}h2{break-before:auto}h2,h3{break-after:avoid}table{display:table;font-size:8pt}th,td{min-width:0;padding:4px}.flow{break-inside:avoid}a{color:inherit;text-decoration:none}.flow svg{max-height:180mm}@page{size:A4;margin:16mm}}
'''
out=ROOT/'六组实验架构与流程详细说明.html'
page='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>六组涡旋极光定位实验：架构、数据与完整流程说明</title><style>'+style+'</style><div class="shell"><nav><strong>阅读目录</strong>'+md.toc+'</nav><main><div class="banner">面向新读者的实际实现说明 · 2026-11-04 · 离线可读 · 5幅流程图 · 可使用浏览器打印保存PDF</div>'+body+'<footer>本文对应六组已完成正式实验；阅读不启动训练或推理。可编辑版本：<a href="六组实验架构与流程详细说明.md">Markdown正文</a>。</footer></main></div></html>'
out.write_text(page,encoding='utf-8')

# Check every relative artifact link and every table counter against final receipts.
links=re.findall(r'\]\(([^)]+)\)',SOURCE.read_text(encoding='utf-8'))
checked=[]
for link in links:
    if '://' in link or link.startswith('#'):continue
    p=(ROOT/link).resolve();assert p.is_file(),f'Missing document link: {p}'
    checked.append(str(p))
profile=json.loads((ROOT/'run_20261104_112943_997136/data_profile.json').read_text(encoding='utf-8'))
expected={'A':(5100,5095,5),'C':(8940,8932,8),'A_noS':(5100,5096,4),'C_noS':(8940,8929,11),'B':(7020,7020,0),'Q':(5100,5099,1)}
for m in profile['methods']:
    c=m['counts'];assert (c['attempts_completed'],c['optimization_updates'],c['amp_skips'])==expected[m['id']]
assert profile['cases']==100 and profile['method_case_rows']==600 and profile['image_SHA_aligned']
assert len(re.findall(r'^## \d+\.',SOURCE.read_text(encoding='utf-8'),re.M))==17
receipt={'status':'PASS','created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
 'source_document':SOURCE.name,'offline_reading_document':out.name,'chapters':17,'architecture_flowcharts':5,
 'relative_artifact_links_checked':len(checked),'formal_method_counters_crosschecked':6,
 'svg_diagrams_xml_validated':5,'external_assets_required':False,
 'browser_visual_check':'Not performed: browser does not permit file protocol. No browser-policy workaround attempted.',
 'source_characters':len(SOURCE.read_text(encoding='utf-8')),'new_training_updates':0,'new_model_forwards':0,
 'checks':'Output packaging/link and counter checks; not a claim of semantic localization correctness.',
 'files':{p.name:{'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in [SOURCE,out]}}
(ROOT/'说明文档交付检查.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(receipt,ensure_ascii=False,indent=2))
