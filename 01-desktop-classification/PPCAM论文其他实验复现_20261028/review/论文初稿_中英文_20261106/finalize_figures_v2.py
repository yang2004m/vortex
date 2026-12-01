from pathlib import Path
import hashlib,json,re,sys,zipfile,xml.etree.ElementTree as ET
R=Path(__file__).resolve().parent;O=R/'figures_v2';V=R/'paper_v2'
sys.path.insert(0,str(R.parent/'354图_105模型综合评估_20261106/tool_deps'))
from pypdf import PdfReader
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
read=lambda p:json.loads(Path(p).read_text(encoding='utf-8'))
audit={}
for lang in ['zh','en']:
    s=(V/f'paper_{lang}.tex').read_text(encoding='utf-8');old=(R/f'paper_{lang}.tex').read_text(encoding='utf-8')
    def strip_figs(t):
        a=t.index(r'\begin{figure}');b=t.index(r'\label{fig:training}\end{figure}',a)+len(r'\label{fig:training}\end{figure}')
        return t[:a]+t[b:]
    assert strip_figs(s)==strip_figs(old),'Unexpected body change'
    log=(V/f'build/paper_{lang}.log').read_text(encoding='utf-8',errors='replace')
    assert not re.search(r'Overfull|Underfull|Missing character|undefined references|Citation .* undefined|Reference .* undefined|Rerun to get|Label\(s\) may have changed',log),lang
    reader=PdfReader(V/f'paper_{lang}.pdf');texts=[p.extract_text() or '' for p in reader.pages]
    assert '??' not in '\n'.join(texts)
    normalized=[re.sub(r'\s+','',t) for t in texts]
    figure_pages=[i+1 for i,t in enumerate(normalized) if ('FullB11architecturewith' in t or '完整B11架构及' in t or 'Two-stageB11training' in t or 'B11两阶段训练流程' in t)]
    assert figure_pages
    audit[lang]=dict(pages=len(reader.pages),pdf_sha256=sha(V/f'paper_{lang}.pdf'),source_sha256=sha(V/f'paper_{lang}.tex'),figure_pages=figure_pages,body_outside_figures_unchanged=True)
for key,v in read(V/'figure_bindings.json')['bindings'].items():assert sha(V/key)==v['sha256']==sha(v['source'])
for name in ['architecture_en','training_en','architecture_zh','training_zh']:
    ET.parse(O/f'{name}.svg');assert len(PdfReader(O/f'{name}.pdf').pages)==1
    scene=read(O/f'{name}.scene.json')
    for item in scene['items']:
        if 'w' in item:assert item['x']>=0 and item['y']>=0 and item['x']+item['w']<=1400 and item['y']+item['h']<=790,(name,item)
ppt=next(O.glob('*.pptx'));ns={'p':'http://schemas.openxmlformats.org/presentationml/2006/main','a':'http://schemas.openxmlformats.org/drawingml/2006/main'}
with zipfile.ZipFile(ppt) as z:
    slides=[n for n in z.namelist() if re.fullmatch(r'ppt/slides/slide\d+.xml',n)]
    assert len(slides)==4
    counts=[len(ET.fromstring(z.read(n)).findall('.//a:t',ns)) for n in slides]
    assert min(counts)>20
    assert all(int(x.attrib['cx'])>12700 for n in slides for x in ET.fromstring(z.read(n)).findall('.//p:sp/p:spPr/a:xfrm/a:ext',ns))
receipt=dict(status='PASS',documents=audit,editable_pptx=dict(path=str(ppt),slides=4,native_text_runs=counts,sha256=sha(ppt)),visual_review=dict(inspected=['architecture_en.png','architecture_zh.png','training_en.png','training_zh.png','paper_v2/build/figure_page_zh.png','paper_v2/build/figure_page_en.png'],checks=['Aligned modules and text','No clipped labels','Short module labels and grouped details','Replay arrows routed around text','Actual saved prediction identified; tensors and matrices marked schematic','Compiled paper figure pages rendered and visually inspected'],scope='Visual and technical presentation review; not new model performance validation'),reference_decks_modified=False,new_inference=0,new_optimization=0)
(O/'technical_visual_acceptance.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8')
(V/'document_audit.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8')
readme='''# 新版论文配图

参考用户PPT文件夹中的分区、特征图层叠、浅色模块和短标签风格，独立重绘四张中英文图。参考文件只读。

- Qwen_PSAM_架构与训练_可编辑.pptx：四页，可编辑原生模块、箭头和文字。
- architecture_en/zh：B11网络总览、残差PSAM细节和辅助P约束。
- training_en/zh：合成预训练、真实图适配及合成回放。
- 每图提供PDF、SVG、PNG；矩阵和特征张量为示意，输出框来自已有B11_seed26真实预测。
- 合成图来源如实标注为ChatGPT辅助程序渲染，依据用户描述及形态参考设计。
- paper_v2为采用新图的中英文论文；方法、表格和已有实验数值保持原样，原稿未覆盖。

本次未执行模型推理或训练。
'''
(O/'README_新版配图.md').write_text(readme,encoding='utf-8')
package=R/'新版论文配图与中英文论文_v2.zip'
# This archive is generated only by this script; earlier manuscript deliveries are separate.
with zipfile.ZipFile(package,'w',zipfile.ZIP_DEFLATED) as z:
    for p in O.rglob('*'):
        if p.is_file():z.write(p,'figures_v2/'+str(p.relative_to(O)))
    for p in V.rglob('*'):
        if p.is_file() and 'build' not in p.relative_to(V).parts:z.write(p,'paper_v2/'+str(p.relative_to(V)))
receipt['archive']=dict(path=str(package),bytes=package.stat().st_size,sha256=sha(package))
(R/'figures_v2_completion_receipt.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(dict(documents=audit,package=str(package)),ensure_ascii=False))
