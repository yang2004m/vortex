from pathlib import Path
import hashlib,json,re,sys,zipfile,xml.etree.ElementTree as ET
R=Path(__file__).resolve().parent;O=R/'PPT论文重绘_v4';ppt=O/'Qwen_PSAM_论文架构与监督流程_v4.pptx'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
sys.path.insert(0,str(R.parent/'354图_105模型综合评估_20261106/tool_deps'))
from pypdf import PdfReader
ns={'a':'http://schemas.openxmlformats.org/drawingml/2006/main','p':'http://schemas.openxmlformats.org/presentationml/2006/main'}
counts=[]
with zipfile.ZipFile(ppt) as z:
    slides=[n for n in z.namelist() if re.fullmatch(r'ppt/slides/slide\d+.xml',n)];assert len(slides)==4
    for name in slides:
        root=ET.fromstring(z.read(name));texts=root.findall('.//a:t',ns)
        counts.append(dict(slide=name,editable_text_runs=len(texts),native_shapes=len(root.findall('.//p:sp',ns)),photo_pictures=len(root.findall('.//p:pic',ns))))
        assert len(texts)>30
assert len(PdfReader(O/'all_figures.pdf').pages)==4
for name in ['architecture_en','training_en','architecture_zh','training_zh']:
    assert len(PdfReader(O/f'{name}.pdf').pages)==1
    p=O/f'{name}.svg';root=ET.parse(p).getroot();svg_ns='http://www.w3.org/2000/svg'
    # Preserve native mathematical subscripts in the alternate vector format too.
    for el in list(root.iter('{'+svg_ns+'}text')):
        text=el.text or '';matches=list(re.finditer(r'Lpresence|Lcls|Lobj|Lbox|LP|Ls|Lr|θs|θr',text))
        if not matches:continue
        el.text=text[:matches[0].start()]
        for i,m in enumerate(matches):
            t=ET.SubElement(el,'{'+svg_ns+'}tspan');t.text=m.group()[0]
            sub=ET.SubElement(el,'{'+svg_ns+'}tspan',{'baseline-shift':'sub','font-size':'70%'});sub.text=m.group()[1:]
            sub.tail=text[m.end():matches[i+1].start() if i+1<len(matches) else len(text)]
    ET.ElementTree(root).write(p,encoding='utf-8',xml_declaration=True)
    scene=json.loads((O/f'{name}.scene.json').read_text(encoding='utf-8'))
    for v in scene['items']:
        if v['kind']=='text':assert 0<=v['x']<1400 and 0<=v['y']<790 and v['x']+v['w']<=1400 and v['y']+v['h']<=790
receipt=json.loads((O/'receipt.json').read_text(encoding='utf-8'))
receipt.update(status='PASS',native_slide_audit=counts,visual_review=dict(inspected_png=['architecture_en','architecture_zh','training_en','training_zh'],checked=['Operator and tensor meaning','Frozen versus trainable parameters','No invented probability/attention measurements','Source/real/replay objectives checked against B11 config','Parameter-transfer arrow reaches stage-2 task network','Text alignment and formula subscripts'],limitation='Not a guarantee of journal acceptance; final sizing depends on journal column dimensions.'),source_sha256={p:sha(p) for p in receipt['source_code']},code_sha256=sha(R/'draw_ppt_v4.py'))
(O/'receipt.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8')
(O/'配图说明与图注.md').write_text('''# B11论文配图 v4

四页原生可编辑PPT：英文架构、英文训练、中文架构、中文训练。文字、模块和连接线可独立修改，照片嵌入。未改动模型或开展推理/训练。

## 相对上一版

删除不明层数堆叠、假概率柱和假注意力棋盘；只用特征体表示张量。明确F、ΔF、G、H和辅助P的计算路径，解码器不含可训练参数。PPBlock内部使用命名的pre-norm残差子层，避免残缺的Q/K/V乘法示意。训练图按源码写出B11损失权重，并将参数迁移箭头连接到第二阶段PSAM/任务头。

## 架构图图注（中文）

完整特征旁路与残差PSAM构成B11定位网络。冻结的Qwen视觉编码器及主merger产生14×14×2560特征F，低秩结构修正ΔF与F相加得到G。独立图像分类读取G；局部细化H经objectness和框回归头提供单框解码。辅助P在模式读出logit上融合加权对数注意力先验，约束训练并提供可视化，不门控框输出。PPBlock后的patch token去除结构token、重排为空间网格后升维；升维权重及偏置零初始化。输出照片中的红框来自既有B11_seed26预测，并非真值。图中体块仅表示张量，不表示层数。

## Architecture caption

B11 combines a full-feature identity bypass with low-rank residual PSAM correction. Frozen Qwen vision and its main merger produce F, and G=F+ΔF supplies an independent image classifier and a local spatial pathway. Objectness and box regression support a parameter-free, at-most-one-box decoder. Auxiliary pattern logits combine the local readout with a weighted log-attention prior, without gating box decoding. Patch tokens are reshaped after dropping the structure token before the zero-initialized up projection. The displayed red box is a saved B11_seed26 prediction, not ground truth; volumes denote tensors rather than layer counts.

## 训练图图注（中文）

合成预训练使用图像类别、生成框及曲线掩膜，完成20轮训练。真实图适配进行100轮，每步使用8张真实图和8张合成回放图，分别计算真实图像级损失与合成空间监督损失并联合更新。Qwen在两个阶段均冻结；迁移和优化的参数为PSAM、局部细化和任务预测头。合成图由ChatGPT辅助编写程序，依据用户描述及人工形态参考渲染，不是真实观测。

## Training caption

Twenty epochs of synthetic pretraining use image labels, generated boxes and curve masks. During 100 epochs of real adaptation, each update combines eight real images and eight synthetic replay images. Real images supply classification/presence objectives; replay preserves the source spatial objective. Only PSAM, local refinement and task heads are optimized. Qwen remains frozen. Synthetic images are procedurally rendered with ChatGPT assistance from user descriptions and morphology references, rather than real observations.

## 使用建议

采用跨双栏展示。PPT可按目标期刊的栏宽继续调整字号；不建议直接缩成单栏。较长计算细节放图注，保留图中主路径清晰。当前未替换既有论文版本，便于先审查新图。
''',encoding='utf-8')
archive=R/'PPT论文配图_v4_中英文.zip'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
    for p in O.iterdir():
        if p.is_file():z.write(p,p.name)
print(json.dumps(dict(status='PASS',pptx=str(ppt),archive=str(archive),slides=counts),ensure_ascii=False))
