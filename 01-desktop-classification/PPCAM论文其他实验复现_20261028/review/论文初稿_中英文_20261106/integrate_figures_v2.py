from pathlib import Path
import hashlib,json,re,shutil,sys
R=Path(__file__).resolve().parent;V=R/'paper_v2';V.mkdir(exist_ok=True)
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
bindings={}
shutil.copytree(R/'figures',V/'figures',dirs_exist_ok=True)
for lang in ['en','zh']:
    for name in ['architecture','training']:
        src=R/'figures_v2'/f'{name}_{lang}.pdf';dst=V/'figures'/src.name
        shutil.copyfile(src,dst);bindings[str(dst.relative_to(V))]=dict(source=str(src),sha256=sha(src))
    source=R/f'paper_{lang}.tex';s=source.read_text(encoding='utf-8')
    start=s.index(r'\begin{figure}[tbp]\centering')
    end=s.index(r'\label{fig:training}\end{figure}',start)+len(r'\label{fig:training}\end{figure}')
    caps=(
        ['Full B11 architecture with residual PSAM and auxiliary pattern supervision. The complete native feature tensor bypasses the low-rank correction; an independent classifier reads G, while local features feed objectness and box regression. Attention tensors are schematic. The red box is a saved B11 seed26 prediction on the displayed real image, not ground truth. B11 freezes vision; U3/U6 use the visual parameters specified in Methods.',
         'Two-stage B11 training. Synthetic images are procedurally rendered with ChatGPT assistance from user descriptions and morphology references, rather than observations or individually sampled image-generator outputs. Synthetic labels, boxes and masks provide spatial constraints. Real images supply image labels for classification and presence; synthetic replay retains spatial supervision. The visual encoder remains frozen in this base configuration.']
        if lang=='en' else
        ['完整B11架构及残差PSAM、辅助模式约束细节。原生完整特征旁路与低秩修正相加；独立分类器读取G，局部特征供给objectness与框回归头。特征及注意力矩阵为示意；红框为所示真实图像的既有B11种子26预测，并非真值。B11冻结视觉编码器，U3/U6的解冻范围见方法正文。',
         'B11两阶段训练流程。合成图由ChatGPT辅助编写程序，依据用户描述与形态参考进行渲染，并非真实观测或逐张调用图像生成模型的输出。合成类别、框及掩膜提供空间约束；真实图像仅以图像级标签约束分类及presence，合成回放保留空间监督。此基础配置始终冻结视觉编码器。'])
    blocks=[]
    for name,cap in zip(['architecture','training'],caps):
        blocks.append(r'\begin{figure}[p]\centering'+'\n'+r'\includegraphics[width=\linewidth]{figures/'+f'{name}_{lang}.pdf'+'}\n'+r'\caption{'+cap+r'}\label{fig:'+name+r'}\end{figure}')
    out=s[:start]+'\n'.join(blocks)+s[end:]
    (V/f'paper_{lang}.tex').write_text(out,encoding='utf-8')
shutil.copyfile(R/'compile_all.ps1',V/'compile_all.ps1')
(V/'figure_bindings.json').write_text(json.dumps(dict(status='PREPARED',bindings=bindings,original_sources={f'paper_{l}.tex':sha(R/f'paper_{l}.tex') for l in ['en','zh']},scope='Only figures1/2 and their captions changed. Methods, tables and measured results preserved.',new_inference=0,new_optimization=0),ensure_ascii=False,indent=2),encoding='utf-8')
print(V)
