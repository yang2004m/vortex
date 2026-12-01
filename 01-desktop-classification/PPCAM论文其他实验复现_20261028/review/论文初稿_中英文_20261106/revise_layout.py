from pathlib import Path
R=Path(__file__).resolve().parent
p=R/'build_manuscript.py';s=p.read_text(encoding='utf-8').replace("widths='lp{83mm}rr'","widths='lp{79mm}rr'")
for a,b in [('of35','of 35'),('All35','All 35'),('for32','for 32'),('on354','on 354'),('on the354','on the 354'),('the234','the 234'),('fixed93','fixed 93'),('Worth16x16','Worth 16x16'),('CVPR,20','CVPR, 20'),('ICLR,20','ICLR, 20'),('IROS,20','IROS, 20'),('WACV,20','WACV, 20')]:s=s.replace(a,b)
p.write_text(s,encoding='utf-8')
p=R/'content_en.tex';s=p.read_text(encoding='utf-8')
start=s.index('Here $W_');end=s.index('\n\n',start)
s=s[:start]+r'''Here $W_\downarrow$ and $W_\uparrow$ are $1\times1$ convolutions, and $t_{\rm cls}$ is a trainable structural token. The positional encoding $E$ repeats four components: $x$, $y$, $\sin(\pi x)$, and $\sin(\pi y)$, each scaled by 0.02. The scalar $\gamma$ is initialized to one. Both weight and bias of $W_\uparrow$ are initialized to zero, so $G=F$ at initialization. The classifier token is internal to PSAM; image classification uses the pooled corrected feature rather than this token directly.'''+s[end:]
s=s.replace('Three closed-form, source-training-fitted box baselines','Three fixed-box baselines, fitted only to source-training boxes,')
needle=next(line for line in s.splitlines() if line.startswith('\\subsection{Architecture and capacity'))
s=s.replace(needle,needle+'\n@@HISTORICAL@@\n'+r'''Table~\ref{tab:historical} preserves the original validation setting. B11 classification accuracy is 82.44\% versus 65.95\% for B00, yet BCE is higher (1.4443 versus 0.5856). Improved decision accuracy does not imply improved probability quality. The original frozen suite ran on a reported NVIDIA GeForce RTX 4080 SUPER with PyTorch 2.5.1+cu124; training receipts, rather than a proposed rental specification, define the hardware record. These training costs exclude initial feature encoding and subsequent reporting/inference.''')
p.write_text(s,encoding='utf-8')
p=R/'content_zh.tex';s=p.read_text(encoding='utf-8');needle=next(line for line in s.splitlines() if line.startswith('\\subsection{架构与容量'))
s=s.replace(needle,needle+'\n@@HISTORICAL@@\n'+r'''表\ref{tab:historical}保留了原始验证口径：B11分类accuracy为82.44\%，B00为65.95\%，但BCE反而较高（1.4443对0.5856），说明判断准确率上升不等于概率质量全面改善。原冻结消融的实际收据记录为NVIDIA GeForce RTX 4080 SUPER、PyTorch 2.5.1+cu124，而不是最初讨论的租赁型号。训练成本不含最初特征编码及之后的报告／推理。''')
p.write_text(s,encoding='utf-8')
print('layout_and_historical_context_updated')
