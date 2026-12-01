"""CPU-only display of exact text strings; never loads an encoder."""
import html
from mm.common import ROOT,read
from mm.text import records

def main():
    p=read(ROOT/'prompts.json');sections=[]
    for bank,title in [('morphology','形态文本：实际候选方案'),('category','类别文本：控制实验M2')]:
        cards=[]
        for i,text in records(p,bank):
            proto=p['prototypes'][i]
            cards.append(f'<article><b>{html.escape(proto["id"])}</b><pre>{html.escape(text)}</pre></article>')
        sections.append(f'<h2>{title}</h2>'+''.join(cards))
    page='''<!doctype html><html lang="zh"><meta charset="utf-8"><title>文本编码器的实际输入</title>
<style>body{max-width:1000px;margin:40px auto;padding:0 20px;color:#203047;font:17px/1.7 system-ui}h1{font-size:30px}h2{font-size:23px;margin-top:35px}article{border:1px solid #d4deea;border-left:4px solid #447aa5;padding:16px;margin:12px 0;background:#f8fafc}pre{white-space:pre-wrap;overflow-wrap:anywhere;font:15px/1.6 monospace}.note{padding:18px;background:#fff4dc}li{margin:8px 0}</style>
<h1>Qwen文本编码器：逐条实际输入</h1>
<p>模型：Qwen/Qwen3-Embedding-0.6B。以下展示最终拼接字符串，包含固定Instruct和Query。每条得到1024维向量，同一原型3条取归一化平均。</p>
<div class="note">当前代码与CPU自检已完成；未运行真实Qwen文字编码或正式训练。已有数据只能可靠支持指定局部回折／平滑桥接，尚未提供可靠的S形、螺旋细分类标签。</div>
<ul><li>局部回折：极光带弯回来，出现局部开放折返。</li><li>平滑桥接：该指定局部由平滑极光带经过，不形成折返；不表示整图没有其他目标。</li><li>不包含图像标签、框坐标、预测结果或逐图答案。同一文本库用于每张图。</li><li>形态方案使用前6条；类别控制组使用后6条。两组缓存总共编码12条文字，不会每个batch重新运行冻结文本模型。</li><li>这不是让Qwen写解释，而是把文字变成可与局部视觉特征比较的向量。</li></ul>
'''+''.join(sections)+'<p>原始配置：<a href="prompts.json">prompts.json</a>；运行说明：<a href="README.md">README.md</a>。</p></html>'
    target=ROOT/'文本输入说明.html';target.write_text(page,encoding='utf-8');print(target)

if __name__=='__main__':main()
