import argparse,csv,json,shutil
from pathlib import Path
import numpy as np,torch
from common import ROOT,read,write,sha,verify,utc,state_digest
from network import Model

PAGE='''<!doctype html><html lang="zh"><meta charset="utf-8"><title>Qwen特征＋原版PPCAM</title>
<style>body{font:16px system-ui;background:#f2f5f7;color:#192c3b;margin:20px}header{position:sticky;top:0;background:#f2f5f7;z-index:2;padding:10px}article{background:white;margin:20px 0;padding:14px}.grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}img{width:100%;display:block}small{display:block;min-height:45px}button,input,select{font-size:16px;padding:5px;margin:4px}.note{background:#e2ebf1;padding:15px}.path{overflow-wrap:anywhere;font-size:13px}</style>
<h1>原版PPCAM / Qwen视觉前端＋PPCAM</h1>
<div class="note">冻结官方Qwen视觉编码器→2560到512维度映射→原8层耦合块→原两类S头与全局分类。保留P、S和P×S，没有objectness或框回归。原8层耦合Transformer仍作为任务模块，不能称为已彻底删除。仅真实图类别训练100轮，主结果固定final100。</div>
<p>Qwen本身也是ViT。两组在基础预训练、冻结方式、维度映射、14×14/20×20网格及输入标准化方面不同，不是单变量骨干优劣证明。原A结果受签展示复用，未载入权重初始化。热图按图归一化，不代表跨模型可比较的置信度。此轮不计算F1或IoU。</p>
<p><a href="comparison.csv">全部框坐标</a> · <a href="protocol.json">冻结协议</a> · <a href="completion_receipt.json">完整性收据</a></p>
<header><select id="view"><option value="both">框＋定位热图</option><option value="box">只看框</option><option value="heat">只看定位热图</option></select><label><input id="aux" type="checkbox">展开新模型P/S</label><input id="search" placeholder="文件名或编号"><button id="prev">上一页</button><span id="page"></span><button id="next">下一页</button></header><main id="cards"></main>
<script src="data.js"></script><script>
let page=1,rows=DATA;const size=12;
function esc(s){return String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]))}
function render(){let n=Math.max(1,Math.ceil(rows.length/size));page=Math.max(1,Math.min(page,n));let v=document.querySelector('#view').value,aux=document.querySelector('#aux').checked;document.querySelector('#page').textContent=`第 ${page}/${n} 页 · ${rows.length} 张`;
document.querySelector('#cards').innerHTML=rows.slice((page-1)*size,page*size).map(r=>`<article><b>${r.id} · ${esc(r.relative)}</b><p class="path">${esc(r.image)}</p><p>${r.exact_training_overlap?'与训练图内容相同':r.frame_name_training_overlap?'训练集同帧名的其他版本':'未命中精确内容或帧名重叠；不保证事件独立'}</p><div class="grid"><section><b>原图</b><small>${r.width}×${r.height}</small><img loading="lazy" src="${r.original}"></section>${['baseline','qwen'].map(k=>{let m=r[k];return `<section><b>${k==='baseline'?'原版PPCAM A组':'Qwen视觉前端＋原PPCAM'}</b><small>${m.predictions.length?'单框 '+m.predictions[0].xyxy.map(x=>x.toFixed(1)).join(', '):'无框'}</small>${v!=='heat'?`<img loading="lazy" src="${m.base}_box.jpg">`:''}${v!=='box'?`<img loading="lazy" src="${m.base}_heat.jpg">`:''}${aux&&k==='qwen'?`<p>P：结构注意力</p><img loading="lazy" src="${m.base}_P.jpg"><p>S：正类特征，有正负值，显示归一化</p><img loading="lazy" src="${m.base}_S.jpg">`:''}</section>`}).join('')}</div></article>`).join('');document.querySelector('#prev').disabled=page===1;document.querySelector('#next').disabled=page===n}
document.querySelector('#view').onchange=render;document.querySelector('#aux').onchange=render;document.querySelector('#prev').onclick=()=>{page--;render()};document.querySelector('#next').onclick=()=>{page++;render()};document.querySelector('#search').oninput=e=>{let q=e.target.value.toLowerCase();rows=DATA.filter(r=>(r.id+' '+r.relative).toLowerCase().includes(q));page=1;render()};render();</script></html>'''

def main(run):
    run=Path(run);c=read(ROOT/'config.json');verify(read(run/'source_binding.json'));verify(read(ROOT/'data/input_binding.json'))
    for step in ['train','infer']:
        e=read(run/(step+'_process_exit.json'));assert e['exit_code']==0 and e['durable_wait']
    out=run/'Qwen_PPCAM';tr=read(out/'training_receipt.json');inf=read(out/'inference_receipt.json')
    assert tr['status']==inf['status']=='PASS' and not tr['fixture_only'] and not tr['historical_head_weights_loaded']
    assert tr['S_P_coupling_preserved'] and not tr['boxes_masks_used']
    h=read(out/'history.json');assert len(h)==c['epochs'] and h[-1]['epoch']==c['epochs']
    cp=torch.load(out/'final.pt',map_location='cpu',weights_only=False);m=Model(c);m.load_state_dict(cp['model'],strict=True)
    assert state_digest(m)==tr['final_state_sha256'];del m,cp
    baseline=Path(read(ROOT/'data/baseline.json')['path']);bt=read(baseline/'training_receipt.json')
    assert tr['real_order_sha256']==bt['real_order_sha256'],'Real sample order changed'
    targets=read(ROOT/'data/targets.json');new={r['id']:r for r in read(out/'predictions.json')};old={r['id']:r for r in read(baseline/'predictions.json')}
    assert len(new)==len(old)==len(targets)==inf['target_images']
    (run/'originals').mkdir(exist_ok=False);shutil.copytree(baseline/'panels',run/'baseline');data=[]
    with (run/'comparison.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['id','image','method','xyxy','classification_logits','frame_name_training_overlap']);writer.writeheader()
        for r in targets:
            dst=run/'originals'/(r['id']+Path(r['image']).suffix.lower());shutil.copyfile(r['image'],dst);assert sha(dst)==r['image_sha256']
            item={**r,'original':str(dst.relative_to(run)).replace('\\','/')}
            for key,records,base in [('baseline',old,'baseline'),('qwen',new,'Qwen_PPCAM/panels')]:
                rec=records[r['id']];assert rec['image_sha256']==r['image_sha256'] and len(rec['predictions'])<=1
                for b in rec['predictions']:
                    x1,y1,x2,y2=b['xyxy'];assert np.isfinite(b['xyxy']).all() and 0<=x1<x2<=r['width'] and 0<=y1<y2<=r['height']
                item[key]={'base':base+'/'+r['id'],'predictions':rec['predictions']}
                for suffix in ['_box.jpg','_heat.jpg']:assert (run/(base+'/'+r['id']+suffix)).exists()
                writer.writerow({'id':r['id'],'image':r['image'],'method':key,'xyxy':json.dumps(rec['predictions'][0]['xyxy'] if rec['predictions'] else None),
                    'classification_logits':json.dumps(rec['classification_logits']),'frame_name_training_overlap':r['frame_name_training_overlap']})
            data.append(item)
    (run/'index.html').write_text(PAGE,encoding='utf-8');(run/'data.js').write_text('const DATA='+json.dumps(data,ensure_ascii=False,allow_nan=False)+';',encoding='utf-8')
    write(run/'integrity_audit.json',{'status':'PASS','utc':utc(),'training':tr,'inference':inf,'matched_real_sample_order':True,
        'F1_IoU_computed':False,'scope':'Local completeness check, not semantic localization certification'})
    outputs={str(p.relative_to(run)):sha(p) for p in run.rglob('*') if p.is_file() and p.suffix in {'.json','.pt','.jpg','.npz','.js','.html','.csv'}}
    write(run/'completion_receipt.json',{'status':'PASS','utc':utc(),'target_files':len(targets),'outputs_sha256':outputs,'localization_accuracy_certified':False})
    write(ROOT/'latest_completed.json',{'path':str(run),'gallery':str(run/'index.html'),'utc':utc()});print('OPEN '+str(run/'index.html'),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);a=p.parse_args();main(a.run)
