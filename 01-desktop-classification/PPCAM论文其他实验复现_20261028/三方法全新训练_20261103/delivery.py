import argparse,csv,json,shutil
from pathlib import Path
import numpy as np
import torch
from common import ROOT,read,write,sha,verify,utc,state_digest

PAGE='''<!doctype html><html lang="zh"><meta charset="utf-8"><title>三种方法：全新训练最终对比</title>
<style>body{font:16px system-ui;background:#f2f5f7;color:#182838;margin:20px}header{position:sticky;top:0;background:#f2f5f7;padding:12px;z-index:2}article{background:white;margin:20px 0;padding:14px}.grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px}img{width:100%;display:block}button,input,select{font-size:16px;padding:5px;margin:4px}.note{background:#e1eaf0;padding:15px}small{display:block;min-height:48px}.path{overflow-wrap:anywhere;font-size:13px}</style>
<h1>原图与三种方法：单框定位、热力图</h1><div class="note">A：code_stable PPCAM 真实图分类训练。B：冻结官方 Qwen＋全新 PSAM/检测头，合成框/掩膜预训练后真实图像级微调。C：同一个 code_stable PPCAM，合成类别预训练后真实类别微调。所有可训练参数重新初始化，没有加载历史实验权重。主结果使用预先固定的最终轮次，无 F1 计算或按看图效果选择。</div>
<p>PPCAM 热图按每张图 min/max 显示；Qwen 主热图为 objectness 概率，色阶固定 0–1。两种热图数值含义不同，不能用颜色深浅直接比较置信度。橙框为最多一个输出，不按图像分类结果强行隐藏框；没有有效候选时保留无框。此前参与训练的图片会标注，本页不是独立性能证明。</p>
<p><a href="comparison.csv">下载全部框坐标</a> · <a href="protocol.json">本次冻结协议</a> · <a href="completion_receipt.json">完整性收据</a></p>
<header><select id="view"><option value="both">框＋热力图</option><option value="box">只看框</option><option value="heat">只看主热图</option></select><label><input id="pattern" type="checkbox">展示 Qwen 辅助 P 图</label><input id="search" placeholder="搜索文件名或编号"><button id="prev">上一页</button><span id="page"></span><button id="next">下一页</button></header><main id="cards"></main>
<script src="data.js"></script><script>
const titles=['A · PPCAM 纯真实弱监督','B · Qwen＋PSAM','C · PPCAM 合成类别预训练'];let page=1;const size=12;let rows=DATA;
function esc(s){return String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]))}
function render(){let n=Math.max(1,Math.ceil(rows.length/size));page=Math.max(1,Math.min(n,page));document.querySelector('#page').textContent=`第 ${page}/${n} 页 · ${rows.length} 张`;
let mode=document.querySelector('#view').value,pattern=document.querySelector('#pattern').checked;
document.querySelector('#cards').innerHTML=rows.slice((page-1)*size,page*size).map(r=>`<article><b>${r.id} · ${esc(r.relative)}</b><p class="path">${esc(r.image)}</p><p>${r.exact_training_overlap?'与真实训练图内容相同':r.frame_name_training_overlap?'与训练集同一帧名的其他版本':'未发现精确内容或帧名重叠；不保证事件独立'}</p><div class="grid"><section><b>原图</b><small>${r.width}×${r.height}</small><img loading="lazy" src="${r.original}"></section>${r.methods.map((m,i)=>`<section><b>${titles[i]}</b><small>${m.predictions.length?'单框 '+m.predictions[0].xyxy.map(v=>v.toFixed(1)).join(', '):'无有效候选，未输出框'}</small>${mode!=='heat'?`<img loading="lazy" src="${m.base}_box.jpg">`:''}${mode!=='box'?`<img loading="lazy" src="${m.base}_heat.jpg">`:''}${pattern&&i===1?`<p>辅助结构 P（不是主定位热图）</p><img loading="lazy" src="${m.base}_pattern.jpg">`:''}</section>`).join('')}</div></article>`).join('');
document.querySelector('#prev').disabled=page===1;document.querySelector('#next').disabled=page===n}
document.querySelector('#prev').onclick=()=>{page--;render()};document.querySelector('#next').onclick=()=>{page++;render()};document.querySelector('#view').onchange=render;document.querySelector('#pattern').onchange=render;document.querySelector('#search').oninput=e=>{let q=e.target.value.toLowerCase();rows=DATA.filter(r=>(r.id+' '+r.relative).toLowerCase().includes(q));page=1;render()};render();</script></html>'''

def main(run):
    from stable_api import model as stable_model
    from network import Model
    run=Path(run);c=read(ROOT/'config.json');verify(read(run/'source_binding.json'));verify(read(ROOT/'data/input_binding.json'))
    rows=read(ROOT/'data/targets.json');sets={};receipts={};orders=[];initial=[]
    for arm in c['arms']:
        for step in [arm+'_train',arm+'_infer']:
            assert read(run/(step+'_process_exit.json'))['exit_code']==0
            assert read(run/(step+'_process_exit.json'))['durable_wait'] is True
        tr=read(run/arm/'training_receipt.json');inf=read(run/arm/'inference_receipt.json')
        assert tr['status']==inf['status']=='PASS' and tr['old_experiment_weights_loaded'] is False
        assert inf['counts']['target_forwards']==len(rows)
        records=read(run/arm/'predictions.json');assert len(records)==len(rows)
        sets[arm]={r['id']:r for r in records};assert len(sets[arm])==len(rows)
        orders.append(tr['real_order_sha256']);receipts[arm]={'training':tr,'inference':inf}
        h=read(run/arm/'history.json');assert sum(r['phase']=='real' for r in h)==c['real_epochs']
        assert sum(r['phase']=='source' for r in h)==(0 if arm=='A_PPCAM_real' else c['source_epochs'])
        cp=torch.load(run/arm/'real_final.pt',map_location='cpu',weights_only=False)
        m=Model('residual_psam',c) if arm=='B_Qwen_PSAM' else stable_model()
        m.load_state_dict(cp['model'],strict=True);assert state_digest(m)==tr['final_state_sha256'];del m,cp
        if arm!='B_Qwen_PSAM':initial.append(tr['initial_state_sha256'])
    assert len(set(orders))==1,'Real training sample order differs between arms'
    assert len(set(initial))==1,'PPCAM arms did not share a fresh seed initialization'
    target_dir=Path(read(run/'protocol.json')['target_directory'])
    extensions={'.jpg','.jpeg','.png','.bmp','.tif','.tiff','.webp'}
    assert {str(p) for p in target_dir.rglob('*') if p.is_file() and p.suffix.lower() in extensions}=={r['image'] for r in rows},'Target folder inventory changed'
    originals=run/'originals';originals.mkdir(exist_ok=False);data=[]
    with (run/'comparison.csv').open('w',encoding='utf-8-sig',newline='') as f:
        fields=['id','image','image_sha256','method','xyxy','score','exact_training_overlap','frame_name_training_overlap'];writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        for r in rows:
            dst=originals/(r['id']+Path(r['image']).suffix.lower());shutil.copyfile(r['image'],dst);assert sha(dst)==r['image_sha256']
            row={**r,'original':str(dst.relative_to(run)).replace('\\','/'),'methods':[]}
            for arm in c['arms']:
                rec=sets[arm][r['id']];assert rec['image_sha256']==r['image_sha256'] and len(rec['predictions'])<=1
                for b in rec['predictions']:
                    x1,y1,x2,y2=b['xyxy'];assert np.isfinite(b['xyxy']).all() and 0<=x1<x2<=r['width'] and 0<=y1<y2<=r['height']
                base=arm+'/panels/'+r['id'];assert (run/(base+'_heat.jpg')).exists() and (run/(base+'_box.jpg')).exists()
                row['methods'].append({'base':base,'predictions':rec['predictions']})
                pred=rec['predictions'][0] if rec['predictions'] else {}
                writer.writerow({**{k:r[k] for k in ['id','image','image_sha256','exact_training_overlap','frame_name_training_overlap']},'method':arm,'xyxy':json.dumps(pred.get('xyxy')),'score':pred.get('score','')})
            data.append(row)
    (run/'data.js').write_text('const DATA='+json.dumps(data,ensure_ascii=False,allow_nan=False)+';',encoding='utf-8')
    (run/'index.html').write_text(PAGE,encoding='utf-8')
    write(run/'integrity_audit.json',{'status':'PASS','utc':utc(),'methods':receipts,'target_files':len(rows),
        'matched_PPCAM_fresh_initialization':True,'matched_real_sample_order':True,'F1_computed':False,
        'scope':'Same-author local integrity audit; visual/semantic correctness has not been certified'})
    outputs={str(p.relative_to(run)):sha(p) for p in run.rglob('*') if p.is_file() and p.suffix in {'.pt','.npz','.jpg','.json','.html','.js','.csv'}}
    write(run/'completion_receipt.json',{'status':'PASS','utc':utc(),'target_files':len(rows),'methods':c['arms'],
        'outputs_sha256':outputs,'localization_accuracy_certified':False,'old_experiment_weights_loaded':False})
    write(ROOT/'latest_completed.json',{'path':str(run),'gallery':str(run/'index.html'),'utc':utc()})
    print('COMPLETE: '+str(run/'index.html'),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);a=p.parse_args();main(a.run)
