import argparse,csv,json,shutil
from pathlib import Path
import numpy as np,torch
from common import ROOT,read,write,sha,verify,utc,state_digest
from network import Model

PAGE='''<!doctype html><html lang="zh"><meta charset="utf-8"><title>PPCAM 去S：A/C双组对照</title>
<style>body{font:16px system-ui;background:#f2f5f7;color:#192b3b;margin:20px}header{position:sticky;top:0;background:#f2f5f7;z-index:2;padding:10px}article{background:white;margin:20px 0;padding:14px}.grid{display:grid;gap:12px}img{width:100%;display:block}button,select,input{font-size:16px;padding:5px;margin:4px}.note{background:#e2eaf1;padding:14px}small{display:block;min-height:44px}.path{overflow-wrap:anywhere;font-size:13px}</style>
<h1>PPCAM 去S：真实弱监督 / 合成类别预训练</h1>
<div class="note">两个新组均从相同随机参数出发：保留原 PPCAM 骨干及 P 结构线索，完整特征旁路＋轻量 P 修正，objectness 热图取单框，独立全局分类。没有 S 类别特征图乘法，没有框回归，没有框／掩膜监督。A′只用真实类别；C′先合成类别预训练再真实类别微调。新组之间使用相同真实数据、采样顺序、学习率和损失。</div>
<p>主结果固定 final100；合成阶段固定 final20。无 F1／IoU 或看图挑选权重。热图取框采用固定相对阈值0.2、最大连通域、最多一个框，不由图像分类结果门控。新 objectness 颜色是0–1概率；原版PPCAM颜色按图 min/max，不能按颜色直接比较置信度。P 仅为辅助结构图。原版 A/C 是上次完整结果的受签展示复用，没有复用权重初始化。</p>
<p>与旧组相比还改变了预测头、损失、部分学习率与取框区域，不是只删除一个模块的严格单变量对照。类别级监督也可能只找到局部判别区域，不能保证整段涡旋边界。训练重叠逐图标出。</p>
<p><a href="comparison.csv">全部框坐标</a> · <a href="protocol.json">冻结协议</a> · <a href="completion_receipt.json">完整性收据</a></p>
<header><select id="group"><option value="new">两个新组</option><option value="A">A组：原版与去S</option><option value="C">C组：原版与去S</option><option value="all">全部四种结果</option></select><select id="view"><option value="both">框与主热图</option><option value="box">只看框</option><option value="heat">只看主热图</option></select><label><input id="p" type="checkbox">附加P结构图</label><input id="search" placeholder="文件名或编号"><button id="prev">上一页</button><span id="page"></span><button id="next">下一页</button></header><main id="cards"></main>
<script src="data.js"></script><script>
let page=1,rows=DATA;const size=12,titles={oldA:'原 A · PPCAM 真实分类',newA:'新 A′ · 去S 真实弱监督',oldC:'原 C · PPCAM 合成类别预训练',newC:'新 C′ · 去S 合成类别预训练'};
function esc(s){return String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]))}
function render(){const n=Math.max(1,Math.ceil(rows.length/size));page=Math.max(1,Math.min(page,n));const g=document.querySelector('#group').value,keys=g==='A'?['oldA','newA']:g==='C'?['oldC','newC']:g==='all'?['oldA','newA','oldC','newC']:['newA','newC'],v=document.querySelector('#view').value,p=document.querySelector('#p').checked;
document.querySelector('#page').textContent=`第 ${page}/${n} 页 · ${rows.length} 张`;
document.querySelector('#cards').innerHTML=rows.slice((page-1)*size,page*size).map(r=>`<article><b>${r.id} · ${esc(r.relative)}</b><p class="path">${esc(r.image)}</p><p>${r.exact_training_overlap?'与训练图内容相同':r.frame_name_training_overlap?'同帧名训练图片的其他版本':'未命中精确内容或帧名重叠；不保证事件独立'}</p><div class="grid" style="grid-template-columns:repeat(${keys.length+1},minmax(0,1fr))"><section><b>原图</b><small>${r.width}×${r.height}</small><img loading="lazy" src="${r.original}"></section>${keys.map(k=>{let m=r[k];return `<section><b>${titles[k]}</b><small>${m.predictions.length?'单框 '+m.predictions[0].xyxy.map(x=>x.toFixed(1)).join(', '):'无框'}</small>${v!=='heat'?`<img loading="lazy" src="${m.base}_box.jpg">`:''}${v!=='box'?`<img loading="lazy" src="${m.base}_heat.jpg">`:''}${p&&k.startsWith('new')?`<p>辅助 P 结构图</p><img loading="lazy" src="${m.base}_P.jpg">`:''}</section>`}).join('')}</div></article>`).join('');document.querySelector('#prev').disabled=page===1;document.querySelector('#next').disabled=page===n}
for(let k of ['group','view','p'])document.querySelector('#'+k).onchange=render;document.querySelector('#prev').onclick=()=>{page--;render()};document.querySelector('#next').onclick=()=>{page++;render()};document.querySelector('#search').oninput=e=>{let q=e.target.value.toLowerCase();rows=DATA.filter(r=>(r.id+' '+r.relative).toLowerCase().includes(q));page=1;render()};render();</script></html>'''

def main(run):
    run=Path(run);c=read(ROOT/'config.json');verify(read(run/'source_binding.json'));verify(read(ROOT/'data/input_binding.json'))
    rows=read(ROOT/'data/targets.json');baselines=read(ROOT/'data/baselines.json');mapped={};receipts={};orders=[];initial=[]
    for arm in c['arms']:
        for step in ['train','infer']:
            e=read(run/(arm+'_'+step+'_process_exit.json'));assert e['exit_code']==0 and e['durable_wait']
        tr=read(run/arm/'training_receipt.json');inf=read(run/arm/'inference_receipt.json')
        assert tr['status']==inf['status']=='PASS' and not tr['fixture_only']
        assert not tr['historical_weights_loaded'] and not tr['boxes_masks_used'] and not tr['S_branch_exists']
        h=read(run/arm/'history.json');assert sum(r['phase']=='real' for r in h)==c['real_epochs']
        assert sum(r['phase']=='source' for r in h)==(0 if arm=='A_noS_real' else c['source_epochs'])
        records=read(run/arm/'predictions.json');assert len(records)==len(rows)==inf['images']
        mapped[arm]={r['id']:r for r in records};assert len(mapped[arm])==len(rows)
        cp=torch.load(run/arm/'real_final.pt',map_location='cpu',weights_only=False);m=Model(c)
        m.load_state_dict(cp['model'],strict=True);assert state_digest(m)==tr['final_state_sha256'];del m,cp
        orders.append(tr['real_order_sha256']);initial.append(tr['initial_state_sha256']);receipts[arm]={'training':tr,'inference':inf}
    assert len(set(orders))==len(set(initial))==1
    (run/'originals').mkdir(exist_ok=False);data=[]
    mapping={'newA':c['arms'][0],'newC':c['arms'][1],'oldA':'A_PPCAM_real','oldC':'C_PPCAM_synthetic_real'}
    for key in ['oldA','oldC']:
        arm=mapping[key];src=Path(baselines[arm]['path']);shutil.copytree(src/'panels',run/key)
        mapped[key]={r['id']:r for r in read(src/'predictions.json')}
    with (run/'comparison.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['id','image','method','xyxy','maximum_valid_objectness','exact_training_overlap','frame_name_training_overlap']);writer.writeheader()
        for r in rows:
            dst=run/'originals'/(r['id']+Path(r['image']).suffix.lower());shutil.copyfile(r['image'],dst)
            assert sha(dst)==r['image_sha256'];entry={**r,'original':str(dst.relative_to(run)).replace('\\','/')}
            for key,arm in mapping.items():
                rec=mapped[key if key.startswith('old') else arm][r['id']]
                assert rec['image_sha256']==r['image_sha256'] and len(rec['predictions'])<=1
                for p in rec['predictions']:
                    x1,y1,x2,y2=p['xyxy'];assert np.isfinite(p['xyxy']).all() and 0<=x1<x2<=r['width'] and 0<=y1<y2<=r['height']
                base=(key if key.startswith('old') else arm+'/panels')+'/'+r['id']
                assert (run/(base+'_box.jpg')).exists() and (run/(base+'_heat.jpg')).exists()
                entry[key]={'base':base,'predictions':rec['predictions']}
                p=rec['predictions'][0] if rec['predictions'] else {}
                writer.writerow({**{k:r[k] for k in ['id','image','exact_training_overlap','frame_name_training_overlap']},'method':key,
                    'xyxy':json.dumps(p.get('xyxy')),'maximum_valid_objectness':p.get('maximum_valid_objectness','')})
            data.append(entry)
    (run/'index.html').write_text(PAGE,encoding='utf-8');(run/'data.js').write_text('const DATA='+json.dumps(data,ensure_ascii=False,allow_nan=False)+';',encoding='utf-8')
    write(run/'integrity_audit.json',{'status':'PASS','utc':utc(),'target_images':len(rows),'receipts':receipts,
        'matched_new_initialization':True,'matched_new_real_order':True,'F1_IoU_computed':False,
        'scope':'Same-author local completeness check, not localization correctness certification'})
    outputs={str(p.relative_to(run)):sha(p) for p in run.rglob('*') if p.is_file() and p.suffix in {'.json','.pt','.npz','.jpg','.csv','.js','.html'}}
    write(run/'completion_receipt.json',{'status':'PASS','utc':utc(),'target_files':len(rows),'new_methods':c['arms'],
        'baseline_display_reuse_only':True,'outputs_sha256':outputs,'localization_accuracy_certified':False})
    write(ROOT/'latest_completed.json',{'path':str(run),'gallery':str(run/'index.html'),'utc':utc()})
    print('COMPARISON READY '+str(run/'index.html'),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);a=p.parse_args();main(a.run)
