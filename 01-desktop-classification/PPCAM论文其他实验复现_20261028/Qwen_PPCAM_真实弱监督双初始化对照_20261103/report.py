"""CPU reporting from saved outputs only; no selective real-case picking."""
import argparse,html
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from common import read,write,sha,utc
def report(run):
    run=Path(run);assert read(run/'integrity_audit.json')['status']=='PASS';out=run/'review';out.mkdir(exist_ok=False);records=[];cards=[]
    for arm in ['original_init','C_init']:
        p=run/arm;s=read(p/'summary.json')
        for prefix in ['initial','selected','final']:
            st=read(p/f'{prefix}_synthetic_test_metrics.json');rk=read(p/f'{prefix}_real_known_metrics.json');ru=read(p/f'{prefix}_real_unboxed_metrics.json')
            records.append({'arm':arm,'checkpoint':prefix,'selected_epoch':s['state']['selected_epoch'],'total_updates':s['counts']['optimization_updates'],
                'synthetic_box_f1':st['localization']['f1'],'real_known_matches':rk['known_matches'],'real_known_targets':rk['known_targets'],
                'real_known_mean_best_iou':rk['known_mean_best_iou'],'real_unboxed_class_macro_f1':ru['classification']['macro_f1'],
                'real_unboxed_positive_recall':ru['classification']['classes'][1]['recall'],'real_localization_f1':None})
        for prefix in ['initial','selected']:
            rows=read(p/f'{prefix}_real_known_predictions.json');raw=np.load(p/f'{prefix}_real_known_raw.npz')
            for i,r in enumerate(rows[:12]):
                im=Image.open(r['image']).convert('RGB');d=ImageDraw.Draw(im)
                for b in r['known_boxes']:d.rectangle(b,outline='#56B4E9',width=3)
                for b in r['predictions']:d.rectangle(b['xyxy'],outline='#E69F00',width=3)
                sheet=Image.new('RGB',(1760,470),(245,245,245));sheet.paste(im,(0,0));dr=ImageDraw.Draw(sheet)
                dr.text((5,445),arm+' '+prefix+' GT=blue pred=orange',fill='black')
                for col,k in enumerate(['P','S','R'],1):
                    a=np.uint8(np.clip(raw[k][i],0,1)*255);z=Image.fromarray(a).convert('RGB').resize((440,440),Image.Resampling.BILINEAR)
                    sheet.paste(z,(440*col,0));dr.text((440*col+8,445),k+' fixed scale [0,1]',fill='black')
                name=f'{arm}_{prefix}_{i:03}.png';sheet.save(out/name)
                cards.append(f'<figure><figcaption>{arm} {prefix}: {html.escape(r["id"])}</figcaption><img loading="lazy" src="{name}"></figure>')
    write(out/'results.json',records)
    body=''
    for r in records:
        vals=[r['arm'],r['checkpoint'],r['selected_epoch'],r['total_updates'],f"{r['synthetic_box_f1']:.4f}",f"{r['real_known_matches']}/{r['real_known_targets']}",f"{r['real_unboxed_class_macro_f1']:.4f}",f"{r['real_unboxed_positive_recall']:.4f}"]
        body+='<tr>'+''.join(f'<td>{v}</td>' for v in vals)+'</tr>'
    text='''<!doctype html><meta charset="utf-8"><title>真实弱监督双初始化对照</title><style>body{font:17px system-ui;margin:26px;background:#f5f7f9;color:#182838}td,th{padding:10px;border:1px solid #789}img{width:100%}figure{margin:25px 0}</style><h1>原权重与C组初始化：相同真实弱监督适配</h1><p>Qwen及P冻结，仅训练1154个S参数。真实原图和Brightness1.15缓存用于分类与S一致性；合成训练掩膜监督用于保留局部形态。两组同采样、同预算、新建优化器、同学习率；无新增编码器前向。</p><p>权重按真实93图验证分类宏F1选择，同分按BCE、再按更早轮次；包含第0轮候选。统一出框响应阈值0.5，IoU匹配阈值0.5。真实框不进入训练、选权重、阈值调整。initial/selected/final分别是各组起点、验证选择、最后一轮，不能混淆。</p><p>已知真实标注可能漏框，定位F1留空；142图是使用过的开发诊断集，并非独立盲测。77图只计算图像分类。日期划分不相交，但物理事件独立性未获认证；合成母形态仍是3/1/1，原掩膜与设计框范围差异没有在本次对照中修复。单种子试验不证明统计显著性。</p><table><tr><th>初始化</th><th>检查点</th><th>选中轮次</th><th>正式总更新</th><th>合成框F1</th><th>真实已知匹配</th><th>真实77图分类宏F1</th><th>真实77图正类召回</th></tr>'''+body+'</table><p>图册顺序：原图、P、S、R；蓝框已有标注、橙框预测。固定前12例，没有按效果挑选；自动生成待实际读图，完整性通过不代表定位准确性通过。</p>'+''.join(cards)
    (out/'index.html').write_text(text,encoding='utf-8');write(out/'receipt.json',{'status':'BUILT_VISUAL_PENDING','utc':utc(),'index_sha256':sha(out/'index.html'),'new_model_forwards':0,'updates':0})
    print('REPORT '+str(out/'index.html'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);report(p.parse_args().run)
