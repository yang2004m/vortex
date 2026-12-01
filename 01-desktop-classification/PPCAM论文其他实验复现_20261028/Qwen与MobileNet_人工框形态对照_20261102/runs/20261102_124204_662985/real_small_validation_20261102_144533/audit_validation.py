"""CPU-only integrity/coordinate audit, no threshold changes and no full-image F1."""
from pathlib import Path
import sys,json,hashlib,csv
import numpy as np
from PIL import Image
OUT=Path(__file__).resolve().parent;RUN=OUT.parent;ROOT=RUN.parents[1]
sys.path.insert(0,str(ROOT))
from common import read,write,sha,utc
from metrics import iou_matrix
def main():
    assert read(OUT/'process_exit.json')['exit_code']==0 and not (ROOT/'active_run.lock').exists()
    selection=read(OUT/'selection_manifest.json');protocol=read(OUT/'protocol.json');summary=read(OUT/'observed_annotation_summary.json')
    ids={r['id'] for r in selection['records']};assert len(ids)==30
    assert len({r['recorded_date'] for r in selection['records']})==30
    assert not ids&set(selection['excluded_design_ids'])
    assert not {r['recorded_date'] for r in selection['records']}&set(selection['excluded_synthesis_parent_dates'])
    assert sha(ROOT/'models.py')==sha(RUN/'training_source/models.py')==sha(OUT/'source/models.py')
    for r in selection['records']:
        assert sha(OUT/r['input_copy'])==r['sha256']
        with Image.open(OUT/r['input_copy']) as im:assert im.size==(440,440)
    diagnostics={}
    for arm in ['mobilenet','qwen']:
        rows=read(OUT/f'predictions_{arm}.json');assert {r['id'] for r in rows}==ids
        assert sha(RUN/arm/'best.pt')==protocol['checkpoint_sha256'][arm]
        assert read(OUT/f'receipt_{arm}.json')['new_optimization']==0
        matched=0;outputs_on_positives=0;ratios=[];center_errors=[];max_ious=[]
        for r in rows:
            a=np.load(OUT/'images'/f"{r['id']}_{arm}_raw.npz")
            logits=a['objectness_logits'];raw=a['raw_boxes'];assert logits.shape==(14,14) and raw.shape==(4,14,14)
            index=int(logits.argmax());y,x=divmod(index,14);v=raw[:,y,x].astype(float)
            cx=(x+.5+.5*np.tanh(v[0]))/14;cy=(y+.5+.5*np.tanh(v[1]))/14
            w,h=1/(1+np.exp(-v[2:]))
            box=np.clip([cx-w/2,cy-h/2,cx+w/2,cy+h/2],0,1)*440
            assert np.allclose(box,r['candidate']['xyxy'],atol=1e-4)
            score=1/(1+np.exp(-float(logits[y,x])));assert abs(score-r['candidate']['score'])<1e-6
            assert r['output_present']==(r['candidate']['score']>=protocol['score_thresholds'][arm])
            m=iou_matrix(r['output_boxes'],r['known_boxes'])
            matched+=int(m.max()>=.5) if m.size else 0
            if r['known_boxes'] and r['output_present']:
                outputs_on_positives+=1;p=np.array(r['output_boxes'][0]);g=np.array(r['known_boxes'][0])
                ratios.append(float(np.prod(p[2:]-p[:2])/np.prod(g[2:]-g[:2])))
                center_errors.append(float(np.linalg.norm((p[:2]+p[2:]-g[:2]-g[2:])/2)))
                max_ious.append(float(m.max()))
        assert matched==summary[arm]['matched_known_boxes_at_iou_0_5']
        assert summary[arm]['known_annotation_recall']==matched/20
        assert summary[arm]['precision'] is None and summary[arm]['f1'] is None
        diagnostics[arm]={'positive_images_with_output':outputs_on_positives,'positive_images_without_output':20-outputs_on_positives,
            'conditional_on_output_in_20_existing_positive_images':True,'median_predicted_area_divided_by_known_box_area':float(np.median(ratios)),
            'median_center_distance_original_pixels':float(np.median(center_errors)),
            'median_iou_with_known_box_among_output_positive_images':float(np.median(max_ious)),
            'raw_output_decode_and_440_coordinate_audit':'PASS'}
    size=sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file());assert size<512*1024**2
    write(OUT/'integrity_audit.json',{'utc':utc(),'status':'PASS','images':30,'same_checkpoints_and_thresholds':True,'model_input_full_image_no_box_prompt':True,
        'decode_coordinates_verified_against_raw_tensors':True,'new_forward_in_audit':0,'new_optimization_in_audit':0,
        'real_precision_f1_not_computed':True,'diagnostics':diagnostics,'output_bytes':size})
    lines=['# 真实30张固定模型小样本验证','',
        '本轮没有微调、没有改阈值。固定20张已有清晰单框的真实图和10张旧人工记录为无目标的真实图，来自30个记录日期，避开已展示的20张、已分析的形态参考、已知设计参考及5张合成父图的记录日期。日期只是来源隔离代理，本批仍属于开发验证。','',
        '| 模型 | 匹配已有20个框 | 已标目标检出率@IoU0.5 | 30张中有输出 | 阈值 |','|---|---:|---:|---:|---:|']
    for a,s in summary.items():lines.append(f"| {a} | {s['matched_known_boxes_at_iou_0_5']}/20 | {s['known_annotation_recall']:.1%} | {s['output_images']}/30 | {s['score_threshold']} |")
    lines+=['','原图均为440×440，全图缩放448输入、14×14定位头解码，再还原原图440坐标。已从保存的原始logits和raw_box逐一重算最高候选分数及xyxy，数值一致；没有发现坐标还原或显示对应错误。',
        '由于用户此前明确提示可能漏标，未匹配预测保留为待审，不自动计为FP；不输出完整Precision和定位F1。这里的检出率只针对这20个已有框，不是全体真实目标的完整Recall。',
        '实际查看了全部30张原图拼图和6页原图/Qwen/MobileNet对照。可见未出框，以及输出范围比已有局部框更宽等现象；是否匹配到另一处未标目标需人工判断，不能将所有未匹配输出都称为误检。','']
    for a,d in diagnostics.items():lines.append(f"{a}：20张已有框图中，{d['positive_images_with_output']}张有输出，{d['positive_images_without_output']}张无输出；在有输出的这些图中，预测框面积/已有框面积的中位数为{d['median_predicted_area_divided_by_known_box_area']:.2f}，中心距离中位数为{d['median_center_distance_original_pixels']:.1f}像素。这些条件统计用于诊断，不是阈值调优或误检确认。")
    lines+=['','结论：这小批数据上，两种模型直接迁移的定位匹配能力均较弱。Qwen匹配2个、MobileNet匹配1个，差1个目标不足以证明稳定优劣。合成测试F1不能外推为真实定位F1。',
        '新增计数：两个编码器各30张真实前向，定位头各30张前向，新增优化0。没有重跑此前20张预览，没有使用真实标注进行参数更新或分数校准。所有30张预测、空输出、分数、原始张量、已有标注和来源SHA均保留。']
    (OUT/'验证说明.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    write(OUT/'technical_visual_review.json',{'actually_viewed_original_montage_images':30,'actually_viewed_comparison_pages':6,
        'scope':'same-author technical visual review; not independent semantic acceptance','unmatched_predictions':'pending user review','new_forward':0,'new_optimization':0})
    print(json.dumps(diagnostics,ensure_ascii=False))
if __name__=='__main__':main()
