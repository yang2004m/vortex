"""CPU posthoc box matching against user-supplied INCOMPLETE annotations.

No model imports, forward passes, threshold search, or changes to frozen inputs.
"""
import csv
import hashlib
import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

ROOT = Path(__file__).resolve().parents[2]
ANNOTATION_ROOT = ROOT.parent/'classification/data/定位集150_v1'
LEGACY = ROOT.parent/'PPCAM原方案复现_20261027'
TZ = timezone(timedelta(hours=8))
IOU_THRESHOLD = 0.5
CONVENTION = 'original_image_xyxy_right_bottom_exclusive'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, obj):
    with path.open('x', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')


def iou_matrix(pred, truth):
    a=np.asarray(pred,dtype=float).reshape(-1,4); b=np.asarray(truth,dtype=float).reshape(-1,4)
    if not len(a) or not len(b): return np.zeros((len(a),len(b)))
    lo=np.maximum(a[:,None,:2],b[None,:,:2]); hi=np.minimum(a[:,None,2:],b[None,:,2:])
    inter=np.maximum(hi-lo,0).prod(axis=2)
    area_a=(a[:,2:]-a[:,:2]).prod(axis=1); area_b=(b[:,2:]-b[:,:2]).prod(axis=1)
    return inter/(area_a[:,None]+area_b[None,:]-inter)


def match_boxes(pred, truth, threshold=IOU_THRESHOLD):
    ious=iou_matrix(pred,truth); n,m=ious.shape
    if not n or not m:return [],ious
    valid=ious>=threshold
    # Dummy nodes permit unmatched boxes; bonus makes cardinality dominate totalIoU.
    score=np.zeros((n+m,n+m),dtype=float)
    score[:n,:m]=np.where(valid,min(n,m)+1+ious,-1e6)
    rows,cols=linear_sum_assignment(-score)
    pairs=[{'prediction_index':int(i),'annotation_index':int(j),'IoU':float(ious[i,j])}
           for i,j in zip(rows,cols) if i<n and j<m and valid[i,j]]
    independent_count=int(np.count_nonzero(maximum_bipartite_matching(csr_matrix(valid),perm_type='column')>=0))
    assert len(pairs)==independent_count
    assert len({p['prediction_index'] for p in pairs})==len(pairs)
    assert len({p['annotation_index'] for p in pairs})==len(pairs)
    return pairs,ious


def selfcheck():
    fixtures=[
        ('duplicate_predictions_count_once',[[0,0,2,2],[0,0,2,2]],[[0,0,2,2]],1),
        ('one_prediction_two_annotations_count_once',[[0,0,2,2]],[[0,0,2,2],[0,0,2,2]],1),
        ('empty_prediction',[],[[0,0,2,2]],0),
        ('disjoint',[[5,5,7,7]],[[0,0,2,2]],0),
        ('exact_threshold_included',[[0,0,1,2]],[[0,0,2,2]],1),
        ('augmenting_path_beats_greedy',[[0,0,2,2],[0,0,1.1,2]],[[0,0,1.5,2],[0.5,0,2,2]],2),
    ]
    result=[]
    for name,p,g,expected in fixtures:
        pairs,_=match_boxes(p,g);assert len(pairs)==expected,name
        result.append({'fixture':name,'expected':expected,'actual':len(pairs),'PASS':True})
    return result


def valid_box(box,width,height):
    assert len(box)==4 and all(math.isfinite(float(x)) for x in box)
    assert 0<=box[0]<box[2]<=width and 0<=box[1]<box[3]<=height,box


def main():
    now=datetime.now(TZ);out=ROOT/'review/localization_F1'/('run_'+now.strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir(parents=True,exist_ok=False)
    source=ANNOTATION_ROOT/'标注/box_已有39_原样副本.txt'
    gt={}
    for line in source.read_text(encoding='utf-8-sig').splitlines():
        if not line.strip():continue
        values=line.split();name=values[0];numbers=list(map(float,values[1:]))
        assert name not in gt and numbers and len(numbers)%4==0
        gt[name]=[numbers[i:i+4] for i in range(0,len(numbers),4)]
    image_files=[p for p in ANNOTATION_ROOT.rglob('*') if p.suffix.lower() in {'.jpg','.jpeg','.png'}]
    assert len(image_files)==len({p.name for p in image_files})
    images={p.name:p for p in image_files}
    assert set(gt)<=set(images)
    manifest=[]
    for name in sorted(gt):
        path=images[name]
        with Image.open(path) as im:width,height=im.size
        for box in gt[name]:valid_box(box,width,height)
        manifest.append({'filename':name,'annotation_image_path':str(path),'image_sha256':sha(path),
                         'width':width,'height':height,'reference_boxes_xyxy':gt[name],
                         'reference_box_count':len(gt[name]),'annotation_completeness':'user_confirmed_some_images_have_missing_boxes'})
    write_json(out/'reference_manifest.json',manifest)
    by_name={r['filename']:r for r in manifest}
    inputs=[];loaded=[]
    for method,folder in [('PPCAM',LEGACY),('CAM',ROOT/'CAM'),('BCAM',ROOT/'BCAM')]:
        for tag in ['final','best']:
            path=folder/f'results/maps_{tag}/predictions.json';records=json.loads(path.read_text(encoding='utf-8'))
            assert len(records)==len(gt)==39
            assert len({Path(r['image_path']).name for r in records})==len(records)
            assert {Path(r['image_path']).name for r in records}==set(gt)
            maps=set(records[0]['maps'])
            for r in records:
                name=Path(r['image_path']).name;reference=by_name[name]
                assert r['image_sha256']==reference['image_sha256']
                assert (r['width'],r['height'])==(reference['width'],reference['height'])
                assert r['map_class_index']==1 and set(r['maps'])==maps
                for map_name,item in r['maps'].items():
                    assert item['coordinate_convention']==CONVENTION
                    assert item['threshold']==0.2 and item['min_area']==1
                    for p in item['boxes_xyxy']:valid_box(p['xyxy'],r['width'],r['height'])
            inputs.append({'method':method,'tag':tag,'file':str(path),'sha256':sha(path),
                           'checkpoint_sha256':sorted({r['checkpoint_sha256'] for r in records}),
                           'protocol_sha256':sha(folder/'protocol.json')})
            loaded.append((method,tag,records))
    protocol={
        'prepared_before_scoring_at':now.isoformat(),'authorization':'用户提供定位集150_v1并明确要求用其标注计算定位F1；随后确认部分图片可能还有漏标。',
        'scope':'CPU-only evaluation of existing saved final/best box outputs; no new experiment launch',
        'annotation_source':str(source),'annotation_sha256':sha(source),'annotation_images':len(gt),
        'reference_box_count':sum(map(len,gt.values())),'directory_name_is_not_sample_count':True,
        'annotation_completeness':'KNOWN_INCOMPLETE; per-image missing boxes not identified',
        'coordinate_interpretation':'filename followed by one or more continuous original-image x1 y1 x2 y2 quadruples; no rounding or +1 pixels',
        'coordinate_convention':CONVENTION,'matching':'maximum cardinality one-to-one within image at IoU>=0.5; maximize totalIoU among max cardinality solutions; crosscheck sparse bipartite matching count',
        'IoU_threshold':IOU_THRESHOLD,'prediction_rule':'all saved class1 boxes, heatmap threshold0.2/min_area1 unchanged; no classification gating, ranking, NMS, score tuning or box alteration',
        'checkpoint_selection':'report final100 separately from original validation-accuracy selected best; no location/F1 checkpoint selection',
        'main_readouts':['PPCAM:M3_PPCAM','CAM:CAM','BCAM:BCAM_object_score','BCAM:BCAM_binary_mask'],
        'other_readouts':'PPCAM M1=without-readoutPSAM, M0/M2 supplementary; BCAM_background_score diagnostic, not foreground method ranking',
        'valid_metrics':'known-reference matching count and recall on supplied45 annotations only',
        'conditional_F1':'2*matched/(saved_prediction_count+45), AS_IF all current annotations were complete; not actual full-GT precision/recall/F1 and not a guaranteed lower bound',
        'unmatched_predictions':'UNJUDGED, not established false positives; missing-annotation count unknown',
        'exclude_unannotated_images':True,'TSCAM_CATR':'paused, no formal predictions, not scored',
        'no_forward_passes':True,'no_optimizer_updates':True,'source_code_sha256':sha(Path(__file__)),
        'reference_manifest_sha256':sha(out/'reference_manifest.json'),'prediction_sources':inputs}
    write_json(out/'protocol.json',protocol)
    checks=selfcheck();write_json(out/'matching_selfcheck.json',checks)
    summary=[];image_rows=[];details=[]
    for method,tag,records in loaded:
        for map_name in records[0]['maps']:
            total_p=0;total_g=0;total_m=0;empty=0
            for r in records:
                name=Path(r['image_path']).name
                pred=[p['xyxy'] for p in r['maps'][map_name]['boxes_xyxy']];truth=gt[name]
                pairs,ious=match_boxes(pred,truth)
                matched=len(pairs);unmatched_p=len(pred)-matched;unmatched_g=len(truth)-matched
                total_p+=len(pred);total_g+=len(truth);total_m+=matched;empty+=not bool(pred)
                row={'method':method,'checkpoint_role':tag,'map':map_name,'source_id':r['source_id'],'filename':name,
                     'reference_boxes':len(truth),'saved_prediction_boxes':len(pred),'matched_reference_boxes':matched,
                     'unmatched_reference_boxes':unmatched_g,'unmatched_predictions_UNJUDGED':unmatched_p,
                     'reference_recall':matched/len(truth),'max_IoU_for_any_pair':float(ious.max()) if ious.size else 0.0}
                image_rows.append(row)
                details.append({**row,'annotation_boxes_xyxy':truth,'prediction_boxes_xyxy':pred,
                                'IoU_matrix_prediction_rows_annotation_columns':ious.tolist(),'one_to_one_matches':pairs,
                                'checkpoint_sha256':r['checkpoint_sha256'],'image_sha256':r['image_sha256']})
            assert total_g==45
            item={'method':method,'checkpoint_role':tag,'map':map_name,'images':len(records),'reference_boxes':total_g,
                  'saved_prediction_boxes':total_p,'matched_reference_boxes':total_m,'unmatched_reference_boxes':total_g-total_m,
                  'unmatched_predictions_UNJUDGED':total_p-total_m,'known_reference_recall':total_m/total_g,
                  'matched_predictions_fraction_NOT_actual_precision':total_m/total_p if total_p else 0.0,
                  'F1_AS_IF_annotations_complete_NOT_official':2*total_m/(total_p+total_g) if total_p+total_g else 0.0,
                  'images_with_empty_prediction':int(empty),'full_GT_localization_F1':None,
                  'full_GT_FP':None,'full_GT_FN':None,'missing_annotations_unknown':True}
            summary.append(item)
    write_json(out/'summary.json',{'scored_at':datetime.now(TZ).isoformat(),'status':'INCOMPLETE_GT_REFERENCE_ONLY_CONDITIONAL_F1',
               'protocol_sha256':sha(out/'protocol.json'),'results':summary,'new_model_forwards':0,'new_optimizer_updates':0,
               'future_experiments_remain_paused':True})
    write_json(out/'per_image_matches.json',details)
    for filename,rows in [('summary.csv',summary),('per_image.csv',image_rows)]:
        with (out/filename).open('x',encoding='utf-8-sig',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    lines=['# 定位框匹配结果：已知漏标，F1仅为条件暂算值','',
           '用户确认部分图片可能还有漏标。因此未匹配预测标为“待判定”，不能直接认定误检；完整GT下的定位F1、FP、FN未知。',
           '',f'实际评估39张图、45个现有标注框；39张图像SHA与三个已训练方法的既有预测完全一致。IoU≥0.5，一对一最大匹配；全部使用冻结的0.2出框阈值与原始连续坐标，不进行调参或新前向。',
           '', '“暂算F1”=2×匹配数/(预测框数+45)，是假设这45框已覆盖全部目标时的数值。由于已知漏标，不能把它称为真实F1，也不保证是真实F1的下界。已标框召回率仅针对这45框。',
           '', '## 最终第100轮', '', '| 方法/读出 | 预测框数 | 匹配标注框 | 未匹配预测（待判定） | 已标框召回率 | 暂算F1（假设标注完整） |', '|---|---:|---:|---:|---:|---:|']
    for x in summary:
        if x['checkpoint_role']=='final':
            lines.append(f"| {x['method']} / {x['map']} | {x['saved_prediction_boxes']} | {x['matched_reference_boxes']}/45 | {x['unmatched_predictions_UNJUDGED']} | {x['known_reference_recall']:.4%} | {x['F1_AS_IF_annotations_complete_NOT_official']:.4%} |")
    lines+=['','## 原分类验证accuracy选择权重','','选择轮次沿用PPCAM96、CAM40、B-CAM100，未按定位分数选择。','',
            '| 方法/读出 | 预测框数 | 匹配标注框 | 已标框召回率 | 暂算F1（假设标注完整） |','|---|---:|---:|---:|---:|']
    for x in summary:
        if x['checkpoint_role']=='best':
            lines.append(f"| {x['method']} / {x['map']} | {x['saved_prediction_boxes']} | {x['matched_reference_boxes']}/45 | {x['known_reference_recall']:.4%} | {x['F1_AS_IF_annotations_complete_NOT_official']:.4%} |")
    lines+=['','B-CAM背景读出单列诊断，不能作为前景定位方法挑选；对象得分图和二值掩码均保留，不按本次结果择优冒充唯一输出。PSAM有／无的定位读出分别是M3／M1，当前保留同一骨干的通道注意力，读出F1可以不同。',
            '', 'TS-CAM、CATR仍暂停，没有正式定位预测，不伪填结果。当前评估集是历史39图，不能声称完整150图或盲测集；其标注来源与完整性限制必须随数值保留。',
            '', '逐图IoU矩阵、匹配对及所有原始预测框见per_image_matches.json；协议、标注／图像／源预测SHA见protocol.json与reference_manifest.json。原始标注和冻结模型产物均只读。']
    (out/'定位F1结果_漏标限制.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    receipt={'saved_at':datetime.now(TZ).isoformat(),'scope':'CPU reference matching only; known incomplete annotations',
             'inputs_unchanged':all(sha(Path(x['file']))==x['sha256'] for x in inputs) and sha(source)==protocol['annotation_sha256'],
             'source_code_sha256':sha(Path(__file__)),'new_model_forwards':0,'new_optimizer_updates':0,
             'files':{p.name:sha(p) for p in sorted(out.iterdir()) if p.is_file()}}
    assert receipt['inputs_unchanged'];write_json(out/'receipt.json',receipt)
    print(json.dumps({'output_directory':str(out),'status':'INCOMPLETE_GT_REFERENCE_ONLY_CONDITIONAL_F1','final_results':[x for x in summary if x['checkpoint_role']=='final']},ensure_ascii=True))


if __name__=='__main__':main()
