"""Read-only P2 cache audit. Writes only p2_cache_audit.{json,log} beside this file.

Run: D:\CodexEnvs\classification\python.exe -B review/p2_cache_audit.py
No model inference or CUDA use. No evaluation/recovery/writer functions imported.
Metrics independently derive components from each NPZ and GT from original box.txt.
The original SHA-bound exact matcher is intentionally reused, as preregistered.
"""
from __future__ import annotations
import csv, hashlib, importlib.util, json, math, os, re, sys, time, traceback
from collections import Counter
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES'] = ''
sys.dont_write_bytecode = True
import numpy as np
import cv2
import torch
from PIL import Image
torch.set_num_threads(4)
ROOT = Path(__file__).resolve().parents[1]
REVIEW = ROOT / 'review'
PROJECT = ROOT.parent
MAPS = ('M0_SAF_only', 'M1_SA_x_SAF', 'M2_PSA_only', 'M3_PSA_x_SAF')
GATES = ('ungated', 'classifier_gated')
COUNTS, FAILURES, DIFFERENCES, FILES = Counter(), [], [], {}
RESULTS, IDENTITIES, CACHE_FINGERPRINTS, CLASSIFICATIONS = {}, {}, {}, {}
START = time.time()
LOG = (REVIEW / 'p2_cache_audit.log').open('w', encoding='utf-8')

def log(value):
    value = str(value)
    print(value, flush=True)
    LOG.write(value + '\n'); LOG.flush()

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def sha(path):
    path = Path(path).resolve()
    key = str(path)
    if key not in FILES:
        h = hashlib.sha256()
        with path.open('rb') as f:
            for chunk in iter(lambda: f.read(1024*1024), b''):
                h.update(chunk)
        FILES[key] = h.hexdigest()
    return FILES[key]

def vsha(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
        separators=(',', ':'), allow_nan=False).encode('utf-8')).hexdigest()

def array_sha(value):
    value = np.ascontiguousarray(value)
    h = hashlib.sha256()
    h.update(str(value.dtype).encode('ascii')); h.update(str(value.shape).encode('ascii'))
    h.update(value.tobytes())
    return h.hexdigest()

def check(ok, kind, context, evidence=None):
    COUNTS[kind] += 1
    if not ok:
        failure = dict(check=kind, context=str(context), evidence=evidence)
        FAILURES.append(failure)
        log('FAIL ' + json.dumps(failure, ensure_ascii=False))
    return ok

def finite(value):
    if isinstance(value, dict): return all(finite(v) for v in value.values())
    if isinstance(value, (list, tuple)): return all(finite(v) for v in value)
    return not isinstance(value, (float, np.floating)) or math.isfinite(float(value))

def cid(path):
    return hashlib.sha256(str(Path(path).resolve()).encode('utf-8')).hexdigest()[:16]

def decision(logits):
    z = np.asarray(logits, dtype=np.float32)
    if z.shape != (2,) or not np.isfinite(z).all(): raise ValueError('invalid logits')
    p = np.exp(z-z.max()); p /= p.sum()
    return int(z.argmax()), p

def norm(a):
    a = np.asarray(a, dtype=np.float32)
    low, high = float(a.min()), float(a.max())
    return np.zeros_like(a) if high <= low else (a-low)/(high-low)

def metrics(tp, fp, fn, prediction_count=None, gt_count=None):
    p = tp/(tp+fp) if tp+fp else 0.0
    r = tp/(tp+fn) if tp+fn else 0.0
    return dict(prediction_count=tp+fp if prediction_count is None else prediction_count,
        gt_count=tp+fn if gt_count is None else gt_count, tp=tp, fp=fp, fn=fn,
        precision=p, recall=r, f1=2*p*r/(p+r) if p+r else 0.0)

def pool(rows):
    d = {k:sum(int(r[k]) for r in rows) for k in ('tp','fp','fn','prediction_count','gt_count')}
    return dict(image_count=len(rows), **metrics(**d))

def components(a):
    n, _, stats, _ = cv2.connectedComponentsWithStats((a>=0.2).astype(np.uint8), connectivity=8)
    out=[]
    for i in range(1,n):
        x,y,w,h,area=map(int,stats[i])
        out.append(dict(component_id=i, component_area_pixels=area,
            box=[float(x),float(y),float(x+w),float(y+h)]))
    return sorted(out,key=lambda p:tuple(p['box'])+(p['component_id'],))

def class_summary(rows):
    cm=np.zeros((2,2),dtype=np.int64)
    for r in rows: cm[int(r['label']),int(r['pred_cls'])]+=1
    tp,fp,fn=map(int,(cm[1,1],cm[0,1],cm[1,0]))
    m=metrics(tp,fp,fn)
    return dict(image_count=len(rows),correct_count=int(cm.trace()),accuracy=float(cm.trace())/len(rows),
        vortex_precision=m['precision'],vortex_recall=m['recall'],vortex_f1=m['f1'],
        confusion_matrix=cm.tolist(),negative_image_count=int(cm[0].sum()),
        negative_false_positive_count=fp,negative_classifier_fpr=fp/int(cm[0].sum()))

def neg_summary(rows):
    count=sum(int(r['prediction_count']) for r in rows)
    return dict(image_count=len(rows),gt_count=0,localization_f1=None,localization_recall=None,
        f1=None,recall=None,candidate_count=count,fp=count,fp_per_image=count/len(rows),
        empty_prediction_rate=sum(r['prediction_count']==0 for r in rows)/len(rows),
        classifier_false_positive_count=sum(r['pred_cls']==1 for r in rows),
        classifier_fpr=sum(r['pred_cls']==1 for r in rows)/len(rows),
        mean_vortex_probability=float(np.mean([r['vortex_probability'] for r in rows])),
        scope='40 AI-selected image-level negative images; not expert spatial annotations; separate shared guardrail')

def expected_protocol():
    return dict(class_index=1, normalization='per-image per-map minmax after bilinear resize',
        heatmap_threshold=0.2,threshold_comparison='>=',connectivity=8,minimum_component_area=1,
        components='all',iou_threshold=0.5,iou_comparison='>',box_coordinates='continuous xyxy-exclusive; no +1',
        matching='max-cardinality, then max-total-IoU, then deterministic tie',
        primary='fixed vortex class 1, no classification gate',
        secondary='same fixed-class map; empty predictions if predicted class != 1')

def prepare():
    for name in ('实验说明.md','review/后续检查说明.md','review/preregistration_resolution.md'):
        text=(ROOT/name).read_text(encoding='utf-8-sig')
        check(bool(text.strip()),'execution_instructions',name)
    check(sha(ROOT/'code/evaluate_morphology.py')=='7ae9e64322bc4b832056f8839a0b3d6c05cee9722477d0bd1701264f2489820a','frozen_sha','evaluator')
    check(sha(ROOT/'results/binding.json')=='8cb9139d1dcb2d7723ce85d62249c3d5356912c686e6297da638d3b2075beb33','frozen_sha','binding')
    binding=read(ROOT/'results/binding.json')
    for group in ('source_sha256','asset_sha256'):
        for path,digest in binding.get(group,{}).items():
            check(sha(path)==digest,'frozen_bound_file',path)
    protocol=read(ROOT/'protocol/protocol.json')
    check(protocol['protocol']==expected_protocol(),'protocol_semantics','protocol.json')
    for path,key in ((ROOT/'protocol/folds.json','folds_sha256'),
            (ROOT/'results/evaluation/input_manifest.json','input_manifest_sha256'),
            (ROOT/'results/input_manifest.csv','training_manifest_sha256')):
        check(sha(path)==protocol[key],'protocol_input_sha',path)
    gtpath=PROJECT/'data/Aurora/box.txt'
    check(sha(gtpath)=='35a68ba6b0d642d869a579427247672412d5c7fcef71abe4ca7a9a1ccaa842c4','original_gt_sha',gtpath)
    gt={}
    for line in gtpath.read_text(encoding='utf-8-sig').splitlines():
        fields=line.split()
        if not fields: continue
        p=(PROJECT/'data/Aurora/loc_test'/fields[0]).resolve()
        raw=[list(map(float,fields[i:i+4])) for i in range(1,len(fields),4)]
        with Image.open(p) as im: w,h=im.size
        sx,sy=440.0/w,440.0/h
        scaled=[[b[0]*sx,b[1]*sy,b[2]*sx,b[3]*sy] for b in raw]
        check(cid(p) not in gt,'gt_unique',p)
        gt[cid(p)]=dict(id=cid(p),filename=p.name,path=str(p),boxes=raw,gt_boxes=scaled,original_size=[w,h])
    def date(filename):
        match=re.search(r'(?<!\d)(20\d{6})(?!\d)',filename) or re.match(r'(20\d{6})',filename)
        return match.group(1)
    dates=sorted({date(r['filename']) for r in gt.values()})
    for r in gt.values():
        r['date']=date(r['filename'])
        r['date_index']=dates.index(r['date'])
        r['fold']='confirmation' if r['date_index']%3==2 else 'development'
    folds=read(ROOT/'protocol/folds.json')
    for f,expected in (('development',(27,32)),('confirmation',(12,13))):
        rows=[r for r in gt.values() if r['fold']==f]
        check((len(rows),sum(len(r['boxes']) for r in rows))==expected,'fold_count',f)
        check(set(folds[f+'_ids'])=={r['id'] for r in rows},'fold_ids',f)
    check((len(gt),sum(len(r['boxes']) for r in gt.values()))==(39,45),'localization_count','original GT')
    manifest=read(ROOT/'results/evaluation/input_manifest.json')
    groups={g:{r['id']:r for r in manifest if r['group']==g} for g in ('classification','localization','strong_arc_negatives')}
    check(len(groups['classification'])==1095,'manifest_count','classification')
    check(set(groups['localization'])==set(gt),'manifest_ids','localization')
    for r in manifest:
        check(cid(r['path'])==r['id'] and sha(r['path'])==r['sha256'] and Path(r['path']).stat().st_size==r['bytes'],'manifest_image_binding',r['path'])
    previous=read(PROJECT/'补充实验_任务1_2_4_5/protocol.json')
    valroot=Path(previous['classification_data_root'])/'val'
    original_val=[]
    for label in (0,1):
        for p in sorted((valroot/str(label)).rglob('*')):
            if p.suffix.lower() in {'.png','.jpg','.jpeg','.bmp','.tif','.tiff'}:
                original_val.append(dict(id=cid(p),path=str(p.resolve()),label=label))
    check(len(original_val)==1095 and {r['id'] for r in original_val}==set(groups['classification']),'classification_original_coverage','1095')
    for r in original_val:
        check(groups['classification'][r['id']]['label']==r['label'],'classification_original_label',r['path'])
    negpath=PROJECT/'补充实验_任务1_2_4_5/labels/strong_arc_negatives.csv'
    check(sha(negpath)=='719fd6517d5a77867d3b9e8a0e67cad9886300d6c32ec2cd3c1e4c826c2cfd85','negative_manifest_sha',negpath)
    with negpath.open(encoding='utf-8-sig',newline='') as f: negs=list(csv.DictReader(f))
    negatives={cid(r['path']):r for r in negs}
    check(len(negs)==len(negatives)==40 and set(negatives)==set(groups['strong_arc_negatives']),'negative_coverage','40 AI image-level negatives')
    for r in negs:
        check(r['selected_for_evaluation'].lower()=='true' and int(r['class_label'])==0 and groups['classification'][cid(r['path'])]['label']==0,'negative_source_eligibility',r['path'])
    # Import only the frozen original exact matcher, never the evaluator.
    matcherpath=PROJECT/'codex/experiments/pilot_39/code/localization_protocol.py'
    check(sha(matcherpath)=='60d13fcb274361e9e0a4d25d12a272d31f9bfb85963f27d88928e8cc2407bd9b','matcher_sha',matcherpath)
    sys.path.insert(0,str(matcherpath.parent))
    spec=importlib.util.spec_from_file_location('p2_original_exact_matcher',matcherpath)
    matcher=importlib.util.module_from_spec(spec); spec.loader.exec_module(matcher)
    return gt,groups,matcher,protocol

def audit_classification(directory,identity,groups):
    sub=directory/'classification'
    rows=read(sub/'predictions.json')
    check(read(sub/'identity.json')==identity,'subidentity',sub)
    check(read(sub/'predictions_sha256.json')['sha256']==sha(sub/'predictions.json'),'classification_seal',sub)
    check(len(rows)==1095 and len({r['id'] for r in rows})==1095 and {r['id'] for r in rows}==set(groups['classification']),'classification_cache_coverage',sub)
    for r in rows:
        src=groups['classification'][r['id']]
        pred,p=decision(r['logits'])
        check(finite(r) and r['path']==src['path'] and r['input_sha256']==sha(src['path']) and r['label']==src['label'] and r['pred_cls']==pred and r['correct']==int(pred==r['label']),'classification_row',str(sub)+':'+r['id'])
        check(np.allclose(r['probabilities'],p,rtol=1e-6,atol=1e-7) and abs(r['vortex_probability']-float(p[1]))<=1e-7,'classification_probability',str(sub)+':'+r['id'])
    derived=class_summary(rows)
    check(derived==read(sub/'summary.json'),'classification_summary',sub)
    CLASSIFICATIONS[str(directory)]=rows
    return derived

def audit_maps(directory,identity,gt,groups,matcher,negative=False):
    sub=directory/('strong_arc_negatives' if negative else 'localization')
    group=groups['strong_arc_negatives' if negative else 'localization']
    ids=set(group) if negative or identity['confirmation_open'] else {i for i in gt if gt[i]['fold']=='development'}
    index=read(sub/'cache_index.json')
    check(read(sub/'identity.json')==identity,'subidentity',sub)
    check(set(index)==ids,'cache_index_coverage',sub)
    actual={p.stem for p in (sub/'cache').iterdir() if p.suffix=='.npz'}
    jsonids={p.stem for p in (sub/'cache').iterdir() if p.suffix=='.json'}
    check(actual==jsonids==ids,'cache_file_coverage',sub)
    if not identity['confirmation_open'] and not negative:
        check(not(actual & set(read(ROOT/'protocol/folds.json')['confirmation_ids'])),'sealed_stage_no_confirmation_inference',sub)
    rows,detailed=[],[]
    for i in group: # preserves original frozen manifest order, independently verified to raw GT/val above
        if i not in ids: continue
        src=group[i]
        mp,npz=sub/'cache'/(i+'.json'),sub/'cache'/(i+'.npz')
        meta=read(mp)
        check(sha(mp)==index[i]['json_sha256'] and sha(npz)==index[i]['npz_sha256']==meta['npz_sha256'],'cache_sha',mp)
        with np.load(npz,allow_pickle=False) as z: arrays={k:z[k] for k in z.files}
        boxes=[] if negative else gt[i]['gt_boxes']
        fold='shared_guardrail' if negative else gt[i]['fold']
        pred,p=decision(meta['logits'])
        expected=dict(id=i,filename=Path(src['path']).name,path=src['path'],input_sha256=sha(src['path']),
            gt_boxes=boxes,fold=fold,identity_sha256=vsha(identity),selected_class=1,
            checkpoint_sha256=identity['checkpoint_sha256'],evaluation_size=[440,440])
        check(all(meta.get(k)==v for k,v in expected.items()) and meta['pred_cls']==pred and abs(meta['vortex_probability']-float(p[1]))<=1e-7 and finite(meta),'cache_metadata',mp)
        with Image.open(src['path']) as im: original=list(im.size)
        check(meta['original_size']==original,'cache_original_size',mp)
        req={prefix+n for prefix in ('native__','resized__','normalized__') for n in MAPS}
        check(req.issubset(arrays) and not(set(arrays)-req-{'arc_pred80'}),'cache_array_keys',npz)
        hashes={k:array_sha(a) for k,a in arrays.items()}
        check(hashes==meta['array_sha256'],'cache_array_sha',npz)
        check(all(np.issubdtype(a.dtype,np.number) and np.isfinite(a).all() for a in arrays.values()),'cache_array_finite',npz)
        if 'arc_pred80' in arrays:
            a=arrays['arc_pred80']
            check(a.shape==(80,80) and 0<=a.min()<=a.max()<=1,'arc_array',npz)
        CACHE_FINGERPRINTS[(str(directory),negative,i)]=dict(arrays=hashes,logits=meta['logits'],pred_cls=pred,
            vortex_probability=meta['vortex_probability'],gt_boxes=boxes)
        for name in MAPS:
            native,resized,normalized=[arrays[prefix+name] for prefix in ('native__','resized__','normalized__')]
            expected_size=20 if identity['effective_branch_strength']==0 else 80
            check(native.shape==(expected_size,expected_size) and meta['native_size']==expected_size and resized.shape==normalized.shape==(440,440) and native.dtype==resized.dtype==normalized.dtype==np.float32,'map_shape_dtype',str(npz)+':'+name)
            expected_norm=norm(resized)
            check(np.array_equal(expected_norm,normalized) and 0<=normalized.min()<=normalized.max()<=1,'normalization_exact',str(npz)+':'+name)
            # Same ATen bilinear operation on CPU. Cache normalized/resized preserves original GPU arithmetic.
            cpu=torch.nn.functional.interpolate(torch.from_numpy(native)[None,None],size=(440,440),mode='bilinear',align_corners=False)[0,0].numpy()
            cpu_norm=norm(cpu)
            cp=components(normalized)
            matches=matcher.deterministic_match(cp,boxes,0.5)
            m=metrics(len(matches),len(cp)-len(matches),len(boxes)-len(matches))
            common=dict(id=i,filename=Path(src['path']).name,fold=fold,map=name,pred_cls=pred,vortex_probability=meta['vortex_probability'])
            if not np.array_equal(cpu,resized):
                delta=np.abs(cpu-resized); crossings=np.argwhere((cpu_norm>=0.2)!=(normalized>=0.2))
                at=np.unravel_index(int(delta.argmax()),delta.shape)
                cp_cpu=components(cpu_norm)
                cm_cpu=matcher.deterministic_match(cp_cpu,boxes,0.5)
                cpu_m=metrics(len(cm_cpu),len(cp_cpu)-len(cm_cpu),len(boxes)-len(cm_cpu))
                entry=dict(cache=str(npz),cache_sha256=sha(npz),map=name,native_array_sha256=hashes['native__'+name],
                    resized_array_sha256=hashes['resized__'+name],cpu_resized_array_sha256=array_sha(cpu),
                    differing_pixels=int(np.count_nonzero(delta)),max_abs_difference=float(delta.max()),
                    max_difference_yx=list(map(int,at)),gpu_resized_at_max=float(resized[at]),cpu_resized_at_max=float(cpu[at]),
                    normalized_max_abs_difference=float(np.abs(cpu_norm-normalized).max()),threshold=0.2,
                    threshold_crossing_count=len(crossings),threshold_crossings=[dict(y=int(y),x=int(x),gpu=float(normalized[y,x]),cpu=float(cpu_norm[y,x])) for y,x in crossings],
                    original_metrics=m,cpu_metrics=cpu_m,components_equal=cp_cpu==cp,matches_equal=cm_cpu==matches,
                    min_gpu_distance_to_threshold=float(np.abs(normalized-np.float32(.2)).min()))
                DIFFERENCES.append(entry)
                COUNTS['cpu_interpolation_nonidentical']+=1
                if cp_cpu!=cp or cm_cpu!=matches:
                    log('CPU_THRESHOLD_DIFFERENCE '+json.dumps(entry,ensure_ascii=False))
            else: COUNTS['cpu_interpolation_identical']+=1
            for gate in GATES:
                if negative:
                    rows.append(dict(common,gate=gate,prediction_count=len(cp) if gate=='ungated' or pred==1 else 0,
                        localization_f1=None,localization_recall=None,f1=None,recall=None))
                else:
                    rows.append(dict(common,gate=gate,**(m if gate=='ungated' or pred==1 else metrics(0,0,len(boxes)))))
            detailed.append(dict(common,gt_boxes=boxes,predictions=cp,matches=matches))
            COUNTS['independently_recomputed_map']+=1
        COUNTS['independently_recomputed_cache_image']+=1
    check(rows==read(sub/'per_image.json'),'per_image_all_maps_gates',sub)
    check(detailed==read(sub/'boxes_and_matches.json'),'exact_components_boxes_matches',sub)
    summaries=[]
    for name in MAPS:
        for gate in GATES:
            for fold in (('shared_guardrail',) if negative else ('development','confirmation','all')):
                chosen=[r for r in rows if r['map']==name and r['gate']==gate and (fold=='all' or r['fold']==fold)]
                if not negative and not identity['confirmation_open'] and fold in ('confirmation','all'):
                    entries=[r for r in gt.values() if fold=='all' or r['fold']==fold]
                    value=dict(status='withheld',image_count=len(entries),gt_count=sum(len(r['boxes']) for r in entries),
                        tp=None,fp=None,fn=None,prediction_count=None,precision=None,recall=None,f1=None)
                else:
                    value=neg_summary(chosen) if negative else pool(chosen)
                    value['status']='evaluated'
                summaries.append(dict(name=identity['name'],arm=identity['arm'],seed=identity['seed'],stage=identity['stage'],map=name,gate=gate,fold=fold,**value))
    check(summaries==read(sub/'summary.json'),'fold_micro_summary_all_maps_gates',sub)
    if negative:
        check(all(r[k] is None for r in rows+summaries for k in ('f1','recall','localization_f1','localization_recall')),'negative_null_f1_recall',sub)
    return summaries

def audit_directory(directory,gt,groups,matcher,protocol):
    identity=read(directory/'identity.json')
    stage,arm,seed=identity['stage'],identity['arm'],identity['seed']
    key=(stage,arm,seed)
    IDENTITIES[key]=identity
    check(directory==ROOT/'results/evaluation'/stage/arm/('seed_'+str(seed)),'directory_identity',directory)
    check(identity['protocol']==expected_protocol() and identity['input_manifest_sha256']==protocol['input_manifest_sha256'] and identity['folds_sha256']==protocol['folds_sha256'],'identity_protocol',directory)
    check(identity['strict_reload'] is True and identity['inference_dtype']=='float32','identity_precision_reload',directory)
    check(identity['confirmation_open']==(stage=='confirmation' or stage.startswith('mechanism_alpha_')),'identity_confirmation_policy',directory)
    check(sha(identity['checkpoint'])==identity['checkpoint_sha256'],'identity_checkpoint_sha',directory)
    check(identity['source_checkpoint']==(identity['checkpoint_sha256']==protocol['source_checkpoint_sha256']) and identity['epoch']==(96 if identity['source_checkpoint'] else 12),'identity_fixed_epoch_source',directory)
    for path,h in identity['source_signatures'].items(): check(sha(path)==h,'identity_source_signature',path)
    check(finite(identity),'identity_finite',directory)
    classification=audit_classification(directory,identity,groups)
    loc=audit_maps(directory,identity,gt,groups,matcher)
    neg=audit_maps(directory,identity,gt,groups,matcher,negative=True)
    result=read(directory/'result.json')
    check(result['classification']==classification and result['localization_summaries']==loc and result['negative_summaries']==neg,'result_recomputed_payload',directory)
    check(all(result[k]==identity[k] for k in ('name','stage','arm','seed','checkpoint','checkpoint_sha256','saved_branch_strength','runtime_branch_strength','confirmation_open')) and result['primary_checkpoint_epoch']==identity['epoch'] and result['status']=='complete','result_identity',directory)
    for p in directory.rglob('*.json'):
        check(finite(read(p)),'finite_json',p)
    RESULTS[key]=result
    log('AUDITED '+str(directory.relative_to(ROOT))+' classification='+str(classification['correct_count'])+'/1095; loc='+str(len(read(directory/'localization/cache_index.json')))+'; negative=40')

def cross_audit():
    selection=read(ROOT/'results/selection.json')
    expected={('source','source',2026)}|{('screen',arm,2026) for arm in ('baseline','highres','dsconv','c4','graph','ridge_bce','cldice','dino')}|{('confirmation',r['arm'],r['seed']) for r in selection['confirmation_plan']}|{(s,'c4',2026) for s in ('mechanism_alpha_0p0','mechanism_alpha_0p25','mechanism_alpha_0p5','mechanism_alpha_0p75')}
    check(set(RESULTS)==expected and len(RESULTS)==23,'all_planned_evaluations','23 directories')
    for filename,stage in (('screen_summary.json','screen'),('confirmation_summary.json','confirmation'),('mechanism_summary.json','mechanism')):
        rows=read(ROOT/'results'/filename)
        expect={k:v for k,v in RESULTS.items() if k[0]==stage or (stage=='screen' and k[0]=='source') or (stage=='mechanism' and k[0].startswith('mechanism_'))}
        check(len(rows)==len(expect) and { (r['stage'],r['arm'],r['seed']) for r in rows}==set(expect),'root_summary_coverage',filename)
        for r in rows:
            result=expect[(r['stage'],r['arm'],r['seed'])]
            if stage=='mechanism':
                # Frozen pipeline augments evaluate_checkpoint's immutable result with
                # exactly this one summary-level field. Verify the key and fixed alpha,
                # then compare the entire original payload, without dropping unknown keys.
                alpha={'mechanism_alpha_0p0':0.,'mechanism_alpha_0p25':.25,'mechanism_alpha_0p5':.5,'mechanism_alpha_0p75':.75}[r['stage']]
                extras=set(r)-set(result)
                check(extras=={'mechanism_strength'} and r['mechanism_strength']==alpha==IDENTITIES[(r['stage'],r['arm'],r['seed'])]['runtime_branch_strength'],
                    'root_mechanism_augmentation',filename+':'+r['stage'],dict(extra_keys=sorted(extras),expected_alpha=alpha,actual_alpha=r.get('mechanism_strength')))
                payload={k:v for k,v in r.items() if k!='mechanism_strength'}
            else:
                payload=r
            check(payload==result,'root_summary_payload',filename+':'+r['stage']+':'+r['arm']+':'+str(r['seed']))
    check(selection['diagnostic_arm']=='c4' and selection['candidate_arms']==['c4'] and selection['fallback_unqualified_candidate'] is True and selection['strength_diagnostics_not_optimization']==[0.0,0.25,0.5,0.75],'locked_mechanism_selection','selection')
    c4sha=RESULTS[('screen','c4',2026)]['checkpoint_sha256']
    for stage,alpha in (('mechanism_alpha_0p0',0.),('mechanism_alpha_0p25',.25),('mechanism_alpha_0p5',.5),('mechanism_alpha_0p75',.75)):
        i=IDENTITIES[(stage,'c4',2026)]
        check(i['checkpoint_sha256']==c4sha==selection['screen_checkpoint_sha256']['c4'] and i['strength_override']==i['runtime_branch_strength']==i['effective_branch_strength']==alpha,'mechanism_fixed_checkpoint_alpha',stage)
    pairs=[(('source','source',2026),('confirmation','source',2026)),(('screen','baseline',2026),('confirmation','baseline',2026)),(('screen','highres',2026),('confirmation','highres',2026)),(('screen','c4',2026),('confirmation','c4',2026)),(('confirmation','c4',2026),('mechanism_alpha_0p5','c4',2026))]
    for ka,kb in pairs:
        a,b=RESULTS[ka],RESULTS[kb]
        da,db=a['paths']['directory'],b['paths']['directory']
        check(a['checkpoint']==b['checkpoint'] and a['checkpoint_sha256']==b['checkpoint_sha256'],'reuse_checkpoint_identity',str((ka,kb)))
        check(CLASSIFICATIONS[da]==CLASSIFICATIONS[db],'reuse_all1095_classification_exact',str((ka,kb)))
        fa={(neg,i):v for (d,neg,i),v in CACHE_FINGERPRINTS.items() if d==da}
        fb={(neg,i):v for (d,neg,i),v in CACHE_FINGERPRINTS.items() if d==db}
        common=set(fa)&set(fb)
        check(all(fa[k]==fb[k] for k in common),'reuse_cache_arrays_logits_exact',str((ka,kb)),dict(common_images=len(common)))
        if ka[0]=='confirmation': check(set(fa)==set(fb),'mechanism_half_full_cache_coverage',str((ka,kb)))

def main():
    log('P2 read-only independent cache audit started '+time.strftime('%Y-%m-%d %H:%M:%S'))
    gt,groups,matcher,protocol=prepare()
    dirs=sorted({p.parent for p in (ROOT/'results/evaluation').rglob('result.json')})
    log('Evaluation directories: '+str(len(dirs)))
    for directory in dirs:
        try: audit_directory(directory,gt,groups,matcher,protocol)
        except Exception as exc:
            check(False,'directory_exception',directory,traceback.format_exc())
    cross_audit()

if __name__=='__main__':
    try: main()
    except Exception:
        check(False,'unhandled_exception','audit',traceback.format_exc())
    changed=[d for d in DIFFERENCES if not d['components_equal'] or not d['matches_equal']]
    outcome=dict(status='FAIL' if FAILURES else ('PENDING_GPU_INTERPOLATION_VERIFICATION' if DIFFERENCES else 'PASS'),
        reviewer='independent p2_cache_audit agent',started_unix=START,elapsed_seconds=time.time()-START,
        script=str(Path(__file__).resolve()),script_sha256=sha(__file__),python=sys.executable,
        versions=dict(python=sys.version,numpy=np.__version__,torch=torch.__version__,opencv=cv2.__version__),
        device='CPU only; CUDA_VISIBLE_DEVICES empty',checks=dict(COUNTS),check_count=sum(COUNTS.values()),
        failures=FAILURES,failure_count=len(FAILURES),evaluation_count=len(RESULTS),
        cpu_gpu_interpolation_difference_count=len(DIFFERENCES),cpu_gpu_threshold_component_difference_count=len(changed),
        interpolation_policy='No tolerance relaxed. Cached original GPU resized/normalized arrays audited exactly and all metrics recomputed. CPU native interpolation nonidentity retains per-map SHA, max delta, location and threshold evidence; original GPU numerical path requires separate exact verification.',
        interpolation_differences=DIFFERENCES,
        prior_attempt=dict(json=str(REVIEW/'p2_cache_audit.attempt1.json'),json_sha256=sha(REVIEW/'p2_cache_audit.attempt1.json'),
            script=str(REVIEW/'p2_cache_audit.attempt1.py'),script_sha256=sha(REVIEW/'p2_cache_audit.attempt1.py'),
            log=str(REVIEW/'p2_cache_audit.attempt1.log'),log_sha256=sha(REVIEW/'p2_cache_audit.attempt1.log'),
            reason='Four root_summary_payload harness failures: frozen pipeline legally appends only mechanism_strength to each mechanism root summary. This run independently checks exact extra-key set and fixed-alpha value before exact comparison of all original result fields; no result changes or numeric tolerance changes.'),
        evidence_files_sha256=FILES,
        scope='39 previously observed historical images, internal comparison only; 40 AI image-level negatives are not expert spatial annotations; no external generalization claim',
        writes='Only review/p2_cache_audit.py, .json and .log; results and frozen source not modified')
    out=REVIEW/'p2_cache_audit.json'
    out.write_text(json.dumps(outcome,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    log('FINAL '+outcome['status']+' checks='+str(outcome['check_count'])+' failures='+str(len(FAILURES))+' interpolation_differences='+str(len(DIFFERENCES))+' threshold_components='+str(len(changed)))
    LOG.close()
    sys.exit(1 if FAILURES else 0)
