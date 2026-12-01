"""CPU post-hoc metrics on frozen 100+50 human-reviewed positives and204 negatives."""
from pathlib import Path
import collections,csv,datetime,hashlib,importlib.util,json,math,shutil,statistics,sys
import numpy as np
ROOT=Path(__file__).resolve().parent;PROJECT=ROOT.parents[1]
OLD=PROJECT/'Qwen视觉解冻加速_20261105/review/100图冻结解冻对照_20261106_0600'
NEW=PROJECT/'新正类50图全模型审查_20261106_0936/review'
NEG=PROJECT/'负类204图全模型评估_20261106_0836'
read=lambda p:json.loads(Path(p).read_text(encoding='utf-8-sig'))
def save(p,v):Path(p).parent.mkdir(parents=True,exist_ok=True);Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8388608),b''):h.update(b)
    return h.hexdigest()
def csvwrite(p,rows):
    with Path(p).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
    stamp=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).strftime('%Y%m%d_%H%M%S_%f')
    out=ROOT/('run_'+stamp);out.mkdir();(out/'annotation_snapshot').mkdir();(out/'data/images').mkdir(parents=True);(out/'data/models').mkdir()
    spec=importlib.util.spec_from_file_location('existing304_metrics',NEG/'evaluate_combined.py');legacy=importlib.util.module_from_spec(spec);spec.loader.exec_module(legacy)
    sources={};defhash=lambda p:sources.setdefault(str(Path(p).resolve()),sha(p))
    old=read(OLD/'review_data.json');new=read(NEW/'review_data.json');neg=read(NEG/'negative_manifest.json')
    for p in [OLD/'review_data.json',NEW/'review_data.json',NEG/'negative_manifest.json',NEG/'evaluate_combined.py',NEW.parent/'weight_reference_manifest.json']:defhash(p)
    canonical=read(PROJECT/'双数据集105模型云端推理_20261106/model_manifest.json');models={m['job']:m for m in canonical}
    defhash(PROJECT/'双数据集105模型云端推理_20261106/model_manifest.json')
    assert len(models)==105 and {m['job'] for m in old['models_data']}=={m['job'] for m in new['models_data']}==set(models)
    oldmodels={m['job']:m for m in old['models_data']};newmodels={m['job']:m for m in new['models_data']}
    samples=[];ann={};annotation_files=[]
    for group,folder,data in [('positive100',OLD,old),('positive50',NEW,new)]:
        files=list((folder/'state/current').glob('*.json'));assert len(files)==len(data['images'])
        aa={read(p)['image_key']:read(p) for p in files};assert set(aa)=={r['key'] for r in data['images']}
        for p in files:
            defhash(p);g=read(p);assert g['status']=='accepted' and g['human_confirmed'] is True and g['label']==1
            annotation_files.append(p);ann[g['image_key']]=g;shutil.copyfile(p,out/'annotation_snapshot'/(group+'_'+p.name))
        for r in data['images']:
            g=aa[r['key']];assert g['image_sha256']==r['image_sha256'] and g['width']==r['width'] and g['height']==r['height']
            x1,y1,x2,y2=g['box'];assert 0<=x1<x2<=r['width'] and 0<=y1<y2<=r['height']
            original=Path(r['original_path'])
            if not original.exists() and group=='positive100':original=PROJECT.parent/'000/1'/r['filename']
            p=folder/r['image']
            if not p.exists():p=original
            assert sha(p)==r['image_sha256'];defhash(p)
            # Confirm the original user image still has exactly the reviewed bytes.
            assert sha(original)==r['image_sha256'];defhash(original)
            overlap=bool(r.get('frame_name_training_overlap')) or any(x['split'] in ('train','validation') for x in r.get('frame_identifier_matches_existing_real_data',[]))
            dest='data/images/'+r['key']+p.suffix.lower();shutil.copyfile(p,out/dest)
            samples.append(dict(key=r['key'],group=group,label=1,filename=r['filename'],width=r['width'],height=r['height'],image_sha256=r['image_sha256'],image=dest,original_path=str(original),ground_truth_box=g['box'],known_train_validation_frame_overlap=overlap,annotation_source=(g.get('source') or {}).get('job','manual'),manually_adjusted=g.get('manually_adjusted',False),annotation_revision=g.get('revision'),annotation_reviewed_china=g.get('reviewed_china')))
    for r in neg:
        p=NEG/r['image'];assert r['label']==0 and sha(p)==r['image_sha256'];defhash(p)
        original=Path(r['original_path']);assert sha(original)==r['image_sha256'];defhash(original)
        dest='data/images/'+r['key']+p.suffix.lower();shutil.copyfile(p,out/dest)
        overlap=any(x['split'] in ('train','validation') for x in r.get('frame_identifier_matches_existing_real_data',[]))
        samples.append(dict(key=r['key'],group='negative204',label=0,filename=r['filename'],width=r['width'],height=r['height'],image_sha256=r['image_sha256'],image=dest,original_path=str(original),ground_truth_box=None,known_train_validation_frame_overlap=overlap,annotation_source='user_directory_label',manually_adjusted=False,annotation_revision=None,annotation_reviewed_china=None))
    assert len(samples)==354 and len({x['key'] for x in samples})==354
    duplicate_sha={h:[r['key'] for r in samples if r['image_sha256']==h] for h,n in collections.Counter(r['image_sha256'] for r in samples).items() if n>1}
    assert not duplicate_sha,'Repeated exact image bytes need an explicit duplicate-scope policy'
    samplemap={r['key']:r for r in samples};negative_keys={r['key'] for r in neg};old_keys={r['key'] for r in old['images']}
    allmetrics=[];filteredmetrics=[];perclass=[];perimage=[];old_regression=[];negative_receipt=read(NEG/'verified_remote/completion_receipt.json');new_receipt=read(NEW.parent/'verified_remote/completion_receipt.json')
    for p in [NEG/'verified_remote/completion_receipt.json',NEW.parent/'verified_remote/completion_receipt.json']:defhash(p)
    assert negative_receipt['status']==new_receipt['status']=='PASS'
    ordered=list(oldmodels)
    for k,job in enumerate(ordered):
        m=models[job];assert oldmodels[job]['id']==newmodels[job]['id']==m['id'] and oldmodels[job]['seed']==newmodels[job]['seed']==m['seed']
        expected_trained=m['id']!='CLASS0';assert m['classifier_trained']==expected_trained and newmodels[job]['classifier_trained']==expected_trained
        records=oldmodels[job]['records']+newmodels[job]['records']
        for folder,complete in [(NEG/'verified_remote',negative_receipt),(NEW.parent/'verified_remote',new_receipt)]:
            rp=folder/'results'/job/'predictions.json';ip=rp.parent/'inference_receipt.json';ir=read(ip)
            assert ir['status']=='PASS' and ir['parity']['status']=='PASS' and ir['source_weight_sha256_before_after']==m['weight_sha256']
            assert sha(rp)==ir['predictions_sha256'];defhash(rp);defhash(ip)
            for p in [rp,ip]:
                rel=p.relative_to(folder).as_posix()
                if rel in complete.get('files_sha256',{}):assert sha(p)==complete['files_sha256'][rel]
            rr=read(rp)
            if folder==NEG/'verified_remote':
                assert len(rr)==204 and {r['key'] for r in rr}==negative_keys;records+=rr
            else:
                assert len(rr)==50
                ui={r['key']:r for r in newmodels[job]['records']}
                for r in rr:assert r['classification_logit']==ui[r['key']]['classification_logit'] and r['predictions']==ui[r['key']]['predictions']
        assert len(records)==354 and {r['key'] for r in records}==set(samplemap)
        records={r['key']:r for r in records};items=[]
        for sm in samples:
            r=records[sm['key']];pred=r['predictions'];assert len(pred)<=1 and math.isfinite(r['classification_logit'])
            if 'image_sha256' in r:assert r['image_sha256']==sm['image_sha256']
            if pred:
                p=pred[0];x1,y1,x2,y2=p['xyxy'];assert all(math.isfinite(t) for t in p['xyxy']) and 0<=x1<x2<=sm['width'] and 0<=y1<y2<=sm['height'] and .3<=p['score']<=1
            pb=pred[0]['xyxy'] if pred else None;ov=legacy.iou(sm['ground_truth_box'],pb) if sm['label'] else 0.
            hit=int(sm['label']==1 and pb is not None and ov>=.5)
            item=dict(**sm,classification_logit=r['classification_logit'],predicted_label=int(r['classification_logit']>=0),prediction_box=pb,objectness_score=pred[0]['score'] if pred else None,iou=ov,localization_tp=hit,localization_fp=int(pb is not None)-hit,localization_fn=sm['label']-hit)
            items.append(item);perimage.append(dict(configuration=m['id'],job=job,seed=m['seed'],classifier_trained=expected_trained,**item))
        row,cl=legacy.evaluate(m,items,'all354');allmetrics.append(row);perclass+=cl
        filt=[r for r in items if not r['known_train_validation_frame_overlap']];row,cl=legacy.evaluate(m,filt,'exclude_known_train_validation_frame_overlap');filteredmetrics.append(row);perclass+=cl
        rr,_=legacy.evaluate(m,[r for r in items if r['key'] in old_keys or r['key'] in negative_keys],'previous304_regression');old_regression.append(rr)
        save(out/'data/models'/(job+'.json'),items)
        if k%20==0:print('metrics',k+1,'/105',flush=True)
    assert len(perimage)==37170 and len(perclass)==420
    previous={r['job']:r for r in read(NEG/'review/all_model_metrics.json')};regression_diff={}
    for r in old_regression:
        oldrow=previous[r['job']];diff={k:[oldrow[k],v] for k,v in r.items() if k not in ['scope'] and isinstance(v,(int,float)) and not isinstance(v,bool) and abs(v-oldrow[k])>1e-12}
        if diff:regression_diff[r['job']]=diff
    # Classification predictions for the old304 cohort must be unchanged.
    assert not any(k.startswith('classification_') for d in regression_diff.values() for k in d)
    metrics=['classification_macro_f1','classification_positive_f1','classification_negative_f1','classification_weighted_f1','classification_micro_f1','classification_accuracy','classification_precision','classification_recall','classification_negative_false_positive_rate','localization_f1_iou50','localization_precision_iou50','localization_recall_iou50','negative_false_box_rate','mean_iou_positives_empty_zero']
    def summarize(rows):
        groups=collections.defaultdict(list)
        for r in rows:groups[r['configuration']].append(r)
        result=[]
        for ident,g in groups.items():
            assert sorted(x['seed'] for x in g)==[26,27,28]
            s=dict(configuration=ident,classifier_trained=g[0]['classifier_trained'],models=3,positive_support=g[0]['positive_support'],negative_support=g[0]['negative_support'])
            for k in metrics:s[k+'_mean']=statistics.mean(x[k] for x in g);s[k+'_sample_sd']=statistics.stdev(x[k] for x in g)
            result.append(s)
        return result
    summary=summarize(allmetrics);filtered_summary=summarize(filteredmetrics)
    save(out/'all_model_metrics.json',allmetrics);save(out/'filtered_model_metrics.json',filteredmetrics);save(out/'configuration_summary.json',summary);save(out/'filtered_configuration_summary.json',filtered_summary);save(out/'per_class_metrics.json',perclass)
    clean_models=[{k:m[k] for k in ['id','job','seed','title','family','classifier_trained','weight_sha256']} for m in (models[job] for job in ordered)]
    save(out/'data/review_data.json',dict(images=samples,models=clean_models));save(out/'sample_manifest.json',samples)
    csvwrite(out/'105模型_354图完整指标.csv',allmetrics);csvwrite(out/'105模型_排除已知重叠完整指标.csv',filteredmetrics);csvwrite(out/'35配置_354图三种子汇总.csv',summary);csvwrite(out/'35配置_排除已知重叠三种子汇总.csv',filtered_summary);csvwrite(out/'分类逐类指标.csv',perclass)
    flat=[]
    for r in perimage:
        d=dict(r)
        for k in ['ground_truth_box','prediction_box']:d[k]=json.dumps(d[k],ensure_ascii=False)
        flat.append(d)
    csvwrite(out/'全部37170条逐图评估.csv',flat)
    manifestflat=[]
    for r in samples:d=dict(r);d['ground_truth_box']=json.dumps(d['ground_truth_box']);manifestflat.append(d)
    csvwrite(out/'354张样本与标注来源.csv',manifestflat)
    overlap=collections.Counter(r['group'] for r in samples if r['known_train_validation_frame_overlap'])
    provenance=collections.Counter(r['annotation_source'] for r in samples if r['label']);manual=sum(r['manually_adjusted'] for r in samples if r['label'])
    scope=dict(images=354,positive_images=150,negative_images=204,configurations=35,models=105,predictions=37170,filtered_images=len(filt),filtered_positive=sum(r['label'] for r in filt),filtered_negative=sum(1-r['label'] for r in filt),overlap_by_group=dict(overlap),annotation_selected_source_counts=dict(provenance),manually_adjusted_positive_boxes=manual,exact_image_sha_duplicates=duplicate_sha,threshold=.3,iou_threshold=.5,class_threshold_logit=0,classification_gate_for_boxes=False,classification_primary='macro F1 with fixed labels [0,1]',localization_primary='single reviewed primary target; wrong positive box adds FP+FN; every negative box adds FP',statistics='three seed values, mean and sample SD (ddof=1); no CI or significance claim',annotation_bias='Candidate-assisted human annotations; not an independent blind localization benchmark',overlap_note='Known frame-name train/validation overlaps only; filtered does not establish event/date independence',real_supervision='Only existing human labels/primary boxes used for evaluation; no training or threshold tuning',source_predictions='Original100 + new50 + negative204 prior saved inference; current Event/YellowRiver BF16 outputs not used',new_encoder_forwards=0,new_head_forwards=0,new_optimizer_updates=0)
    save(out/'evaluation_scope.json',scope)
    profile=dict(rows=len(perimage),models=105,configurations=35,per_configuration_seed_count=3,sample_groups=dict(collections.Counter(r['group'] for r in samples)),labels=dict(collections.Counter(r['label'] for r in samples)),missing_logits=sum(not math.isfinite(r['classification_logit']) for r in perimage),empty_predictions=sum(r['prediction_box'] is None for r in perimage),per_model_positive_iou_range=[min(r['mean_iou_positives_empty_zero'] for r in allmetrics),max(r['mean_iou_positives_empty_zero'] for r in allmetrics)],source_annotation_regression_changes=regression_diff)
    save(out/'data_profile.json',profile)
    # Recheck the exact live annotation files at the end; never write into review stores.
    for p in annotation_files:assert sha(p)==sources[str(p.resolve())],'Human annotation changed during snapshot'
    save(out/'input_sha256.json',sources)
    save(out/'metrics_receipt.json',dict(status='PASS',utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),scope=scope,input_files_hashed=len(sources),old304_classification_regression='PASS',old304_metric_changes=regression_diff,code_sha256=sha(__file__),new_optimizer_updates=0,new_model_forwards=0))
    save(ROOT/'latest_run.json',dict(run=str(out),status='METRICS_PASS'))
    print(json.dumps(dict(out=str(out),scope=scope,core=[r for r in summary if r['configuration'] in ['B11','U0','U3','U6']]),ensure_ascii=False,indent=2),flush=True)
if __name__=='__main__':main()
