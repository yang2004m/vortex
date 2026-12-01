import csv
import gzip
import json
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from real_core import (METHODS, VIEWS, agreement, array_sha, dump, extract, field,
                       graph, sha, transform, unflatten_paths)


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    with Path(path).open('w', encoding='utf-8-sig', newline='') as f:
        w=csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def roi_mask(shape, box):
    y,x=np.mgrid[:shape[0],:shape[1]]
    return (x>=box[0])&(x<=box[2])&(y>=box[1])&(y<=box[3])


def longest_inside(paths, box):
    longest=0.
    for p in paths:
        inside=(p[:,0]>=box[0])&(p[:,0]<=box[2])&(p[:,1]>=box[1])&(p[:,1]<=box[3])
        boundaries=np.r_[0, np.flatnonzero(inside[1:]!=inside[:-1])+1, len(p)]
        for a,b in zip(boundaries[:-1],boundaries[1:]):
            if inside[a] and b-a>1:
                longest=max(longest,float(np.linalg.norm(np.diff(p[a:b].astype(float),axis=0),axis=1).sum()))
    return longest


def describe(values):
    valid=np.asarray([v for v in values if v is not None],float)
    return dict(n_total=len(values),n_finite=len(valid),n_null=len(values)-len(valid),
                mean=float(valid.mean()) if len(valid) else None,
                median=float(np.median(valid)) if len(valid) else None,
                minimum=float(valid.min()) if len(valid) else None,
                maximum=float(valid.max()) if len(valid) else None,
                p25=float(np.quantile(valid,.25)) if len(valid) else None,
                p75=float(np.quantile(valid,.75)) if len(valid) else None)


def evaluate(root,protocol,arc):
    out=root/'results'
    lock=json.loads((out/'extraction_lock.json').read_text(encoding='utf-8'))
    for name,value in lock['files'].items():
        if sha(out/name)!=value['sha256']:
            raise AssertionError('Locked extraction artifact changed')
    images=json.loads((root/'images_manifest.json').read_text(encoding='utf-8'))['records']
    # First use of old boxes occurs after full-image maps have been locked.
    boxes={r['id']:r['boxes'] for r in json.loads((root/'evaluation_boxes.json').read_text(encoding='utf-8'))['records']}
    graph_rows=read_csv(out/'graph_metrics.csv')
    metrics={(r['id'],r['method'],r['view']):r for r in graph_rows}
    input_rows=json.loads((out/'actual_inputs.json').read_text(encoding='utf-8'))['records']
    inputs={(r['id'],r['view']):r['input_sha256'] for r in input_rows}
    stable,box_rows,box_stable=[],[],[]
    cached={}
    checked_maps,reextracts=0,0
    selected={r['id'] for r in protocol['selected_visual_cases']}
    for image in images:
        dat=np.load(out/'maps'/f"{image['id']}.npz",allow_pickle=False)
        cached[image['id']]=dat
        gray=np.asarray(Image.open(image['path']).convert('L'),float)/255
        if not np.array_equal(np.rint(gray*255).astype(np.uint8),dat['gray']):
            raise AssertionError('Cached original image differs')
        for view in VIEWS:
            actual=transform(gray,view,image['sha256'])
            if array_sha(actual)!=inputs[image['id'],view]:
                raise AssertionError('Actual whole-image input differs')
            for method in METHODS:
                key=method+'__'+view
                bone,degree=dat[key+'__skeleton'],dat[key+'__degree']
                paths2,degree2,stats2=graph(bone)
                if not np.array_equal(degree,degree2):
                    raise AssertionError('Graph reconstruction differs')
                recorded=metrics[image['id'],method,view]
                for name,value in stats2.items():
                    if abs(float(recorded[name])-value)>1e-7:
                        raise AssertionError('Graph summary reconstruction differs')
                if view=='nominal' and image['id'] in selected:
                    result=extract(actual,method)
                    if not np.array_equal(result[0],bone) or not np.array_equal(result[1],dat[key+'__foreground']):
                        raise AssertionError('Selected-case extraction replay differs')
                    reextracts+=1
                if view=='nominal':
                    nominal=bone
                    ndegree=degree
                    paths=unflatten_paths(dat[key+'__points'],dat[key+'__offsets'])
                    for box_i,box in enumerate(boxes[image['id']]):
                        region=roi_mask(bone.shape,box)
                        diagonal=float(np.hypot(box[2]-box[0],box[3]-box[1]))
                        longest=longest_inside(paths,box)
                        npixels=int((bone&region).sum())
                        box_rows.append(dict(id=image['id'],filename=Path(image['path']).name,method=method,
                                             box_index=box_i,box=json.dumps(box),skeleton_pixels=npixels,
                                             longest_trace_inside=longest,box_diagonal=diagonal,
                                             longest_over_diagonal=longest/diagonal,
                                             endpoints=int(((degree==1)&region).sum()),
                                             branch_pixels=int(((degree>=3)&region).sum()),
                                             within_box_components=int(ndi.label(bone&region,np.ones((3,3)))[1]),
                                             field_fraction=float(field(bone.shape)[region].mean()),
                                             proxy_empty=int(npixels==0),proxy_no_half_diag_trace=int(longest<.5*diagonal),
                                             semantic_retention='unknown_no_curve_ground_truth'))
                else:
                    basekey=method+'__nominal'
                    nominal,ndegree=dat[basekey+'__skeleton'],dat[basekey+'__degree']
                    a=agreement(nominal,bone)
                    endpoints=agreement(ndegree==1,degree==1)
                    stable.append(dict(id=image['id'],filename=Path(image['path']).name,date=image['date'],
                                       method=method,view=view,**a,endpoint_f1=endpoints['f1'],
                                       skeleton_length_ratio=float(bone.sum()/max(nominal.sum(),1))))
                    for box_i,box in enumerate(boxes[image['id']]):
                        region=roi_mask(bone.shape,box)
                        a=agreement(nominal&region,bone&region)
                        box_stable.append(dict(id=image['id'],method=method,view=view,box_index=box_i,**a))
                checked_maps+=1
        for key in dat.files:
            if dat[key].dtype.kind=='f' and not np.isfinite(dat[key]).all():
                raise AssertionError('Nonfinite cache')
    if checked_maps!=312 or len(box_rows)!=90 or len(stable)!=234 or len(box_stable)!=270:
        raise AssertionError('Coverage/counts differ')
    write_csv(out/'whole_repeatability.csv',stable)
    write_csv(out/'box_support_proxies.csv',box_rows)
    write_csv(out/'box_repeatability.csv',box_stable)
    # Validate all arc transactions and every original extracted vertex, with no refit or parameter change.
    from run_real import dense_residual
    fit_rows=read_csv(out/'arc_metrics.csv')
    fit_lookup={r['key']:r for r in fit_rows}
    seen=set(); fit_count=0; pieces_checked=0; max_dense_delta=0.
    with gzip.open(out/'arc_fits.jsonl.gz','rt',encoding='utf-8') as f:
        for line in f:
            result=json.loads(line)
            if result['key'] in seen:
                raise AssertionError('Duplicate fitted transaction')
            seen.add(result['key'])
            dat=cached[result['id']]
            key=result['method']+'__nominal'
            offsets=dat[key+'__offsets']
            p=dat[key+'__points'][offsets[result['path_index']]:offsets[result['path_index']+1]].astype(float)
            d=np.r_[0,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]
            ss=d/d[-1]
            errors=dense_residual(p,ss,result['pieces'])
            row=fit_lookup[result['key']]
            max_dense_delta=max(max_dense_delta,abs(float(errors.max())-float(row['dense_max_error'])))
            n=int(row['fit_points'])
            sample,s=arc.resample(p,n,ss)
            serr=dense_residual(sample,s,result['pieces'])
            if serr.max()>result['tolerance']+1e-7 or abs(float(errors.max())-float(row['dense_max_error']))>1e-7:
                raise AssertionError('Arc sampled/dense error reconstruction differs')
            if result['pieces'][0]['index_start']!=0 or result['pieces'][-1]['index_end']!=n-1:
                raise AssertionError('Fit endpoint coverage differs')
            for a,b in zip(result['pieces'][:-1],result['pieces'][1:]):
                if a['index_end']!=b['index_start']:
                    raise AssertionError('Fit interval hole')
            pieces_checked+=len(result['pieces']); fit_count+=1
    if fit_count!=len(fit_rows):
        raise AssertionError('Missing fit rows')
    summary={}
    for method in METHODS:
        nominal=[r for r in graph_rows if r['method']==method and r['view']=='nominal']
        b=[r for r in box_rows if r['method']==method]
        summary[method]=dict(
            nominal={k:describe([float(r[k]) for r in nominal]) for k in ('skeleton_pixels','components','branch_clusters','paths_length_ge8','eligible_length_fraction','longest_path')},
            whole_repeatability={view:describe([r['f1'] for r in stable if r['method']==method and r['view']==view]) for view in VIEWS[1:]},
            endpoint_repeatability={view:describe([r['endpoint_f1'] for r in stable if r['method']==method and r['view']==view]) for view in VIEWS[1:]},
            box_repeatability={view:describe([r['f1'] for r in box_stable if r['method']==method and r['view']==view]) for view in VIEWS[1:]},
            box_support=dict(boxes=45,empty=sum(r['proxy_empty'] for r in b),
                             no_half_diag_trace=sum(r['proxy_no_half_diag_trace'] for r in b),
                             minimum_field_fraction=min(r['field_fraction'] for r in b),
                             semantic_recall=None, detection_f1=None),
            fit={str(e):dict(paths=sum(r['method']==method and float(r['tolerance'])==e for r in fit_rows),
                           sampled_error=describe([float(r['sampled_max_error']) for r in fit_rows if r['method']==method and float(r['tolerance'])==e]),
                           dense_error=describe([float(r['dense_max_error']) for r in fit_rows if r['method']==method and float(r['tolerance'])==e]),
                           paths_with_dense_tolerance_violation=sum(r['method']==method and float(r['tolerance'])==e and float(r['dense_violating_fraction'])>0 for r in fit_rows)) for e in (1.,2.)})
    dump(out/'summary.json',dict(methods=summary,statistical_unit='39historical images from28dates;45boxes are nested proxies',
                                semantic_recall=None, detection_f1=None, synthetic_classifier_not_applied=True))
    dump(out/'local_numeric_audit.json',dict(status='PASS_same_author_cache_and_geometry_audit',independent=False,
                                           maps_graphs_rebuilt=checked_maps,nominal_reextractions=reextracts,
                                           extraction_replay_scope='8fixed case/method maps only; not all312 extractions repeated',
                                           input_transform_hashes_recomputed=156,box_proxy_rows=90,
                                           arc_path_fit_records_rechecked=fit_count,pieces_rechecked=pieces_checked,
                                           max_dense_reconstruction_delta=max_dense_delta,locked_extraction_hashes_verified=True,
                                           box_file_used_only_after_extraction_lock=True,
                                           no_skeleton_truth_or_semantic_success_verification=True))
