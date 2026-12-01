from pathlib import Path
import collections, hashlib, json, statistics
ROOT=Path(__file__).resolve().parent;P=ROOT.parents[1]
REPORT=P/'review/354图_105模型综合评估_20261106/run_20261106_153704_008732'
BASE=P/'B方案_云端完整消融_20261104/aurora_b_cloud'
DIAG=P/'B方案_云端完整消融_20261104/post96_diagnostics/technical_delivery_20261105_1628'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def agg(rows,key):
    v=[r[key] for r in rows];return dict(mean=statistics.mean(v),sd=statistics.stdev(v) if len(v)>1 else 0,values=v)
def main():
    import sys
    sys.path.insert(0,str(P/'review/354图_105模型综合评估_20261106/tool_deps'))
    from pypdf import PdfReader
    pp=P.parent/'code_stable/Patch_Pattern_Coupled_Attention_Map_for_Weakly_Supervised_Localization_of_Aurora_Vortex_Structures__1_.pdf'
    paper=PdfReader(pp)
    excerpt='\n'.join(p.extract_text() for p in paper.pages[:3])
    (ROOT/'PPCAM_source_excerpt.txt').write_text(excerpt,encoding='utf-8')
    files={n:REPORT/n for n in ['configuration_summary.json','filtered_configuration_summary.json','evaluation_scope.json','completion_receipt.json']}
    for n in ['synthetic_train_fit.json','synthetic_threshold_sensitivity.json','paired_shortcut_tests.json','coordinate_roundtrip.json','fixed_geometry_baselines.json','remaining_completion_receipt.json','decoder_route_audit.json']:files[n]=DIAG/n
    files['original_summary.json']=P/'B方案_云端完整消融_20261104/review/96次消融汇总_20261105/summary_by_config.json'
    for n in ['model.py','experiments.py','worker.py','encoder.py','inference.py','reference/network_original.py','reference/spatial_original.py','data/manifest.json']:files['base/'+n]=BASE/n
    for n in ['protocol.py','online.py','train_worker.py']:files['online/'+n]=P/'Qwen视觉解冻对照_20261105'/n
    for n in ['fast_online.py','fast_worker.py']:files['fast/'+n]=P/'Qwen视觉解冻加速_20261105'/n
    files['synthetic_generator.py']=P/'Qwen与MobileNet_人工框形态对照_20261102/data.py'
    manifest=read(BASE/'data/manifest.json')
    counts=collections.Counter((r['domain'],r['split'],r.get('label',-1)) for r in manifest)
    fit=read(DIAG/'synthetic_train_fit.json')['rows'];paired=read(DIAG/'paired_shortcut_tests.json')['rows'];threshold=read(DIAG/'synthetic_threshold_sensitivity.json')['rows']
    selected={}
    for phase in ['source','final']:
        for split in ['train','validation']:
            rr=[r for r in fit if r['job'].startswith('B11_') and r['phase']==phase and r['split']==split]
            selected[phase+'/'+split]={k:agg(rr,k) for k in ['synthetic_positive_mean_iou','synthetic_f1_iou05','synthetic_positive_recall_iou05','synthetic_negative_box_rate']} if rr else {}
    (ROOT/'evidence_snapshot.json').write_text(json.dumps(dict(input_files={k:dict(path=str(v),sha256=sha(v)) for k,v in files.items()},dataset_counts=[dict(domain=k[0],split=k[1],label=k[2],images=v) for k,v in sorted(counts.items())],real_full=read(files['configuration_summary.json']),real_filtered=read(files['filtered_configuration_summary.json']),original_summary=read(files['original_summary.json']),B11_fit=selected,baseline=read(DIAG/'fixed_geometry_baselines.json'),B11_pairs=[r for r in paired if r['job'].startswith('B11_')],B11_thresholds=[r for r in threshold if r['job'].startswith('B11_')]),ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(dict(dataset_counts=[(list(k),v) for k,v in sorted(counts.items())],fit_groups=list(selected),pair_keys=list(paired[0]),threshold_keys=list(threshold[0]),original_metrics=list(read(files['original_summary.json'])[0]['metrics'])),ensure_ascii=False))
if __name__=='__main__':main()
