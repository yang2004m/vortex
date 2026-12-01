"""Record independent review of the final narrative and reproduction manifest.

No training, inference, experiment/source mutation, or figure regeneration.
"""
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(2**20), b''):
            h.update(chunk)
    return h.hexdigest()

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def ref(path, expected=None):
    path=Path(path)
    actual=sha(path)
    if expected is not None:
        assert actual==expected, str(path)
    return dict(path=str(path),sha256=actual,bytes=path.stat().st_size)

def rows(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

def main():
    report=ROOT/'reports/几何引导PPCAM报告.md'
    manifest=ROOT/'results/复现清单.json'
    text=report.read_text(encoding='utf-8-sig')
    report_before=sha(report)
    reproduction=read(manifest)
    repro_before=sha(manifest)
    config=read(ROOT/'config.json')
    assert reproduction['key_parameters']==config
    assert reproduction['random_seed']==2026
    assert reproduction['source_signature_count']==62
    assert 'audit_geometry_results_v2.py' in reproduction['read_only_verification_command'], 'Final verification command still points at old failed v1 auditor'
    assert '最终数值验收仍在进行' not in text, 'Final acceptance paragraph is not ready for final SHA review'
    assert "--run" in reproduction['reproduce_command'] and 'code\\run_experiment.py' in reproduction['reproduce_command']
    assert 'report_geometry.py' in reproduction['render_command']
    assert 'do not blindly rerender' in reproduction['render_note']
    primary=('source','baseline_final','geometry_final')
    class_rows=rows(ROOT/'results/evaluation/classification_summary.csv')
    loc=rows(ROOT/'results/evaluation/localization_summary.csv')
    negative=rows(ROOT/'results/evaluation/strong_arc_negative_summary.csv')
    for r in class_rows:
        expected=f"| {r['name']} | {r['image_count']} | {r['correct_count']} | {float(r['accuracy']):.2%} | {float(r['vortex_f1']):.2%} |"
        assert expected in text, expected
    for r in loc:
        if r['name'] in primary and r['gate']=='ungated':
            expected=f"| {r['name']} | {r['map']} | {float(r['precision']):.2%} | {float(r['recall']):.2%} | {float(r['f1']):.2%} | {r['tp']}/{r['fp']}/{r['fn']} |"
            assert expected in text, expected
    for r in negative:
        if r['gate']=='ungated':
            expected=f"| {r['name']} | {r['map']} | {float(r['fp_per_image']):.3f} | {float(r['empty_prediction_rate']):.2%} | {float(r['classifier_fpr']):.2%} |"
            assert expected in text, expected
    fusion={r['name']:r for r in loc if r['name'] in primary and r['map']=='M3_PSA_x_SAF' and r['gate']=='ungated'}
    delta=(float(fusion['baseline_final']['f1'])-float(fusion['geometry_final']['f1']))*100
    assert f'低约{delta:.2f}个百分点' in text
    assert '4.76%' in text and '6.02%' in text and '4.19%' in text
    assert '142个误报框、41个漏检' in text and int(fusion['geometry_final']['tp'])==4
    best=read(ROOT/'results/evaluation/best_secondary.json')
    assert [(r['arm'],r['epoch']) for r in best]==[('baseline',11),('geometry',0)]
    assert all(not r['localization_evaluated'] for r in best)
    assert '第11轮（891/1095，81.37%）' in text and '第0轮（885/1095，80.82%' in text
    for required in ('39图45框是本地诊断集合','不是论文原150图','不是任务3泛化测试','未处理同源样本泄漏','没有真实时序输入','不能声称学习了演变','不能独立证明学会涡旋特征或消除shortcut','最小面积1','IoU严格大于0.5','不是目标存在概率','没有独立证明模型采用了哪一种shortcut','10张报告图导出600dpi PNG，6张案例plate导出300dpi PNG','蓝色虚线为标注框，橙色实线为融合图候选框'):
        assert required in text, required
    report_visual=read(ROOT/'review/p2_report_actual_visual_qa.json')
    case_visual=read(ROOT/'review/p2_case_actual_visual_qa.json')
    font=read(ROOT/'review/file_font_acceptance.json')
    assert report_visual['status']=='PASS' and report_visual['actual_visual_reads']==20
    assert case_visual['status']=='PASS' and case_visual['actual_visual_reads']==12
    assert font['status']=='PASS' and font['actual_pdf_font_tables']==16 and font['type3_fonts']==0
    assert 'do not show consistent localization improvement' in case_visual['scientific_conclusion']
    for e in report_visual['entries']:
        ref(e['source_csv']['path'], e['source_csv']['sha256'])
        for output in e['exports']:
            ref(output['path'],output['sha256'])
    for e in read(ROOT/'reports/figure_manifest.json'):
        assert Path(e['files'][0]['path']).as_posix() in text
    case_manifest=read(ROOT/'results/evaluation/case_plates/manifest.json')
    color_pngs=[x for x in case_manifest if x['path'].endswith('.png') and x['role']=='color image plate']
    assert len(color_pngs)==6
    assert all(Path(x['path']).as_posix() in text for x in color_pngs)
    resume=read(ROOT/'review/resume_20261017_0347.json')
    assert resume['previous_pid_verified_exited'] is True
    assert resume['previous_pid']==17356 and resume['pid']==46800
    archive=ROOT/'review/failure_20261017_032337Z'
    assert archive.is_dir() and 'PermissionError' in (archive/'pipeline_stderr.log').read_text(encoding='utf-8-sig')
    assert 'review/failure_20261017_032337Z' in text
    original=ROOT/'review/rendered_snapshot_pre_acceptance/几何引导PPCAM报告.md'
    assert original.exists()
    declared=[]
    for key in ('input_files','checkpoint_files'):
        declared.extend(ref(x['path'],x['sha256']) for x in reproduction[key])
    for key in ('source_binding','generation_helper','documentation_script'):
        x=reproduction[key]
        declared.append(ref(x['path'],x['sha256']))
    assert sha(report)==report_before and sha(manifest)==repro_before
    evidence=[ROOT/p for p in (
      'config.json','results/evaluation/classification_summary.csv','results/evaluation/localization_summary.csv',
      'results/evaluation/strong_arc_negative_summary.csv','results/evaluation/best_secondary.json',
      'review/p2_report_actual_visual_qa.json','review/p2_case_actual_visual_qa.json','review/file_font_acceptance.json',
      'review/resume_20261017_0347.json','review/rendered_snapshot_pre_acceptance/几何引导PPCAM报告.md')]
    checks=[
      dict(item='numbers_and_endpoint',status='PASS',observation='All3 classification,12 primary ungated localization and12 strong-arc rows match sourceCSV rounded values; fusion F1 source4.76/baseline6.02/geometry4.19 and1.84 percentage-point disadvantage truthful. Final12 is primary, best11/0 is secondary selected only by classification.'),
      dict(item='scientific_limits',status='PASS',observation='Single-seed fine-tuning,39/45local diagnostic,existing split/leakage retained,no new manual spatial labels,no temporal or physical vorticity claims,no demonstrated shortcut cause/removal,no universal rejection of geometry.'),
      dict(item='figure_specifications_and_semantics',status='PASS',observation='10logical report figures600dpi and6caseplates300dpi distinguishable;PDF TrueType/noType3 and editableSVG supported by independent filefont record;20report+12case actualreads supported. Original image/heatmap raster exceptions disclosed.'),
      dict(item='illustrative_cases',status='PASS',observation='Six preregistered case links and source/baseline/geometry row ordering agree with caseQA; GT blue dashed versus candidate orange solid explained; reducing fragments is not asserted as reliable localization benefit; no cherry-picked improvement claim.'),
      dict(item='failure_resume',status='PASS',observation='Original PermissionError archive exists,originalPID exit verification documented,same frozen entry/config resume,complete weights reused. Original error logs retained and renderingpending snapshots are not substituted for final acceptance.'),
      dict(item='reproduction',status='PASS',observation='Config parameters agree,62boundsource count,input/checkpoint/helper/docs declared hashes match actual bytes; final independent auditor usesv2. Train/resume command and render command separated; warning against blindly replacing accepted narrative with frozen renderer snapshot retained.'),
    ]
    out=dict(status='PASS',at_utc=datetime.now(timezone.utc).isoformat(),reviewer='geometry_p2_report_visual',
      scope='Independent read-only review of final narrative and reproduction records; does not replace the separate numerical P2 acceptance.',
      report=ref(report,report_before),reproduction_manifest=ref(manifest,repro_before),record_script=ref(__file__),
      checks=checks,evidence=[ref(p) for p in evidence],reproduction_references_rehashed=declared,
      report_or_reproduction_mutated=False,code_config_data_modified=False,training_inference_started=False,errors=[])
    path=ROOT/'review/p2_final_documentation_acceptance.json'
    assert not path.exists(), 'Preserve existing review record'
    path.write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='PASS',path=str(path),sha256=sha(path),report_sha256=report_before,reproduction_sha256=repro_before),ensure_ascii=False))

if __name__=='__main__':
    main()
