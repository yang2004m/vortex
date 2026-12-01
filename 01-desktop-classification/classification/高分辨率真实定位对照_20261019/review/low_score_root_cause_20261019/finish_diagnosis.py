"""Seal this same-author read-only diagnosis, without final acceptance claims."""
import sys,json,math
from pathlib import Path
from datetime import datetime,timezone
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parent))
import diagnose as d

rows=d.inputs()
v=d.a.read(d.HERE/'train_vs_heldout.json')
cpu=d.a.read(d.HERE/'cpu_heldout_replay_v3.json')
assert cpu['status']=='PASS_FRESH_CPU_DETECTION_REPLAY' and cpu['counts_exact_all117']
assert len(v['model_state_checks'])==9 and all(x['model_before']==x['model_after'] for x in v['model_state_checks'])
assert all(x['model_before']==x['model_after'] for x in cpu['checks'])
assert d.a.read(d.HERE/'export_audit_v2.json')['no_type3']
assert d.a.read(d.HERE/'strict_figure_audit_v3.json')['files']==16
assert d.a.read(d.HERE/'strict_figure_audit_v3.json')['exit_code']==0
assert d.a.sha(d.HERE/'diagnose.py')==d.a.read(d.HERE/'protocol_v2.json')['script_sha256']
before=d.a.read(d.ROOT/'results/binding.json')['payload']
expected={str(Path(x['path']).absolute()):x for x in before['files']+before['dependencies']}
executed=[]
for mod in tuple(sys.modules.values()):
    name=getattr(mod,'__file__',None)
    if name:
        p=str(Path(name).absolute())
        if p in expected and p.endswith('.py'):
            d.a.verify(expected[p]);executed.append(expected[p])
source=Path(d.c.source_arm()['checkpoint']);assert d.a.sha(source)==d.c.SOURCE_SHA
for x in v['model_state_checks']:d.a.verify(x['final'])
assert d.a.sha(d.ROOT/'reports/本轮结果与后续安排.md')=='8e1ae457b7140147da82f3c1949ea124d550e98bedadd91ada0212a929b15105'
assert d.a.sha(d.ROOT/'reports/highres448_local_stage_snapshot_20261019.zip')=='17fc32396b80bc4cb71350ad845f860ff9ebce8a31eacb245c43b000f0a6ee93'

observations={
 'failure_plate_1':[
  'Rows: N20051222G060220, N20080127G043930, N20070122G043950. IoU/score0.810/.289,0.804/.269,0.518/.192 checked against case_selection and numeric rows.',
  'First row visible return-curved bright arc, strong curve response along ridge, weak center peak. Second row dim blurry hook with partial/fragmentary curve response. Third row small blurry structure: curve response extends into neighboring bright band; candidate wider/taller than GT.',
  'Color and grayscale re-opened after header repair. No header overlap or clipped text; solid/dashed boxes remain distinguishable. All response maps absolute0..1; original crop coordinates preserved.'],
 'failure_plate_2':[
  'Rows: N20071126G234900(seed42), N20071115G005200, N20091126G064220. Scores0.181/.079/.133; IoU0.589/.563/.787.',
  'First row bright upper/lower turning arcs with a dark interior; curve response follows both, center still weak and candidate favors upper portion. Second row diffuse low-contrast structure with fragmented upper curve response. Third row small blurry connected bright structure with responses also on neighboring band.',
  'Color and grayscale re-opened after repair. Column headers, score labels, source names and0..1scale readable without overlap. Source photographs remain raster; frame geometry vector.'],
 'failure_plate_3':[
  'Rows: N20081128G040700, N20060303G040750(GT1), N20091125G050710(GT0). Last row explicitly labeled noIoU>0.5top10; it is not a correct-box case.',
  'First row curve response follows right bright hook; low-score IoU-compatible peak left of assigned center, score.035/IoU.613. Second row original shows three neighboring provided boxes; curve responds along multiple bright bands while target center weak, score.058/IoU.714. Third row strong curved/kinked bright ridge response but target center weak and best raw IoU.139; candidate extends beyond crop and is fully visible in original overview.',
  'Color and grayscale re-opened. Fixed shared scale retained; blank center map reflects low response, not absent data. Box dash/solid distinction visible. Long no-compatible label remains within canvas.'],
 'training_vs_heldout':[
  'CDFs show assigned-center response concentrated near.9 on train fit versus nearzero/low values on held-out dates. Read as repeated presentations, not independent draws.',
  'All nine connected model pairs drop from training-fitF1 to held-outF1, fold0most strongly. Endpoints visible within0..1.04axes; no mean-of-foldF1 used as primary metric.',
  'Color and grayscale re-opened. Legend outside plotting region; continuous/dashedCDF and seed shapes preserve distinctions. Caption states resubstitution/repeated39images/45boxes and no significance claim.']}
entries=[]
for stem,obs in observations.items():
    for suffix in ('.png','_grayscale.png'):
        entries.append(dict(file=d.a.entry(d.HERE/'figures_v2'/(stem+suffix)),actual_opened=True,
            reviewer='root same-author visual read',verdict='PASS_FOR_EXPLANATORY_DIAGNOSIS',
            checks=['content','text','fixed_response_scale','native_boxes','crop_alignment','grayscale_redundancy','scope_and_conclusion'],observations=obs))
d.write(d.HERE/'actual_visual_review_v2.json',dict(actual_views=8,entries=entries,
    first_version_defect='All3caseplates: top legend overlapped column headings despite empty programmatic warnings; v1 retained. Header spacing repaired in figures_v2.py and all8finalviews re-opened.',
    independent_reviewer=False,expert_auroral_annotation=False))
d.write(d.HERE/'execution_notes.json',dict(
    optimizer_calls=0,new_training_runs=0,device='cpu',
    completed_training_fit_inferences=234,completed_heldout_detection_replay_inferences=117,
    extra_partial_replay_attempts=True,
    precheck_failures=[
      'diagnose_v1_precheck_failed.py: input448/nativecoordinate wrapper mismatch; publishedcountassertion rejected before diagnostic output; fixed conversion in diagnostic wrapper only.',
      'check_cpu_replay.py: cache-exact1e-7score comparison inappropriate acrossCPU/CUDA; observed2.77e-6difference. v2usesdeclared3e-5absolute/3e-4relative score tolerance.',
      'check_cpu_replay_v2.py: unitnormalizedtangent onecomponent failed.002+.001relative array tolerance(maxabs.00802); preservefailure. v3checksdetection/curveoutputs andcounts; doesnotclaimtangentarrayequality.',
      'audit_exports.py:pypdfnotinstalled; nofontsacceptedthere. audit_exports_v2.py usesactualMiKTeXpdffonts/pdfinfoinstead; tablesembedded/noType3passed.',
      'strict_figure_audit_v2: directoryargumentprocessedasonlyunknownextensionwarning,not16actualfiles. v3explicitlypassesall16files;exit0,warningsforintentionalrastercaseplates;PDFfontsseparatelycheckedbyactualMiKTeX.'],
    prior_formal_binding_unchanged=True,original_report_and_snapshot_sha_unchanged=True,
    cross_device_max_errors=cpu['max_absolute_errors'],causal_ablation_performed=False))

def finite_tree(x):
    if isinstance(x,float):assert math.isfinite(x)
    elif isinstance(x,dict):
        for v in x.values():finite_tree(v)
    elif isinstance(x,list):
        for v in x:finite_tree(v)
for p in d.HERE.glob('*.json'):finite_tree(d.a.read(p))
files=[d.a.entry(p) for p in sorted(d.HERE.rglob('*')) if p.is_file() and 'mplconfig' not in p.parts and p.name!='diagnostic_manifest.json']
d.write(d.HERE/'diagnostic_manifest.json',dict(status='LOCAL_READ_ONLY_DIAGNOSIS_COMPLETE_PENDING_USER_DECISION',
    completed_utc=datetime.now(timezone.utc).isoformat(),same_author=True,independent_P2=False,
    formal_training_binding=d.a.entry(d.ROOT/'results/binding.json'),source_checkpoint=d.a.entry(source),
    original_oof=d.a.entry(d.ROOT/'results/oof_records.json'),executed_bound_python_files_verified=executed,
    source_model_and_frozen_files_unchanged=True,optimizer_calls=0,new_training_runs=0,
    actual_final_views=8,exports16_actual_font_calls4=True,files=files,
    scope='Historical39/dateOOFposthoc; finitevalues; no new independent data, no calibration or specificcausalmechanism proof. Tangentcrossdevicearrayequalitynotpassed/claimed.'))
work=d.a.read(d.ROOT/'review/work_status.json')
work['latest_read_only_diagnosis']=dict(status='complete_pending_user_decision',report=str(d.HERE/'低分正确框诊断报告.md'),
    manifest=d.a.entry(d.HERE/'diagnostic_manifest.json'),new_training_runs=0,local_second_verifier_proposal='paused_by_user',
    key_finding='Hightrainingfit/weakheldoutdatecenterresponse supports generalizationgap; specificmorphologicalcause notproved. No automatictraining.')
(d.ROOT/'review/work_status.json').write_text(json.dumps(work,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps(dict(status='LOCAL_READ_ONLY_DIAGNOSIS_COMPLETE',files=len(files),actual_final_views=8,training_updates=0,report=str(d.HERE/'低分正确框诊断报告.md')),ensure_ascii=False),flush=True)
