from pathlib import Path
import json,hashlib,datetime,re
from html.parser import HTMLParser
ROOT=Path(__file__).resolve().parent.parent
OUT=ROOT/'review/96次消融与诊断最终汇总_20261105';RAW=ROOT/'post96_diagnostics/technical_delivery_20261105_1628';DEP=ROOT/'deployment'
def load(p):return json.loads(p.read_text(encoding='utf-8'))
def save(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
class Links(HTMLParser):
    def __init__(self):super().__init__();self.links=[];self.images=0
    def handle_starttag(self,tag,attrs):
        a=dict(attrs)
        if tag=='img':self.images+=1
        for k in ['href','src']:
            if k in a:self.links.append(a[k])
for name in ['index.html','paired_gallery.html']:
    z=Links();z.feed((OUT/name).read_text(encoding='utf-8'))
    for link in z.links:
        if link.startswith(('http:','https:','#')):continue
        assert (OUT/link.split('#')[0]).exists(),(name,link)
    if name=='paired_gallery.html':assert z.images==576
build=load(OUT/'report_build_receipt.json');build['visual_review']='ACTUAL_CONTACT_SHEET_INSPECTED: first frozen positive base, all10 transforms, B11_seed26; not a full192x3 semantic review'
build['visual_observations']=['Target remains visible in all10 displayed transforms','Bright disk lies outside designated target','Prediction follows translations in displayed case; predicted envelope often shorter than designated GT','No claim that all gallery outputs are correct']
build['html_local_links_verified']=True
save(OUT/'report_build_receipt.json',build)
now=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()
complete=load(RAW/'remaining_completion_receipt.json');snap=load(ROOT/'post96_diagnostics/remote_snapshot_1626.json')
assert complete['status']=='PASS' and snap['remaining_worker_exit']['exit_code']==0 and snap['process_command'] is None
assert snap['remaining_failure'] is None and all(v=='PASS' for v in complete['tasks'].values())
files={str(p.relative_to(OUT)):{'sha256':sha(p),'bytes':p.stat().st_size} for p in OUT.rglob('*') if p.is_file()}
receipt=dict(status='TECHNICAL_DELIVERY_COMPLETE',checked_china=now,formal_jobs=96,formal_optimizer_updates=673920,
    tasks=complete['tasks'],diagnostic_counts=complete['counts'],diagnostic_worker_exit_code=0,no_active_training_or_diagnostic_worker=True,
    new_report_model_forwards=0,new_report_optimizer_updates=0,local_report=str(OUT/'index.html'),
    source_policy_results_preserved=True,remote_raw_directory='/root/autodl-tmp/aurora_ablation_20261104/post96_diagnostics/run_20261105_145740',
    downloaded_archive_sha256=load(ROOT/'post96_diagnostics/download_receipt.json')['archive_sha256'],
    final_remote_audit=load(RAW/'external_final_audit.json'),files=files,
    real_localization_metrics_computed=False,limitations=['programmatically specified synthetic targets; only5 design parents','real annotations incomplete','three initialization seeds, not independent datasets','all8 PASS denotes execution integrity, not accuracy PASS'],
    automation_pause_pending=True)
save(OUT/'completion_receipt.json',receipt)
old=load(DEP/'followup_status.json');hist=DEP/'followup_history';hist.mkdir(exist_ok=True)
save(hist/'before_post96_final_delivery_20261105.json',old)
old.update(checked_china=now,status='ALL96_AND_8_DIAGNOSTICS_TECHNICALLY_DELIVERED',post96_diagnostics_complete=True,
    diagnostic_tasks=complete['tasks'],diagnostic_counts=complete['counts'],diagnostic_worker_pid=None,diagnostic_process_command=None,
    diagnostic_failure=None,diagnostic_new_optimizer_updates=0,diagnostic_latest_event=dict(event='all_diagnostics_completed',utc='2026-11-05T08:10:52.890230+00:00'),
    final_report=str(OUT/'index.html'),final_delivery_receipt=str(OUT/'completion_receipt.json'),
    diagnostic_snapshot='../post96_diagnostics/remote_snapshot_1626.json',next_action='Pause automation96; authorized technical work complete',
    routine_notification_sent=False,completion_notification_pending=True)
save(DEP/'followup_status.json',old)
d=load(DEP/'post96_diagnostic_status.json');d.update(status='ALL8_PASS_REPORT_DELIVERED',checked_china=now,tasks=complete['tasks'],
    counts=complete['counts'],worker_pid=None,new_head_forwards=375552,new_encoder_forwards=192,new_optimizer_updates=0,worker_exit_code=0,
    report=str(OUT/'index.html'),delivery_receipt=str(OUT/'completion_receipt.json'))
save(DEP/'post96_diagnostic_status.json',d)
print(json.dumps(dict(status=receipt['status'],tasks=receipt['tasks'],counts=receipt['diagnostic_counts'],report=str(OUT/'index.html')),ensure_ascii=False))
