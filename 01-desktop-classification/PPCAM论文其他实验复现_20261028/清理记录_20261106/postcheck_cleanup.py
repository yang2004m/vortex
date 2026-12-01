"""Read-only integrity checks after recoverable cleanup; no model inference."""
from pathlib import Path
import json,hashlib,datetime,csv
from prepare_cleanup import ROOT,PROJECT,WORKSPACE,BACKUP,read,write,sha

def main():
    plan=read(ROOT/'cleanup_plan.json');q=read(ROOT/'quarantine_receipt.json')
    rows=[json.loads(x) for x in (ROOT/'quarantine_journal.jsonl').read_text(encoding='utf-8-sig').splitlines() if x.strip()]
    assert len(rows)==len(plan['candidates'])==876
    for r in rows:
        assert r['status']=='MOVED_RECOVERABLE' and not Path(r['source']).exists()
        p=Path(r['destination']);assert p.is_file() and p.stat().st_size==r['bytes']
    after=[]
    for i,r in enumerate(plan['retained_models']):
        p=Path(r['path']);assert p.is_file() and p.stat().st_size==r['bytes'] and sha(p)==r['sha256'],r['job']
        after.append(dict(**r,post_cleanup_sha256_match=True))
        if (i+1)%25==0:print('Post-cleanup final SHA verified',i+1,flush=True)
    write(ROOT/'retained_105_models_after.json',after)
    snapshot=read(BACKUP/'SNAPSHOT_MANIFEST.json');signed={r['path']:r for r in snapshot['entries'] if r.get('kind')=='file'}
    related=[]
    for r in plan['retained_related_source_stage_weights']:
        p=Path(r['path']);assert p.is_file() and p.stat().st_size==r['bytes']
        h=sha(p);relative=p.relative_to(BACKUP/'mirror').as_posix();assert h==signed[relative]['sha256']
        related.append(dict(**r,sha256=h))
    write(ROOT/'retained_related_source_stage_weights.json',related)
    print('Related source-stage weights verified',len(related),flush=True)
    for p,h in read(ROOT/'protected_current_bindings.json').items():assert sha(p)==h,p
    changed=[]
    for r in read(ROOT/'protected_annotation_sha256.json'):
        p=Path(r['path']);assert p.is_file(),str(p)
        if sha(p)!=r['sha256']:changed.append(str(p))
    for r in read(ROOT/'protected_raw_data_inventory.json'):
        p=Path(r['path']);assert p.is_file() and p.stat().st_size==r['bytes'] and p.stat().st_mtime_ns==r['mtime_ns'],str(p)
    finals=list((BACKUP/'mirror').rglob('final.pt'));assert len(finals)==105
    event=PROJECT/'Event_全模型本地推理_20261106';full=None
    latest=event/'latest_full_run.json'
    if latest.exists():
        run=Path(read(latest)['run']);c=read(run/'completion_receipt.json');e=read(run/'worker_exit.json')
        assert c['status']=='PASS' and c['models']==105 and c['prediction_rows']==45465 and e['exit_code']==0
        full=dict(run=str(run),models=105,images=433,prediction_rows=45465,worker_exit=0,new_optimizer_updates=c['new_optimizer_updates'])
    with (ROOT/'quarantined_files.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['volume','source','destination','bytes','reason','status']);w.writeheader();w.writerows({k:r[k] for k in w.fieldnames} for r in rows)
    index=dict(status='PASS',canonical_models=after,independent_models=105,related_pretraining_stage_checkpoints=related,
        shared_official_encoder=str(PROJECT/'B方案_云端完整消融_20261104/aurora_b_cloud/assets/vision.safetensors'),note='Canonical final105 retained in original paths; source-stage checkpoints belong to these experiments. Obsolete files are recoverably quarantined, not permanently deleted.')
    write(ROOT/'current_105_model_index.json',index)
    result=dict(status='PASS' if not changed else 'PRESERVED_WITH_EXTERNAL_ANNOTATION_CHANGES',utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        final_models_verified=105,related_stage_weights_verified=len(related),protected_annotation_files=plan['protected_annotation_files'],annotation_changes_during_cleanup=changed,
        protected_raw_data_files=plan['protected_raw_data_files'],quarantined_files=len(rows),quarantined_bytes=sum(r['bytes'] for r in rows),permanent_deletions=0,disk_space_freed_by_design=0,
        quarantine_roots=[str(WORKSPACE/'_obsolete_quarantine_20261106'),str(BACKUP/'_obsolete_quarantine_20261106')],event_completed=full,
        irreversible_deletion='Blocked by automatic approval review; requires user confirmation of concrete manifest',
        no_remote_mutations=True)
    write(ROOT/'cleanup_postcheck_receipt.json',result);print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)
if __name__=='__main__':main()
