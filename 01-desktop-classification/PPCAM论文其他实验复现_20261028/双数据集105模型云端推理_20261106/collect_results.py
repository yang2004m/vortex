"""Download, verify, and build a read-only review after actual remote completion."""
from pathlib import Path
import datetime,hashlib,importlib.util,json,math,shutil,sys,tarfile,time
ROOT=Path(__file__).resolve().parent
REMOTE='/root/autodl-tmp/aurora_dual105_inference_20261106'

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8388608),b''):h.update(b)
    return h.hexdigest()

def collect_results(client):
    read=lambda p:json.loads(Path(p).read_text(encoding='utf-8'))
    def write(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8')
    dest=ROOT/'verified_remote'
    if dest.exists():
        if (dest/'collection_receipt.json').exists() and read(dest/'collection_receipt.json')['status']=='PASS':
            print('已经验证并取回：'+str(dest));return dest
        raise RuntimeError('Existing partial collection preserved; inspect it instead of overwriting.')
    with client.open_sftp() as s:
        def remote(n):
            with s.open(REMOTE+'/'+n,'rb') as f:return json.load(f)
        assert remote('manual_coordinator_exit.json')['exit_code']==0
        assert remote('formal_process_exit.json')['exit_code']==0
        assert remote('suite_completion_receipt.json')['status']=='PASS'
        receipt=remote('results_archive_receipt.json');assert receipt['status']=='PASS'
        assert shutil.disk_usage(ROOT).free>=receipt['bytes']*3+2*1024**3,'Insufficient local disk; no files deleted'
        archive=ROOT/'results_compact.tar.gz'
        if not archive.exists():
            part=ROOT/'results_compact.tar.gz.partial';assert not part.exists(),'Partial transfer retained'
            clock=[0]
            def progress(done,total):
                if time.monotonic()-clock[0]>5 or done==total:
                    print(f'下载结果 {done/1024**2:.0f}/{total/1024**2:.0f} MiB ({100*done/total:.1f}%)',flush=True);clock[0]=time.monotonic()
            s.get(REMOTE+'/results_compact.tar.gz',str(part),callback=progress)
            assert part.stat().st_size==receipt['bytes'] and sha(part)==receipt['sha256'],'Archive SHA mismatch'
            part.rename(archive)
        assert archive.stat().st_size==receipt['bytes'] and sha(archive)==receipt['sha256']
        dest.mkdir()
        with tarfile.open(archive,'r:gz') as tf:
            members=tf.getmembers();assert len({m.name for m in members})==len(members)
            for m in members:
                p=dest/m.name
                assert m.isfile() and p.resolve().is_relative_to(dest.resolve()) and not p.exists()
                assert m.name.startswith('results/') or m.name in ['completion_receipt.json','worker_exit.json','input_manifest.json','journal.jsonl']
                p.parent.mkdir(parents=True,exist_ok=True)
                with tf.extractfile(m) as src,p.open('xb') as out:shutil.copyfileobj(src,out)
        for n in ['manual_submission.json','manual_start_request.json','manual_coordinator_exit.json','formal_process_exit.json','suite_completion_receipt.json','results_archive_receipt.json','frozen_policy.json','model_manifest.json','source_bindings.json']:
            s.get(REMOTE+'/'+n,str(dest/Path(n).name))
    complete=read(dest/'completion_receipt.json');assert complete['status']=='PASS' and read(dest/'worker_exit.json')['exit_code']==0
    assert complete['images']==9634 and complete['models']==105 and complete['prediction_rows']==1011570 and complete['new_optimizer_updates']==0
    count=complete['counts'];assert count['formal_head_images_started']==count['formal_head_images_completed']==1011570
    assert count['formal_encoder_images_started']==count['formal_encoder_images_completed']==96340
    for name,digest in complete['files_sha256'].items():assert sha(dest/name)==digest,'Result SHA mismatch '+name
    rows=read(dest/'input_manifest.json');models=read(dest/'model_manifest.json')
    for r in rows:
        r.update(snapshot=r['original_path'],sha256=r['image_sha256'])
        assert sha(r['snapshot'])==r['sha256'],'Local source image changed '+r['key']
    total=0
    for m in models:
        rr=read(dest/'results'/m['job']/'predictions.json');assert len(rr)==len(rows)
        for r,p in zip(rows,rr):
            assert r['key']==p['key'] and r['image_sha256']==p['image_sha256'] and r['width']==p['width'] and r['height']==p['height']
            assert p['predicted_label']==int(p['classification_logit']>=0) and math.isfinite(p['classification_logit'])
            assert len(p['predictions'])<=1
            if p['predictions']:
                b=p['predictions'][0];x1,y1,x2,y2=b['xyxy'];assert 0<=x1<x2<=r['width'] and 0<=y1<y2<=r['height'] and b['score']>=.3
        total+=len(rr)
    assert total==1011570
    event=ROOT.parent/'Event_全模型本地推理_20261106';sys.path.insert(0,str(event))
    spec=importlib.util.spec_from_file_location('event_review_for_dual105',event/'review_server.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    module.build(dest,rows,models,False)
    page=(ROOT/'viewer.html').read_text(encoding='utf-8');(dest/'index.html').write_text(page,encoding='utf-8')
    write(dest/'collection_receipt.json',dict(status='PASS',utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),images=9634,models=105,predictions=total,archive_sha256=receipt['sha256'],new_optimizer_updates=0,new_inference_forwards=0,remote=REMOTE+'/run',historical_BF16_numeric_drift='See smoke_v2/results/<core job>/inference_receipt.json; not claimed bitwise identical to old execution'))
    url=module.launch(dest,no_browser=False);print('对比网页：'+url,flush=True)
    return dest
