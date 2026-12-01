"""CPU-only post-run integrity audit and complete synthetic-test comparison gallery."""
from pathlib import Path
import sys,json,csv,hashlib,math,time
RUN=Path(__file__).resolve().parents[1];ROOT=RUN.parents[1]
sys.path.insert(0,str(ROOT))
from common import read,write,sha,utc
from metrics import evaluate
def canonical_ids(records):
    h=hashlib.sha256()
    for r in records:h.update(json.dumps(r['row_ids'],separators=(',',':')).encode())
    return h.hexdigest()
def gallery(manifest,predictions,summaries):
    rows=[r for r in manifest['rows'] if r['split']=='test']
    byarm={a:{r['id']:r for r in records} for a,records in predictions.items()}
    cards=[]
    for row in rows:
        figures=[]
        for arm in ['mobilenet','qwen']:
            r=byarm[arm][row['id']];threshold=summaries[arm]['test']['score_threshold']
            boxes=[(b,'#61ffac') for b in r['ground_truth']]+[(p['xyxy'],'#ffaf50') for p in r['predictions'] if p['score']>=threshold]
            svg=''.join(f'<rect x="{b[0]}" y="{b[1]}" width="{b[2]-b[0]}" height="{b[3]-b[1]}" stroke="{color}"/>' for b,color in boxes)
            score=r['predictions'][0]['score'];shown=score>=threshold
            figures.append(f'<figure><div class="im"><img loading="lazy" src="dataset/{row["image"]}"><svg viewBox="0 0 440 440">{svg}</svg></div><figcaption>{arm} · {"输出1框" if shown else "无框"} · score={score:.4f} · 阈值{threshold}</figcaption></figure>')
        cards.append(f'<article><h2>{row["id"]} · {row["brightness"]} · {"有指定折返" if row["present"] else "移除指定折返"}</h2><div class="pair">'+''.join(figures)+'</div></article>')
    page='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><style>body{background:#111820;color:#eef3fa;font:16px system-ui;max-width:1200px;margin:25px auto;padding:15px}article{margin:22px 0;padding:16px;background:#1d2a38}.pair{display:flex;flex-wrap:wrap;gap:12px}figure{margin:0;flex:1;min-width:220px;max-width:440px}.im{position:relative}img{width:100%;display:block}svg{position:absolute;inset:0;width:100%;height:100%;pointer-events:none}rect{fill:none;stroke-width:3}figcaption{padding:9px}h2{font-size:17px}a{color:#9df}</style><h1>全部384张合成留出图预测对照</h1><p>绿色为程序指定局部范围，橙色为各自合成验证阈值后的输出。所有图均列入，包含空输出和无目标对照。这里的指定框不等于真实极光物理真值。</p><a href="结果总览.html">返回结果表</a>'+''.join(cards)+'</html>'
    (RUN/'合成测试全量预测.html').write_text(page,encoding='utf-8')
def main():
    import torch
    assert read(RUN/'training_process_exit.json')['exit_code']==1
    assert read(RUN/'real_preview_process_exit.json')['exit_code']==1
    assert read(RUN/'real_preview_repair_process_exit.json')['exit_code']==0
    assert (RUN/'completion_receipt.json').is_file()
    manifest=read(RUN/'dataset/manifest.json');testids={r['id'] for r in manifest['rows'] if r['split']=='test'}
    summaries={a:read(RUN/a/'summary.json') for a in ['mobilenet','qwen']}
    schedules={a:[json.loads(s) for s in (RUN/a/'sampling_schedule.jsonl').read_text(encoding='utf-8').splitlines()] for a in summaries}
    assert [r['row_ids'] for r in schedules['mobilenet']]==[r['row_ids'] for r in schedules['qwen']]
    predictions={};results={}
    for arm,s in summaries.items():
        assert read(RUN/f'{arm}_process_exit.json')['exit_code']==0
        assert s['updates']==len(schedules[arm])==900
        assert canonical_ids(schedules[arm])==s['sample_order_sha256']
        with (RUN/arm/'training_history.csv').open(encoding='utf-8') as f:history=list(csv.DictReader(f))
        assert [int(r['update']) for r in history]==list(range(1,901))
        assert read(RUN/arm/'feature_receipt.json')['forward_images']==2304
        assert len(list((RUN/arm/'features').glob('*.npy')))==2304
        latest=torch.load(RUN/arm/'latest.pt',map_location='cpu',weights_only=False)
        assert latest['state']['updates']==900 and latest['manifest_sha256']==sha(RUN/'dataset/manifest.json')
        assert latest['optimizer']['state'] and 'cuda_rng' in latest and 'sampler_rng' in latest
        assert {int(v['step'].item()) for v in latest['optimizer']['state'].values()}=={900}
        del latest
        best=torch.load(RUN/arm/'best.pt',map_location='cpu',weights_only=False)
        assert sha(RUN/arm/'best.pt')==s['checkpoint_sha256']
        selected_update=best['state']['updates'];assert selected_update<=900
        assert best['state']['threshold']==s['test']['score_threshold']
        del best
        predictions[arm]=read(RUN/arm/'test_predictions.json');assert {r['id'] for r in predictions[arm]}==testids
        actual=evaluate(predictions[arm],s['test']['score_threshold'],.5)
        for k in ['tp','fp','fn','f1','precision','recall']:assert actual[k]==s['test'][k]
        real=read(RUN/'real_preview'/f'receipt_{arm}.json')
        assert real['encoder_forward_images']==real['head_forward_images']==20 and real['new_optimization']==0
        assert real['checkpoint_sha256']==s['checkpoint_sha256']
        results[arm]={'updates':900,'training_head_forward_images':900*16,'validation_head_forward_images':18*384,'test_head_forward_images':384,
            'frozen_synthetic_encoder_forwards':2304,'real_encoder_forwards':20,'real_head_forwards':20,
            'best_update':selected_update,'threshold':s['test']['score_threshold'],'test':actual}
    assert summaries['mobilenet']['shared_initial_head_sha256']==summaries['qwen']['shared_initial_head_sha256']
    gallery(manifest,predictions,summaries)
    size=sum(p.stat().st_size for p in RUN.rglob('*') if p.is_file());assert size<8*1024**3
    elapsed=time.time()-read(RUN/'run_receipt.json')['started_unix'];assert elapsed<4*3600
    receipt={'utc':utc(),'status':'PASS','scope':'same-author local technical integrity audit, not independent semantic or accuracy acceptance',
        'arms':results,'sample_schedule_same':True,'shared_initial_head_same':True,'both_training_workers_exit_zero':True,
        'original_orchestrator_and_initial_readout_exit_one_preserved':True,'standalone_readout_repair_exit_zero':True,
        'real_localization_f1_computed':False,'new_optimization_in_this_audit':0,'new_forward_in_this_audit':0,
        'run_output_bytes':size,'elapsed_from_original_dataset_anchor_seconds':elapsed,
        'all_test_images_gallery_count':len(testids),'report_sha256':sha(RUN/'结果说明.md')}
    write(RUN/'integrity_audit.json',receipt)
    print(json.dumps(receipt,ensure_ascii=False))
if __name__=='__main__':main()
