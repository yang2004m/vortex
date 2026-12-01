"""Read only existing control caches; no training, model inference, or label changes."""
import sys
from pathlib import Path
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).absolute().parent))
import audit_phase as a

def main():
    a.torch.set_num_threads(4)
    source=a.read(a.ROOT/'data/control_references.json')['oof_records'];a.verify(source)
    rows=a.read(source['path'])['records']
    large=[r for r in rows if r['arm']=='geometry_replay448' and r['seed']==26];assert len(large)==39
    counts=[a.decode_record(r) for r in large];metrics=a.pool(counts)
    assert (metrics['tp'],metrics['fp'],metrics['fn'])==(32,9,13)
    # Legacy224cache omitted wh/offset. Use explicit CPU map fixtures, not invented caches.
    rng=a.np.random.default_rng(24811)
    for step in range(5):
        logits=rng.normal(-1,2,(1,1,56,56)).astype(a.np.float32)
        wh=rng.uniform(2,180,(1,2,56,56)).astype(a.np.float32)
        offset=rng.uniform(0,1,(1,2,56,56)).astype(a.np.float32)
        maps=dict(center_logits=a.torch.from_numpy(logits),wh=a.torch.from_numpy(wh),offset=a.torch.from_numpy(offset))
        expected=a.detector.decode(maps,224,score_threshold=.3,nms_iou=.3,topk=10)[0]
        pred=a.decode(logits[0],wh[0],offset[0],224)
        a.compare_preds(pred,expected)
    result=dict(status='PASS',updated_utc=a.utc_now(),audit_source=a.entry(Path(a.__file__)),test_source=a.entry(Path(__file__)),
        cached448_controls_checked=39,cached224_controls_checked=0,CPU224map_fixtures_checked=5,legacy224cache_lacks_wh_offset=True,
        pooled_seed26_448=metrics,read_only=True,model_inference_calls=0,optimizer_updates=0,
        scope='Same-author regression of independently written NumPy decode/Hungarian counts against pre-existing cached controls; not independent reviewer.')
    a.immutable(a.ROOT/'review/audit_regression_acceptance.json',result);print(a.json.dumps(result,ensure_ascii=False))
if __name__=='__main__':main()
