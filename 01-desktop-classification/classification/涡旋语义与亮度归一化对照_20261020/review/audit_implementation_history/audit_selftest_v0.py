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
    small=[r for r in rows if r['input_size']==224 and r['seed']==26];assert len(small)==39
    for r in small:
        with a.np.load(r['center_heatmap'],allow_pickle=False) as z:
            pred=a.decode(z['center_logits'],z['wh'],z['offset'],224)
        for p in pred:
            for k in ('x1','x2'):p[k]*=r['width']/224
            for k in ('y1','y2'):p[k]*=r['height']/224
        a.compare_preds(pred,r['predictions_native'])
        m=a.match(pred,r['ground_truth_boxes_native'])
        for k in m:assert m[k]==r[k]
    result=dict(status='PASS',updated_utc=a.utc_now(),audit_source=a.entry(Path(a.__file__)),test_source=a.entry(Path(__file__)),
        cached448_controls_checked=39,cached224_controls_checked=39,pooled_seed26_448=metrics,read_only=True,model_inference_calls=0,optimizer_updates=0,
        scope='Same-author regression of independently written NumPy decode/Hungarian counts against pre-existing cached controls; not independent reviewer.')
    a.immutable(a.ROOT/'review/audit_regression_acceptance.json',result);print(a.json.dumps(result,ensure_ascii=False))
if __name__=='__main__':main()
