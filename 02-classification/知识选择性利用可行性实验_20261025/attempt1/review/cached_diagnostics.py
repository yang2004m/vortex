"""Post-run description of saved tensors/predictions only; zero model forwards."""
import csv
import datetime
import hashlib
import json
import pathlib
import statistics

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]


def sha(p):
    h = hashlib.sha256()
    with pathlib.Path(p).open('rb') as f:
        for block in iter(lambda: f.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def read(rel):
    return json.loads((ROOT/rel).read_text(encoding='utf-8-sig'))


def main():
    torch.set_num_threads(2)
    receipt = read('results/text_feature_receipt.json')
    assert sha(ROOT/'results/text_features.pt') == receipt['sha256']
    tensors = torch.load(ROOT/'results/text_features.pt', map_location='cpu', weights_only=False)
    rows, condition_diagnostics = [], []
    for a, va in tensors.items():
        for b, vb in tensors.items():
            if a == 'none' or b == 'none':
                continue
            va, vb = va.double(), vb.double()
            rows.append(dict(condition_a=a, condition_b=b, cosine=float(torch.dot(va,vb)/(va.norm()*vb.norm()))))
    with (ROOT/'review/text_embedding_cosines.csv').open('x', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    for method in ('M0_visual', 'M1_fusion', 'M2_selective'):
        data = read(f'results/head_predictions/full_{method}.json')['conditions']
        reference = {r['id']:r for r in data['related']['records']}
        for condition, obj in data.items():
            gates = [r['mean_gate'] for r in obj['records'] if r['mean_gate'] is not None]
            condition_diagnostics.append(dict(method=method, condition=condition,
                images_with_changed_boxes_vs_related=sum(r['boxes'] != reference[r['id']]['boxes'] for r in obj['records']),
                gate_mean_of_per_image_means=statistics.mean(gates),
                gate_is_used_by_this_method=(method == 'M2_selective')))
    with (ROOT/'review/condition_diagnostics.csv').open('x', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(condition_diagnostics[0]));w.writeheader();w.writerows(condition_diagnostics)
    events = [json.loads(line) for line in (ROOT/'results/events.jsonl').read_text(encoding='utf-8').splitlines()]
    loss = []
    for method in ('M0_visual', 'M1_fusion', 'M2_selective'):
        done = [e for e in events if e['kind'] == 'update_complete' and e.get('method') == method]
        assert len(done) == 400
        loss.append(dict(method=method, updates=len(done), first_50_mean_loss=statistics.mean(e['loss'] for e in done[:50]),
                         final_50_mean_loss=statistics.mean(e['loss'] for e in done[-50:]),
                         scope='training objective; M2 includes consistency/margin and is not numerically comparable to M0/M1'))
    with (ROOT/'review/head_training_loss_summary.csv').open('x', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(loss[0]));w.writeheader();w.writerows(loss)
    obj = dict(state='PASS', time=datetime.datetime.now(datetime.timezone.utc).isoformat(),
               source_sha256=sha(__file__), inputs={p:sha(ROOT/p) for p in ['results/text_features.pt','results/text_feature_receipt.json','results/head_predictions/full_M0_visual.json','results/head_predictions/full_M1_fusion.json','results/head_predictions/full_M2_selective.json','results/events.jsonl']},
               model_forwards=0, optimizer_updates=0, generations=0,
               text_embedding_cosines=rows, condition_diagnostics=condition_diagnostics, training_loss_summary=loss,
               caution='Post-hoc descriptive diagnostics, not a new confirmatory endpoint or a reason to select a new prompt/seed.')
    with (ROOT/'review/cached_diagnostics.json').open('x', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps(dict(state='PASS', related_pairs=[r for r in rows if r['condition_a']=='related'], training_loss=loss)))


if __name__ == '__main__':
    main()
