import collections,json,sys,time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

ROOT=Path(__file__).resolve().parent
def main():
    torch.set_num_threads(12)
    manifest=json.loads((ROOT/'manifest.json').read_text(encoding='utf-8'))
    generated={r['id']:r for line in (ROOT/'generated.jsonl').read_text(encoding='utf-8').splitlines() if line.strip() for r in [json.loads(line)]}
    jobs=manifest['jobs'];assert len(jobs)==2320
    assert all(j['id'] in generated and generated[j['id']]['status']=='ok' for j in jobs)
    texts=[];index={}
    def idx(t):
        t=t.strip()
        if t not in index:index[t]=len(texts);texts.append(t)
        return index[t]
    for j in jobs:
        j['generated_text']=generated[j['id']]['text'];j['generation']=generated[j['id']]
        j['vector_indices']=[idx(j['generated_text']),idx(j['reference_description']),idx(j['reference_description']+'\n'+j['reference_explanation'])]
    cache=ROOT/'text_vectors.pt'
    if cache.exists():
        saved=torch.load(cache,map_location='cpu',weights_only=True);assert saved['texts']==texts;vectors=saved['vectors']
    else:
        sys.path.insert(0,'/root/autodl-tmp/qwen/models/Qwen3-VL-Embedding-2B')
        from scripts.qwen3_vl_embedding import Qwen3VLEmbedder
        model=Qwen3VLEmbedder(model_name_or_path='/root/autodl-tmp/qwen/models/Qwen3-VL-Embedding-2B',torch_dtype=torch.bfloat16,attn_implementation='sdpa',max_length=8192)
        vectors=[]
        with torch.inference_mode():
            for start in range(0,len(texts),32):
                batch=texts[start:start+32]
                v=model.process([{'text':t} for t in batch]).float().cpu()
                assert torch.isfinite(v).all();vectors.append(v)
                print('EMBED',min(start+32,len(texts)),len(texts),flush=True)
        vectors=F.normalize(torch.cat(vectors),dim=1)
        torch.save({'texts':texts,'vectors':vectors},cache)
    vectors=F.normalize(vectors.float(),dim=1).numpy()
    rng=np.random.default_rng(42)
    groups=collections.defaultdict(list)
    for i,j in enumerate(jobs):groups[(j['kind'],j['split'],j['group'])].append(i)
    for key,ids in groups.items():
        gi=np.array([jobs[i]['vector_indices'][0] for i in ids]);ri=np.array([jobs[i]['vector_indices'][1] for i in ids]);ci=np.array([jobs[i]['vector_indices'][2] for i in ids])
        matrix=vectors[gi]@vectors[ri].T
        combined=np.sum(vectors[gi]*vectors[ci],axis=1)
        for row,i in enumerate(ids):
            j=jobs[i];matched=float(matrix[row,row])
            candidates=[k for k,ix in enumerate(ids) if jobs[ix]['image_key']!=j['image_key'] and jobs[ix]['source_sha256']!=j['source_sha256']]
            chosen=rng.choice(candidates,size=min(20,len(candidates)),replace=False)
            negatives=matrix[row,chosen]
            same_image=[k for k,ix in enumerate(ids) if jobs[ix]['image_key']==j['image_key'] and ix!=i]
            j.update(cosine_description=matched,cosine_description_explanation=float(combined[row]),mismatched_mean=float(negatives.mean()),matched_minus_mismatched=float(matched-negatives.mean()),matched_beats_mismatched_fraction=float((matched>negatives).mean()),mismatched_samples=len(chosen),retrieval_rank_optimistic=int(1+np.count_nonzero(matrix[row]>matched+1e-6)),retrieval_candidates=len(ids),same_image_other_patch_mean=float(matrix[row,same_image].mean()) if same_image else None)
        np.savez_compressed(ROOT/('similarity_matrix_'+'_'.join(key)+'.npz'),matrix=matrix,ids=np.array([jobs[i]['id'] for i in ids]))
    def stats(rows):
        a=np.array([j['cosine_description'] for j in rows]);b=np.array([j['cosine_description_explanation'] for j in rows]);neg=np.array([j['mismatched_mean'] for j in rows]);r=np.array([j['retrieval_rank_optimistic'] for j in rows])
        same=[j for j in rows if j['same_image_other_patch_mean'] is not None]
        return {'n':len(rows),'description_mean':float(a.mean()),'description_median':float(np.median(a)),'description_p10':float(np.quantile(a,.1)),'description_p90':float(np.quantile(a,.9)),'description_explanation_mean':float(b.mean()),'mismatched_mean':float(neg.mean()),'matched_minus_mismatched_mean':float((a-neg).mean()),'pairwise_win_fraction':float(np.mean([j['matched_beats_mismatched_fraction'] for j in rows])),'retrieval_top1_tie_optimistic':float((r<=1).mean()),'retrieval_top5_tie_optimistic':float((r<=5).mean()),'unique_generated_texts':len(set(j['generated_text'] for j in rows)),'same_image_comparison_n':len(same),'matched_minus_same_image_wrong_patch':float(np.mean([j['cosine_description']-j['same_image_other_patch_mean'] for j in same])) if same else None}
    summary={'total':len(jobs),'groups':{},'metrics_note':'Text-text cosine using the same official VL-Embedding-2B encoder and instruction for generated and reference texts. Exact float32 L2 normalization before scoring. Mismatch baseline: up to 20 other-image references in the same kind/split/001-or-002 group, seed 42. Retrieval ranks give equal-score ties the best rank; duplicate reference descriptions are not discriminable. Similarity is not factual accuracy. Full-image reference concatenates regional descriptions and is not a full-image ground truth caption.','embedding_model':'Qwen3-VL-Embedding-2B','embedding_instruction':"Represent the user's input.",'generation_model':'Qwen3-VL-8B-Instruct','generation_status_counts':dict(collections.Counter(j['generation']['status'] for j in jobs))}
    for kind in ['full','patch']:
        summary['groups'][kind]=stats([j for j in jobs if j['kind']==kind])
        for split in ['train','val']:summary['groups'][split+'_'+kind]=stats([j for j in jobs if j['kind']==kind and j['split']==split])
    (ROOT/'results.json').write_text(json.dumps({'summary':summary,'rows':jobs},ensure_ascii=False,indent=2),encoding='utf-8')
    (ROOT/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)
    (ROOT/'comparison.done').touch()
if __name__=='__main__':main()
