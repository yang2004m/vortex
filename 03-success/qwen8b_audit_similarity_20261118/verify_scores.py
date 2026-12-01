import json
from pathlib import Path
import torch
import torch.nn.functional as F
p=Path(__file__).resolve().parent
d=json.loads((p/'results.json').read_text(encoding='utf-8'))
saved=torch.load(p/'text_vectors.pt',map_location='cpu',weights_only=True)
v=F.normalize(saved['vectors'].float(),dim=1);texts=saved['texts']
errors=[]
for r in d['rows']:
    a,b,c=r['vector_indices']
    assert texts[a]==r['generated_text'].strip()
    assert texts[b]==r['reference_description'].strip()
    assert texts[c]==(r['reference_description']+'\n'+r['reference_explanation']).strip()
    errors.append(abs(float(v[a]@v[b])-r['cosine_description']))
    errors.append(abs(float(v[a]@v[c])-r['cosine_description_explanation']))
assert max(errors)<2e-6,max(errors)
result={'pairs_verified':len(d['rows']),'max_score_recalculation_error':max(errors),'vector_dimension':v.shape[1],'unique_texts':len(texts),'all_finite':bool(torch.isfinite(v).all())}
(p/'score_verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print(json.dumps(result))
