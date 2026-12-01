"""Score every split with the SAME outer-fold D8 checkpoint (never pooled OOF)."""
import hashlib
import os
import json
import numpy as np
import pandas as pd
import torch
from models.adapters import ClassPrototypeModel
from hvrg_utils.common import P
from hvrg_utils.protocol import PROTOCOL, digest


def fold_scores(candidates, fold, seed=None):
    seed=int(os.environ.get('HVRG_SEED','0') if seed is None else seed)
    p=P();checkpoint=p['cdg_checkpoints']/f'fold{int(fold)}_seed{seed}.pt'
    sha=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    signature=digest(dict(protocol=PROTOCOL,checkpoint_sha256=sha,
        embedding_sha256=hashlib.sha256(memoryview(candidates.emb)).hexdigest(),
        candidates=hashlib.sha256(pd.util.hash_pandas_object(candidates.idx,index=False).values.tobytes()).hexdigest()))
    cache=p['out_results']/'d8_scores'/f'fold{fold}_seed{seed}_{signature[:16]}.npz'
    if cache.exists():
        z=np.load(cache,allow_pickle=False);scores=z['scores']
        if str(z['signature'])!=signature or scores.shape!=(len(candidates.idx),) or not np.isfinite(scores).all():
            raise ValueError('Invalid D8 score cache')
        return scores
    state=torch.load(checkpoint,map_location='cpu',weights_only=True)
    hidden,dim=state['image.fc1.weight'].shape
    model=ClassPrototypeModel(dim=dim,hidden=hidden).eval()
    model.load_state_dict(state,strict=True)
    parts=[]
    with torch.inference_mode():
        for start in range(0,len(candidates.emb),2048):
            h,pos,neg=model(torch.from_numpy(candidates.emb[start:start+2048]))
            parts.append((h@pos-h@neg).numpy())
    scores=np.concatenate(parts)
    if not np.isfinite(scores).all():raise ValueError('Nonfinite D8 scores')
    cache.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(cache,scores=scores,signature=signature)
    cache.with_suffix('.json').write_text(json.dumps(dict(protocol=PROTOCOL,fold=int(fold),seed=seed,
        checkpoint=str(checkpoint),checkpoint_sha256=sha,
        scope='same checkpoint for outer train/inner validation/test; no pooled OOF scores'),indent=2))
    return scores
