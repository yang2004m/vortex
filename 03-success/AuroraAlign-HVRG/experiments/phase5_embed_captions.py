"""Encode schema-valid v2 captions and all 112 source texts with identical settings."""
import json,sys,time
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from hvrg_utils.common import P,ensure_dirs,save_json
from hvrg_utils.protocol import PROTOCOL,require_caption_table,digest
from models.embedding_wrapper import EmbeddingWrapper
GENERIC='A luminous auroral structure is visible in the cropped region; its local outline and continuity should be assessed from the image, with uncertainty retained where the boundary is poorly resolved.'

def main():
 p=ensure_dirs();start=time.perf_counter()
 G=pd.read_csv(p['out_global']/'global_captions.csv');W=pd.read_csv(p['out_patch']/'patch_captions.csv')
 require_caption_table(G,'global_description');require_caption_table(W,'local_description')
 for kind in ['global','patch']:
  directory=p['out_global'] if kind=='global' else p['out_patch']
  if not json.loads((directory/'completion.json').read_text())['complete']:raise ValueError('Partial generation cannot enter formal embedding stage')
 w=EmbeddingWrapper.get();meta=dict(protocol=PROTOCOL,encoder=w.describe(),global_caption_sha256=digest(G.to_dict('records')),patch_caption_sha256=digest(W.to_dict('records')))
 eg=w.encode_texts(G.global_description.tolist());np.savez_compressed(p['out_caption_emb']/'global_emb.npz',ids=G.image_id.astype(str).to_numpy(dtype=str),emb=eg)
 for cond in ['L','C','H','H9']:
  sub=W[W.condition==cond]
  if sub.empty:raise ValueError('Missing condition '+cond)
  e=w.encode_texts(sub.local_description.tolist())
  np.savez_compressed(p['out_caption_emb']/f'patch_{cond}_emb.npz',keys=sub.key.astype(str).to_numpy(dtype=str),image_id=sub.image_id.astype(str).to_numpy(dtype=str),proposal_id=sub.proposal_id.astype(str).to_numpy(dtype=str),evaluation_fold=sub.evaluation_fold.to_numpy(dtype=int),emb=e)
  meta[cond]=dict(n=len(sub),dim=int(e.shape[1]),norm_mean=float(np.linalg.norm(e,axis=1).mean()))
 tm=pd.read_csv(p['out_manifests']/'text_manifest.csv')
 # Inspect the real manifest field instead of substituting text IDs.
 column=next((c for c in ['description','text','visual_description'] if c in tm),None)
 if column is None:raise ValueError('No scientific text content in manifest')
 text=w.encode_texts(tm[column].tolist());generic=w.encode_texts([GENERIC])[0]
 np.savez_compressed(p['out_caption_emb']/'science_emb.npz',ids=tm.text_id.astype(str).to_numpy(dtype=str),emb=text,generic=generic)
 meta['science']=dict(n=len(tm),dim=int(text.shape[1]),text_ids=tm.text_id.tolist(),sha256=digest(tm.to_dict('records')))
 meta['generic_description']=GENERIC;meta['total_seconds']=time.perf_counter()-start
 save_json(p['out_caption_emb']/'meta.json',meta);print('EMBED_V2_OK')
if __name__=='__main__':main()
