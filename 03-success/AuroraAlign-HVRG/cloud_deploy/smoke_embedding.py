"""Verify the real frozen encoder and compatibility with the audited text cache."""
import os,sys,time
from pathlib import Path
import numpy as np
import pandas as pd
PROJECT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(PROJECT/'src'))
os.environ.setdefault('HVRG_RUN_DIR',str(PROJECT/'runs/corrected_v2_seed0'))
from hvrg_utils.common import P,save_json
from models.embedding_wrapper import EmbeddingWrapper

def main():
 p=P();texts=pd.read_csv(p['out_manifests']/'text_manifest.csv');index=pd.read_csv(p['out_emb']/'text_emb_index.csv')
 if list(texts.text_id)!=list(index.text_id):raise ValueError('Text IDs not aligned')
 start=time.perf_counter();wrapper=EmbeddingWrapper.get();vectors=wrapper.encode_texts(texts.description.tolist())
 old=np.load(p['out_emb']/'text_emb.npy');old=old/np.linalg.norm(old,axis=1,keepdims=True)
 if old.shape!=vectors.shape:raise ValueError('Text cache dimensions differ')
 similarity=np.sum(old*vectors,axis=1)
 result=dict(status='passed' if float(similarity.mean())>=.98 else 'failed_cache_comparison',texts=len(texts),dimension=int(vectors.shape[1]),mean_cosine_to_original=float(similarity.mean()),min_cosine_to_original=float(similarity.min()),mean_norm=float(np.linalg.norm(vectors,axis=1).mean()),seconds=time.perf_counter()-start,encoder=wrapper.describe())
 directory=p['out_results'].parent/'preflight';directory.mkdir(parents=True,exist_ok=True)
 save_json(directory/'embedding_status.json',result);np.save(directory/'cloud_science_text_embeddings.npy',vectors)
 print(result,flush=True)
 if result['status']!='passed':raise SystemExit(2)

if __name__=='__main__':main()
