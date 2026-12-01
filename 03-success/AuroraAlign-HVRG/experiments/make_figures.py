"""Figures use only corrected observed tables, with explicit macro/micro labels."""
import sys
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from hvrg_utils.common import P,ensure_dirs

def main():
 p=ensure_dirs();path=p['out_results']/'phase6/reranking_micro.csv'
 if not path.exists():raise SystemExit('Corrected reranking not executed; no performance figure generated')
 frame=pd.read_csv(path)
 fig,axes=plt.subplots(1,2,figsize=(12,4))
 for setting,ax in zip(['A','B'],axes):
  sub=frame[frame.setting==setting];ax.bar(sub.method,sub['recall@5_iou0.5']);ax.set_ylim(0,1);ax.set_title(f'Setting {setting}: image-level micro recall');ax.set_ylabel('Recall@5, IoU >= 0.5')
 fig.tight_layout();fig.savefig(p['out_figures']/'corrected_frozen_reranking.png',dpi=180);plt.close(fig)
if __name__=='__main__':main()
