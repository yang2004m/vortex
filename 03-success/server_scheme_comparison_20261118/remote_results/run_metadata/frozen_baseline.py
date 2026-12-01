import json,sys
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parent;W=R/'workspace/predict_boxes_all_schemes';sys.path.insert(0,str(W/'code'))
import common_io as C
from run_geoa_aurora import sem_scores
idx,emb=C.load_candidates();scores=sem_scores(emb);windows=C.ImageWindows(idx);preds={}
for iid in C.load_images('A').image_id.astype(str):
    ix=windows.rows(iid);preds[iid]=C.topk_boxes(windows.boxes(iid),scores[ix])
C.write_predictions('Frozen-Qwen3VL-2B','A',preds,fold_of=C.folds(),seed=0,path=W/'preds/Frozen-Qwen3VL-2B_A.csv')
(W/'results/frozen_baseline.json').write_text(json.dumps(C.localisation_metrics(preds,C.gt_boxes()),indent=2),encoding='utf-8')
print('FROZEN_DONE',flush=True)
