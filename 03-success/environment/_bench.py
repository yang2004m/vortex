import sys, time, torch
sys.path.insert(0, r"D:\success\AuroraAlign\src"); sys.path.insert(0, r"D:\success\AuroraAlign\experiments")
print("cuda available:", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
from core import all_cfg
from align_pipeline import DataHub, AlignSpec, train_fold, evaluate_fold
cfg = all_cfg(); hub = DataHub(cfg)
for dev in ["cpu", "cuda"]:
    s = AlignSpec(name="bench", adapter="dual", codes="T0", hard_neg="hard", device=dev)
    t0 = time.perf_counter(); b, info = train_fold(hub, s, 0); t1 = time.perf_counter()
    m = evaluate_fold(hub, b, 0, "test"); t2 = time.perf_counter()
    r05 = m["recall@5_iou0.5"]; fpr = m["fpr"]
    print(f"{dev}: train {t1-t0:.1f}s eval {t2-t1:.1f}s R@5@0.5={r05} FPR={fpr}")
