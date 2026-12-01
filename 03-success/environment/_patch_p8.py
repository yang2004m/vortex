from pathlib import Path
p = Path(r"D:\success\AuroraAlign\experiments\phase8_ablation.py")
s = p.read_text(encoding="utf-8")
s = s.replace('''            for stage in ("before", "after"):
                for c in ["mean_best_iou@5", "recall@5_iou0.5", "recall@5_iou0.75"]:
                    col = f"{c}_{stage}"
                    if col in sub.columns:
                        rec[f"test_{c}_{stage}_mean"] = round(float(sub[col].mean()), 4)
                        rec[f"test_{c}_{stage}_std"] = round(float(sub[col].std()), 4)
            rows.append(rec)''','''            for stage in ("before", "after"):
                for c in ["mean_best_iou@5", "recall@5_iou0.5", "recall@5_iou0.75"]:
                    col = f"{c}_{stage}"
                    if col in sub.columns:
                        rec[f"test_{c}_{stage}_mean"] = round(float(sub[col].mean()), 4)
                        rec[f"test_{c}_{stage}_std"] = round(float(sub[col].std()), 4)
                        if stage == "after":   # main table shows the refined performance
                            rec[f"test_{c}_mean"] = round(float(sub[col].mean()), 4)
                            rec[f"test_{c}_std"] = round(float(sub[col].std()), 4)
            rec["note"] = "post-refinement (B4/B5 are refinement variants, FPR not applicable)"
            rec["test_fpr_mean"] = float("nan")
            rows.append(rec)''')
p.write_text(s, encoding="utf-8")
print("ok")
