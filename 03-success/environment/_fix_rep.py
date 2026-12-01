from pathlib import Path
p = Path(r"D:\success\AuroraAlign-SP\experiments\write_reports.py")
s = p.read_text(encoding="utf-8")
s = s.replace('L += [tbl([[r.stage, r.model, r.text_id, f(r["r@1"]), f(r["r@5"]), f(r["r@10"]), f(r.mrr), f(r.auc)]\n                   for _, r in p6.iterrows()],\n                  ["方向", "模型", "对象", "R@1", "R@5", "R@10", "MRR", "AUC"]), ""]',
              'L += [tbl([[r.stage, r.model, f(r["r@1"]), f(r["r@5"]), f(r["r@10"]), f(r.mrr), f(r.auc)]\n                   for _, r in p6.iterrows()],\n                  ["方向", "模型", "R@1", "R@5", "R@10", "MRR", "AUC"]), ""]')
p.write_text(s, encoding="utf-8")
q = Path(r"D:\success\AuroraAlign-SP\experiments\make_figures.py")
t = q.read_text(encoding="utf-8")
t = t.replace('ann = pd.read_csv(Path(aurora_cfg()["paths"]["base_annotations"]) / "annotated_images.csv")',
              'ann = pd.read_csv(Path(aurora_cfg()["data"]["paths"]["base_annotations"]) / "annotated_images.csv")')
t = t.replace('axes[1].bar(r2t["model"] + "|" + r2t["text_id"].astype(str), r2t["r@1"], color="#55a868")',
              'axes[1].bar(r2t["model"], r2t["r@1"], color="#55a868")')
q.write_text(t, encoding="utf-8")
print("ok")
