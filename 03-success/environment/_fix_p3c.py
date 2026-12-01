from pathlib import Path
p = Path(r"D:\success\AuroraAlign-SP\experiments\phase3_text_grounding.py")
s = p.read_text(encoding="utf-8")
old = '''    save_csv(OUT / "text_conditioned_localization.csv", rows)
    save_csv(OUT / "counterfactual_text_results.csv", cf_rows)'''
new = '''    def _merge(path, new_rows, keys):
        import pandas as _pd
        old = _pd.read_csv(path) if path.exists() else _pd.DataFrame()
        df = _pd.concat([old, _pd.DataFrame(new_rows)], ignore_index=True)
        df = df.drop_duplicates(subset=keys, keep="last")
        save_csv(path, df.to_dict("records"))

    _merge(OUT / "text_conditioned_localization.csv", rows, ["model", "fold", "image_id", "prompt"])
    _merge(OUT / "counterfactual_text_results.csv", cf_rows, ["model", "fold", "image_id"])'''
assert old in s
s = s.replace(old, new, 1)
p.write_text(s, encoding="utf-8")
print("ok")
