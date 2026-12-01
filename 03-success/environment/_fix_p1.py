from pathlib import Path
p = Path(r"D:\success\AuroraAlign-SP\experiments\phase1_baselines.py")
s = p.read_text(encoding="utf-8")
s = s.replace('''                       "final_text_eff_rank": hist[-1]["text_eff_rank"] if hist else 0.0,
                       "final_text_pos_pos": hist[-1]["text_pos_pos_mean"] if hist else 1.0,
                       "final_text_fisher": hist[-1]["text_fisher"] if hist else 0.0}''',
'''                       **(hist[-1] | {} if hist else _frozen_diag(tp, tn))}''')
s = s.replace('''                row = {"config": name, "fold": fold, "seed": seed, "adapter": spec.adapter,''',
'''                diag = ({k: hist[-1][k] for k in ("text_eff_rank", "text_pos_pos_mean", "text_fisher")}
                        if hist else _frozen_diag(tp, tn))
                row = {"config": name, "fold": fold, "seed": seed, "adapter": spec.adapter,''')
s = s.replace('''                       **(hist[-1] | {} if hist else _frozen_diag(tp, tn))}''',
'''                       "final_text_eff_rank": diag["text_eff_rank"],
                       "final_text_pos_pos": diag["text_pos_pos_mean"],
                       "final_text_fisher": diag["text_fisher"]}''')
s = s.replace('''def eval_inner_metrics(data, model, bank, tp, tn, fold, dev):''',
'''def _frozen_diag(tp, tn):
    from sp.pipeline import _text_diag
    d = _text_diag(tp.cpu().numpy(), tn.cpu().numpy())
    return {"text_eff_rank": d["eff_rank"], "text_pos_pos_mean": d["pos_pos_mean"],
            "text_fisher": d["fisher"]}


def eval_inner_metrics(data, model, bank, tp, tn, fold, dev):''')
p.write_text(s, encoding="utf-8")
print("ok")
