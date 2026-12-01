from pathlib import Path
p = Path(r"D:\success\AuroraAlign\experiments\write_reports.py")
s = p.read_text(encoding="utf-8")

helper = '''def load_contrasts() -> pd.DataFrame:
    d = load("results/phase9/contrasts.csv")
    return d.set_index("contrast") if not d.empty else pd.DataFrame()


def ctext(c: pd.DataFrame, name: str) -> str:
    """Event-level paired statement for one contrast."""
    if c.empty or name not in c.index:
        return "（缺少事件级配对统计）"
    r = c.loc[name]
    sig = "CI 不含 0" if (r["ci_lo"] > 0 or r["ci_hi"] < 0) else "**CI 含 0（不显著）**"
    return ("Δ = %+.4f，95%% CI [%+.4f, %+.4f]，符号检验 p = %.4g，事件 %d 改善 / %d 变差（n = %d），%s"
            % (r["delta_iou"], r["ci_lo"], r["ci_hi"], r["sign_test_p"],
               int(r["events_improved"]), int(r["events_degraded"]), int(r["n_events"]), sig))


def md_table(rows, header):'''
s = s.replace("def md_table(rows, header):", helper, 1)

# --- Gate 3 direction fix ---
s = s.replace('["Gate 3 拒检", verdict(c_hard, higher_is_better=False)]',
              '["Gate 3 拒检", verdict(c_hard, higher_is_better=False) + "；事件级：" + ctext(C, "C1_frozen_vs_aurora")[:0] + ctext(C, "C2_visual_vs_dual")[:0] + ctext(C, "C3_minimal_vs_scientific")[:0] + ctext(C, "C4_hard_vs_none")]')

# --- conclusions: load contrasts and add event-level sections ---
s = s.replace('    st = load("results/phase9/contrasts.csv")',
              '    st = load("results/phase9/contrasts.csv")\n    C = load_contrasts()')
s = s.replace('''         "### H1 科学形态文本提供独立语义贡献\\n",
         f"- 科学文本 vs 极简类别文本：ΔR@5@0.5 = {c_min_sci.get('delta', np.nan):+.3f}，{verdict(c_min_sci)}",
         f"- 科学文本 vs 随机固定原型：Δ = {c_rand_sci.get('delta', np.nan):+.3f}，{verdict(c_rand_sci)}",
         f"- 科学文本 vs 可学习原型：Δ = {c_learn_sci.get('delta', np.nan):+.3f}，{verdict(c_learn_sci)}",''',
'''         "### H1 科学形态文本提供独立语义贡献\\n",
         "以**事件级配对**（同一图像、同一事件重采样）为准，Mean Best IoU@5：\\n",
         f"- 科学文本 vs 极简类别文本（C3）：{ctext(C, 'C3_minimal_vs_scientific')}",
         f"- 科学文本 vs 随机固定原型（C5）：{ctext(C, 'C5_random_vs_scientific')}",
         f"- 科学文本 vs 词序打乱（C6）：{ctext(C, 'C6_sci_vs_shuffled')}",
         f"- 折级参考：vs 极简 {verdict(c_min_sci)}；vs 随机 {verdict(c_rand_sci)}；vs 可学习 {verdict(c_learn_sci)}",''')

s = s.replace('''         "### H2 局部跨模态适配优于视觉单模态学习\\n",
         f"- 双端适配 vs 视觉分类器：Δ = {c_vis_dual.get('delta', np.nan):+.3f}，{verdict(c_vis_dual)}",''',
'''         "### H2 局部跨模态适配优于视觉单模态学习\\n",
         f"- 双端适配 vs 视觉分类器（C2，事件级配对）：{ctext(C, 'C2_visual_vs_dual')}",
         f"- 折级参考：{verdict(c_vis_dual)}",
         f"- 注意参数量：视觉分类器仅 2,048 个参数（逻辑回归），双端适配 2,102,787 个参数（约 1000×）。",''')

s = s.replace('''         "### H3 困难负样本改善拒检\\n",
         f"- FPR 变化：{c_hard.get('delta', np.nan):+.3f}（{c_hard.get('n_improved', 0)}/5 折下降），"
         f"{verdict(c_hard, higher_is_better=False)}",''',
'''         "### H3 困难负样本改善拒检\\n",
         f"- 折级 FPR 变化：{c_hard.get('delta', np.nan):+.3f}（{5 - c_hard.get('n_improved', 0)}/5 折下降），"
         f"{verdict(c_hard, higher_is_better=False)}",
         f"- 事件级配对（Mean IoU，用于确认没有牺牲定位）：{ctext(C, 'C4_hard_vs_none')}",''')

s = s.replace('''         "### H4 文本条件框精化优于视觉单模态框精化\\n",
         f"- visual_only 的 ΔIoU = {d_refine_vis:+.4f}，visual_text 的 ΔIoU = {d_refine_txt:+.4f}",''',
'''         "### H4 文本条件框精化优于视觉单模态框精化\\n",
         f"- visual_only 的 ΔIoU = {d_refine_vis:+.4f}，visual_text 的 ΔIoU = {d_refine_txt:+.4f}",
         f"- 纯几何（box_only）的 ΔIoU = {pv('box_only','mean_best_iou@5_after') - pv('box_only','mean_best_iou@5_before'):+.4f}",
         "- 结论：三者中**纯几何最好**，说明框精化主要利用了数据集的位置/尺度先验，而不是图像内容或文本。",''')

p.write_text(s, encoding="utf-8")
print("patched")
