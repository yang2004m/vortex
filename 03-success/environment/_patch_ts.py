from pathlib import Path
p = Path(r"D:\success\AuroraAlign\experiments\write_reports.py")
s = p.read_text(encoding="utf-8")

# 1) append a text–text similarity section to the SSCB report
old_tail = '''    L += lines
    (REP / "Scientific_Text_Contribution.md").write_text("\\n".join(L), encoding="utf-8")'''
new_tail = '''    L += lines
    L += text_similarity_section()
    (REP / "Scientific_Text_Contribution.md").write_text("\\n".join(L), encoding="utf-8")


def text_similarity_section() -> list:
    """Text–text similarity structure: is the bank really a set of distinct directions?"""
    b = load("results/phase1b/text_similarity_banks.csv")
    x = load("results/phase1b/text_similarity_crossbank.csv")
    pt = load("results/phase1b/text_per_text.csv")
    if b.empty:
        return []
    L = ["", "## 7. 文本—文本相似度：文本库到底是不是“多个方向”？\\n",
         "这一节检验的是**文本之间**的相似度（不是图像—文本），它决定了上文所有文本条件实验的解释上限。",
         "对每个文本库计算 12+12 条描述两两余弦：\\n",
         md_table([[r.bank, f"{r.pos_pos_cos:.3f}", f"{r.neg_neg_cos:.3f}", f"{r.pos_neg_cos:.3f}",
                    f"{r.within_minus_between:.3f}", f"{r.centroid_cos_pos_neg:.3f}",
                    f"{r.most_redundant_pair_cos:.3f}", f"{r.effective_rank:.1f}",
                    f"{r.first_pc_var:.3f}", f"{r.text_only_loo_acc:.3f}"] for _, r in b.iterrows()],
                  ["文本库", "正-正", "负-负", "正-负", "类内−类间", "正负质心余弦",
                   "最冗余一对", "有效秩", "第一主成分占比", "纯文本 LOO 准确率"]),
         "",
         "**读法**：",
         "- 正负类**质心余弦 0.89–0.95**：两类文本几乎是同一个方向，真正的“类别差异”只占很小一部分"
         "（类内−类间仅 0.02–0.04），这就是为什么 `s⁺ − s⁻` 的信噪比很低；",
         "- **有效秩 20–23 / 24**：文本并不是塌成一两个向量，它们张开很多方向——但这些方向主要是"
         "“极光通用词汇”方向，不是“涡旋 vs 非涡旋”方向；",
         "- **纯文本 LOO 准确率**：T0 0.875、T1 0.792、T2 0.833、T3 **0.542**（接近随机）、T3b 0.833、"
         "随机码 0.00–0.08（低于随机，说明 2048 维上 24 个样本的逻辑回归没有泛化性）；",
         "- T3（词序打乱）文本层面几乎不可分，却在冻结定位上**最好**——说明区域排序不是由“文本类别可分性”"
         "驱动的，而是由共享方向与极光区域的整体对齐驱动的。",
         "",
         "### 7.1 跨库相似度\\n",
         md_table([[r.bank_a, r.bank_b, f"{r.centroid_cos_pos:.3f}", f"{r.mean_nearest_neighbour_cos:.3f}"]
                   for _, r in x[x.bank_a == "T0"].iterrows()],
                  ["库 A", "库 B", "正类质心余弦", "平均最近邻余弦"]),
         "",
         "T0（科学描述）与 T1（极简类别）的质心余弦 **0.933**，与 T3（词序打乱）**0.942**：",
         "所谓“科学文本”与“极简文本”“打乱文本”在嵌入空间里几乎是同一个方向。",
         "这直接解释了 §2 的结果：训练时换文本库等于换一个几乎相同的初始化，"
         "适配器当然会收敛到同一条判别方向。",
         "",
         "### 7.2 逐条文本的可分性\\n",
         md_table([[r.bank, r.polarity, int(r.idx), f"{r.discriminability:+.4f}",
                    f"{r.cos_to_class_centroid:.4f}"] for _, r in
                   pt.sort_values(["bank", "discriminability"], ascending=[True, False]).groupby("bank").head(3).iterrows()],
                  ["库", "极性", "编号", "可分性（GT−负区域）", "到本类质心余弦"]),
         "",
         md_table([[k, f"{v:.4f}"] for k, v in
                   pt.groupby("bank")["discriminability"].mean().round(4).items()],
                  ["文本库", "平均逐条可分性"]),
         "",
         "T3b 的逐条可分性为正（其“负类”恰是 winding 描述），而它的冻结 AUC 只有 0.138 —— "
         "两者并不矛盾：T3b 把 winding 词标成了负类，分数 `s(平滑) − s(绕卷)` 因此在正样本上为负。"
         "这恰好证明**冻结模型跟随的是 winding/spiral 这类词的极性**，而不是句子的语法结构。",
         "",
         "### 7.3 机制结论\\n",
         "1. 文本库的类别方向几乎共线（质心余弦 ≈ 0.92），类别可分性被“极光通用方向”淹没；",
         "2. 因此冻结的 `s⁺ − s⁻` 信噪比很低（R@5@0.5 只有 0.13），而**训练**只需学到一个类条件方向，"
         "与具体文本库无关；",
         "3. 随机码与所有文本近乎正交（余弦 ≈ 0.00），冻结时 `s⁺` 与 `s⁻` 同时趋近 0，排序退化为噪声"
         "（R@5@0.3 = 0.14），这也说明“文本向量有内容”这一点是真实存在的，只是内容不是“科学形态学”。"]
    return L'''
assert old_tail in s
s = s.replace(old_tail, new_tail, 1)

# 2) refine headline findings #2 and #3 with the collapse numbers
s = s.replace('''"2. **文本条件在训练后完全不起作用。** 科学描述、极简类别描述、词序打乱、随机固定向量、"
         "可学习原型，在相同训练预算下给出同一条曲线（R@5@0.5 0.40–0.43，区域 AUC 0.987–0.989，"
         "事件级 CI 全部含 0）。也就是说适配器把文本库压缩成了一个“类条件编码”，"
         "文本的语义内容没有进入最终判别。",''','''"2. **文本条件在训练后完全不起作用。** 科学描述、极简类别描述、词序打乱、随机固定向量、"
         "可学习原型，在相同训练预算下给出同一条曲线（R@5@0.5 0.40–0.43，区域 AUC 0.987–0.989，"
         "事件级 CI 全部含 0）。原因可以在文本—文本相似度中直接看到："
         "T0 与 T1 的正类质心余弦 0.933、与 T3 0.942，正负类质心余弦 0.92–0.95 —— "
         "这些“不同条件”在嵌入空间里几乎是同一个方向（见 §7）。",''')
s = s.replace('''"3. **冻结编码器对文本是“词袋极性”敏感的。** 词序打乱后的科学文本（T3）反而比原文（T0）更好"
         "（R@5@0.3 0.716 vs 0.498），而把形态关系倒置（T3b）会把区域 AUC 从 0.80 压到 0.14 —— "
         "这符合“靠 winding/spiral 这类词的正负极性打分”，而不是“理解 winding 与 smooth 的形态关系”。",''','''"3. **冻结编码器对文本是“词袋极性”敏感的。** 词序打乱后的科学文本（T3）反而比原文（T0）更好"
         "（R@5@0.3 0.716 vs 0.498），而把形态关系倒置（T3b）会把区域 AUC 从 0.80 压到 0.14；"
         "逐条文本可分性显示，winding 类描述与 GT 区域的余弦确实高于平滑弧描述（+0.05 vs ≈0），"
         "即模型跟随的是 winding/spiral 这类**词**的极性，而不是句子的语法关系。",''')
p.write_text(s, encoding="utf-8")
print("ok")
