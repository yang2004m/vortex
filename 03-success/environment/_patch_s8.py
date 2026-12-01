from pathlib import Path
p = Path(r"D:\success\AuroraAlign\experiments\write_reports.py")
s = p.read_text(encoding="utf-8")

# 1) call the new section right after the existing text-similarity section
s = s.replace("    L += text_similarity_section()\n",
              "    L += text_similarity_section()\n    L += text_similarity_full_section()\n", 1)

# 2) append the new builder at the end of the module (before main)
new_fn = '''

def text_similarity_full_section() -> list:
    """All 120 descriptions in one view + the text-branch capacity test (Phase 1c/1d)."""
    blocks = load("results/phase1c/block_similarity.csv")
    nn = load("results/phase1c/nearest_neighbour_confusion.csv")
    hub = load("results/phase1c/hub_texts.csv")
    dec = load("results/phase1c/shared_direction_decomposition.csv")
    cap = load("results/phase1c/text_adapter_capacity.csv")
    var = load("results/phase1c/code_variants.csv")
    eff = load("results/phase1d/code_geometry_effect.csv")
    if blocks.empty:
        return []
    cols = ["T0_pos", "T0_neg", "T1_pos", "T1_neg", "T3_pos", "T3_neg", "T2_pos", "T2_neg"]
    L = ["", "## 8. 全部 120 条描述放进同一个相似度矩阵\\n",
         "§7 是逐库统计，这里把 **T0/T1/T2/T3/T3b 共 120 条描述**放进同一个矩阵，"
         "看类别块是否真的分开（图 12）。\\n",
         "### 8.1 块均值（节选）\\n",
         md_table([[f"{r.bank}_{r.polarity}"] + [f"{r[c]:.3f}" for c in cols]
                   for _, r in blocks[blocks.bank.isin(["T0", "T1", "T3"])].iterrows()],
                  ["行"] + cols),
         "",
         "关键读法：",
         "- **T0 正类与 T0 负类的相似度（0.725）低于它与 T1 负类的相似度（0.758）** —— "
         "科学描述的“同类”边界根本挡不住“同词汇”边界；",
         "- T2（通用视觉）是唯一独立块（与所有其它块 0.48–0.58），说明只有“换掉整个词汇域”才真正改变嵌入；",
         "- 最近邻统计：同类别最近邻比例 **%.3f**，随机基线 %.3f，即约 31%% 的描述最近邻是**相反类别**；"
         "同库最近邻比例 %.3f。" % (float(nn.same_class.mean()), (len(nn) / 2 - 1) / (len(nn) - 1),
                                    float(nn.same_bank.mean())),
         "",
         "### 8.2 逐条文本的“枢纽性”\\n",
         "每条描述到其余 119 条的余弦均值（hub 值）与它对 GT/负区域的可分性：\\n",
         md_table([[r.bank, r.polarity, int(r.idx), f"{r.mean_cos_to_all:.3f}", f"{r.discriminability:+.4f}",
                    str(r.text)[:52]] for _, r in hub.head(6).iterrows()],
                  ["库", "极性", "编号", "到全部文本的均值余弦", "区域可分性", "描述"]),
         "",
         f"hub 值与逐条可分性的相关系数 **{float(hub['mean_cos_to_all'].corr(hub['discriminability'])):+.3f}**："
         "越是“和什么描述都像”的文本，越是与极光区域整体对齐 —— 这再次指向"
         "“共享的极光词汇方向”而不是“涡旋类别方向”。",
         "",
         "### 8.3 去坍缩之后会变好吗？\\n",
         "把 T0 改造成四种子空间码（都是缓存的文本向量的线性变换，不重新编码）：\\n",
         md_table([[r.variant, f"{r.centroid_cos_pos_neg:+.3f}"] for _, r in var[var.bank == "T0"].iterrows()],
                  ["码", "正负质心余弦"]),
         "",
         md_table([[r.config.replace("P1d_", ""), f"{r['test_recall@5_iou0.3_mean']:.3f}",
                    f"{r['test_recall@5_iou0.5_mean']:.3f}", f"{r['test_mean_best_iou@5_mean']:.3f}",
                    f"{r['test_region_auc_mean']:.3f}"] for _, r in eff.iterrows()],
                  ["配置", "R@5@0.3", "R@5@0.5", "Mean IoU@5", "Region AUC"]),
         "",
         "**结果：去坍缩没有带来任何提升。** 冻结时原始 T0（质心余弦 +0.922）反而最好"
         "（R@5@0.3 0.498），“最优”的单一类别差方向 wdiff（−1.000）只有 0.457；"
         "训练后三种码完全一样（0.911–0.926 / 0.403–0.410）。",
         "这说明文本库的“内部多样性”不是瓶颈 —— 瓶颈是文本与图像区域之间只有**一个**有效方向。",
         "",
         "### 8.4 文本分支到底学到了什么？（关键证据）\\n",
         "把训练好的文本适配器作用在 T0 的 24 条描述上，重新测两类之间的距离：\\n",
         md_table([[r.condition, r.stage, f"{r.centroid_cos:+.4f}", f"{r.between_centroid_norm:.3f}",
                    f"{r.margin_on_w:.3f}", f"{r.pos_std_on_w:.4f}", f"{r.neg_std_on_w:.4f}"]
                   for _, r in cap.iterrows()],
                  ["模型", "阶段", "正负质心余弦", "两质心距离", "类别 margin", "正类 std", "负类 std"]),
         "",
         "训练前：两类质心余弦 **+0.922**、margin 0.350、类内 std 0.035/0.082。",
         "训练后：正负质心余弦 **−0.9994**、margin **1.995**、类内 std **0.0005/0.0011**。",
         "",
         "也就是说，文本适配器把 12 条同义描述压成了**一个**向量（类内标准差降到千分之一），"
         "把 12 条对照描述压成它的反向向量。文本分支因此退化为一个 **2 码类别编码器**，"
         "与“可学习原型”（T5）在数学上是同一类东西 —— 这正好解释了 §2 中 T0/T1/T2/T3/T4/T5 训练后完全一致。",
         "",
         "### 8.5 对“文本分支为何不发挥作用”的三层回答\\n",
         "1. **输入层**：文本库的类别方向被共享的极光词汇方向淹没（质心余弦 0.92，"
         "且 T0 正类更像 T1 负类而不是自己的负类）；",
         "2. **训练层**：适配器把每个类别压成单向量（类内 std 0.0005），主动抹掉了文本库的多样性，"
         "所以换任何文本库都收敛到同一个 2 码编码器；",
         "3. **任务层**：对定位真正有用的是“这一段是极光发光结构”这个共享方向"
         "（去掉它反而略差），而不是“这是涡旋”这个类别方向（去掉它几乎无影响）。"
         "因此文本分支能提供的是**类别先验**，不是**形态语义**。"]
    return L

'''
i = s.index("def main() -> None:")
s = s[:i] + new_fn + s[i:]
p.write_text(s, encoding="utf-8")
print("ok")
