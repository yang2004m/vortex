from pathlib import Path
p=Path(r"D:\success\GeoAurora-VL\reports\Geometry_Feature_Report.md")
t=p.read_text(encoding="utf-8")
add = """

## 6. Gate 1 判定的重要补充（来自 Phase 4b）

上文的 Gate 1 结论基于**区域级分类**（真框裁剪 vs 随机裁剪）。
后续的混淆控制实验（`Fusion_Experiment_Report.md` §7）显示：
在**同一批候选窗口**上，只用 5 维“中心距离 + 结构量”的平凡基线即可达到

- 图内排序 AUC 0.958（完整几何 0.956）
- Recall@5(IoU0.5) 0.500（完整几何 0.467）
- mean best IoU 0.517（完整几何 0.480）

因此 Gate 1 的“几何特征有判别力”**只能理解为“几何描述符能区分涡旋区域与普通区域”，
不能理解为“几何描述符识别了涡旋特有的形态”**。曲率/卷绕/拓扑这些涡旋专属描述符的
增量价值在本数据上**未被证实**（A1 消融中去掉 turning 甚至略升，见 `Ablation_Study.md`）。

要真正检验 C1，必须先获得“强弯曲非涡旋弧 / 波状弧 / 交叉弧”的人工负样本标注——
本工作区没有这类标注，因此这一检验**未执行**。
"""
if "Gate 1 判定的重要补充" not in t:
    p.write_text(t + add, encoding="utf-8")
print("ok")
