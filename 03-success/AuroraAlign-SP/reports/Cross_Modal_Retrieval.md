# Cross-Modal Retrieval

现有标注只有图像级涡旋/非涡旋，**没有描述级相关性标签**，因此检索只在类别级评价，细粒度只给定性示例。

| 方向 | 模型 | R@1 | R@5 | R@10 | MRR | AUC |
|---|---|---|---|---|---|---|
| region_to_text | dual | 0.785 | 0.785 | 0.785 | 0.785 | - |
| region_to_text | frozen | 0.595 | 0.595 | 0.595 | 0.595 | - |
| region_to_text | tsrp_intra | 0.799 | 0.799 | 0.799 | 0.799 | - |
| text_to_region | dual | 0.007 | 0.033 | 0.067 | 0.037 | 0.980 |
| text_to_region | frozen | 0.003 | 0.027 | 0.058 | 0.030 | 0.796 |
| text_to_region | tsrp_intra | 0.007 | 0.033 | 0.066 | 0.037 | 0.978 |

## 说明

- text → region：12 条正类描述各检索 150 个 GT 裁剪 + 204 个可靠负裁剪，R@K 指 GT 裁剪进入前 K；
- region → text：每个 GT/负裁剪在 24 条描述中取最相似者，检查是否落在正确类别；
- 这不是描述级 Grounding Accuracy，不能作为细粒度语义检索的证据。