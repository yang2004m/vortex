# 创新性审查（2026-10-19）

结论：少框条件下定向合成、预训练再适配真实极光，是有价值的研究路线，但总流程已有同域先例。冻结DINOv2、叠加曲线/双角方向/检测头及增加合成量，目前属于工程基线；尚不足以判断达到高水平方法论文要求。以下是待验证建议，不是已有成果，也不保证首创或录用。

最接近的原始来源：

1. [Zhai与Wang，2026，APS 37(1):70–80](https://library.arcticportal.org/2962/1/7_Retrieving_rare_aurora_forms_from_all-sky.pdf)：已发表论文，2026-03-30上线；GAN合成稀有极光全天空图→检测→反馈引导真实微调。其对象包含碎裂极光，不能直接当作本任务的涡旋框基准；但已否定总流程原创性。
2. [FreeCOS，ICCV2023](https://openaccess.thecvf.com/content/ICCV2023/html/Shi_FreeCOS_Self-Supervised_Learning_from_Fractals_and_Unlabeled_Images_for_Curvilinear_ICCV_2023_paper.html)：程序分形曲线、合成标签、无标真实图融合及几何对齐；已研究减少绝对亮度依赖的曲线迁移，须作为近邻比较。
3. [Wang等，2024，AuroSS](https://agupubs.onlinelibrary.wiley.com/doi/10.1029/2023JA031778)：极光骨架伪标签、弱监督级联与弧线方向测量；“用骨架表达极光形态”已有先例。
4. [clDice，CVPR2021](https://openaccess.thecvf.com/content/CVPR2021/html/Shit_clDice_-_A_Novel_Topology-Preserving_Loss_Function_for_Tubular_Structure_CVPR_2021_paper.html)：已有连通性度量和损失；接入它本身不构成新的拓扑方法。
5. [CIRL，CVPR2022](https://openaccess.thecvf.com/content/CVPR2022/html/Lv_Causality_Inspired_Representation_Learning_for_Domain_Generalization_CVPR_2022_paper.html)：已有因果因素分离及域泛化框架；随机增强不能直接命名为因果识别。
6. [Chaston，2024，能量输运研究](https://agupubs.onlinelibrary.wiley.com/doi/10.1029/2024JA032870)：结合连续帧光流与等离子体观测讨论涡旋；本项目单帧仅定位光学卷曲形态，不能证明等离子体涡量或生成机制。

候选假设一：可迁移的关键是无向方向场上的路径连接与累计转向，而非独立局部方向或亮度。后续新协议可生成亮度、长度、局部方向直方图匹配的完整卷曲与断裂/重接硬负例，检验显式路径约束。对照须含同预算框监督、曲线监督、独立方向监督、clDice及FreeCOS式对齐；主指标为真实AP50、固定误报数下召回，机制指标为连接与累计转向误差。若打乱路径顺序不损性能，或仅外观增强同样有效，则否定结构迁移解释。需要独立专家曲线及连接歧义标注；只有框无法证明机制。累计转向是几何量，不能直接称拓扑不变量。

候选假设二：有控制的几何干预比增加同量合成样本更节省真实框。保持几何时独立改变背景/亮度/模糊；保持外观统计时改变连接/转向，并同步修改标签。比较随机域增强、更多同分布合成、等预算真实框微调；报告k=0/2/4/8/16个独立训练事件的学习曲线、达到预设召回所需标签量、最差组AP及事件级置信区间。若等算力/等标签后优势消失或仅同站有效，则不支持假设。此处仅干预合成生成器，不宣称真实物理因果识别。

当前G0A0/G1A0各600步只检验几何预训练是否改善框适配，不能验证上述机制，也不属于零目标域泛化。上一轮39图45框零样本F1=0是失败证据；48图/48日期待审队列仅是可行性代理，日期不等于物理事件。真实卷曲不强制满足合成270°。

授权更新：用户随后明确答复“允许39图分组交叉验证”，见legacy39_authorization.json。因此本轮可以在独立目录按28个整日期组进行3折、3个微调种子的真实框适配；每图只计未训练其日期组的OOF预测。这是既有标注的内部探索，不能替代后续专家盲审、真实新事件或站点留出，也不能把对旧39的反复方法设计当作无偏外部验证。若无可靠提升，报告负迁移并停止扩大创新宣称。
