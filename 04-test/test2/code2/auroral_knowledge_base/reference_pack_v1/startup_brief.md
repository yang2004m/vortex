# 第一次给 Qwen 看什么

库里有 68 组，默认每次只取下面三组，分别给**无框线紧图＋宽图**。最后一张才是当前待检测整图。固定组合是对照基线，不代表已经挑出最优样例。

| 案例 | 参考任务 | 紧图和宽图要解释的区别 |
|---|---|---|
| [T02](index.html#T02) | 紧凑回卷 | 右侧亮脊在暗沟旁向左折回；不能把贴着它的其他高亮区域也并进候选。 |
| [R248](index.html#R248) | 拉长回卷 | 亮脊沿斜主弧拉长，但可看见向内折入的小段；不要求圆或闭合。 |
| [T09](index.html#T09) | 易混发夹 | 有暗槽、有弯头，却只看到一次转弯和近似平行的返回段；不要据此直接认作内卷。 |

先给 Qwen 简短背景：灰度全天空图里，目标是长弧上的局部结构，不是圆形视场、不必呈圆涡、也不能依据亮度或朝向定类。允许它说当前图不足以确认。最后只把一条正向、可定位的英文短语传给 DINO；模型说明、参考图和易混标签都不传给 DINO。示例固定短语：`a localized bright auroral arc curling inward`。

对照输入在 `example_inputs/`：`none` 只看目标图；`rules` 看图加规则；`text` 加三组真实案例的说明但不发参考图；`visual` 发相同文字和六张参考裁剪。后两组使用同一个目标和完全相同的文字，唯一输入差别是有没有参考图。

```powershell
python -B .\auroral_knowledge_base\reference_pack_v1\build_pack.py --query ".\Aurora-tscam调整后\train\1\N20050123G232200.jpg" --variant visual --out ".\auroral_knowledge_base\reference_pack_v1\example_inputs\visual.json"
```

示例用图只用于验证输入格式，已参与本地开发，不是独立测试。用于复核时可从整库挑两个不同外观的易混例，但不要将当前目标、同一事件的裁剪或文字放回提示。
