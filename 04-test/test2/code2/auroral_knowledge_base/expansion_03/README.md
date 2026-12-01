# 极光形态检索扩库

图像参考复核基于已有开发训练划分中的人工框。逐图看紧图与宽图，并按文件名观测时间去掉与旧包同一时刻的案例。保留文件名、原图哈希、原坐标和宽裁剪坐标。

| 项目 | 扩充前 | 扩充后 |
|---|---:|---:|
| 图像卡 | 68 | 93 |
| 文献卡，含单帧、流程和序列卡 | 28 | 54 |
| 可进入单帧检索的文献卡 | 22 | 44 |
| 可建立索引的图文卡 | 56 | 98 |

新增图像中有 20 张形态对照，涵盖并行亮脊、重复波峰、圆头折返、开口 V/N 形和视场边缘的亮钩。另有 5 张证据不足图供人工复核。新图像卡只描述单帧可见证据，保留观测事件待核实标记。

## 补充信息来源

| 主题 | 核对的原始研究或仪器资料 |
|---|---|
| 串珠、起伏和相邻亮珠连接 | [Motoba 等 2012](https://agupubs.onlinelibrary.wiley.com/doi/full/10.1029/2012GL051599) · [Ohtani 等 2023](https://agupubs.onlinelibrary.wiley.com/doi/full/10.1029/2022JA030796) |
| Ω 边界和火炬形亮舌 | [Motoba 等 2017，图 1–2](https://link.springer.com/article/10.1186/s40623-017-0688-1) |
| 斑块状和脉动背景 | [Grono 与 Donovan 2018，图 2](https://angeo.copernicus.org/articles/36/891/2018/angeo-36-891-2018.html) |
| 多弧中的小尺度回卷 | [Kataoka 等 2015，事件 2](https://link.springer.com/article/10.1186/s40623-015-0190-6) |
| 全天空视场、投影与孤立亮源 | [Mende 等 2008，图 6](https://aurora.phys.ucalgary.ca/donovan/pdfs/mende_themis_asi_ssr_2008.pdf) · [MIRACLE 仪器说明](https://space.fmi.fi/MIRACLE/ASC/asc_map.shtml) |
| 相邻弧误报、低对比弱脊 | [Wang 等 2023，图 7–8](https://www.mdpi.com/2218-1997/9/2/79) |
| 视角影响及单帧判读边界 | [Nowada 等 2023](https://agupubs.onlinelibrary.wiley.com/doi/full/10.1029/2023JA031400) |

双引擎发现阶段返回 7 条 OpenAlex 独有结果，AnySearch 本次没有可用结果。新卡通过上述原始研究或机构页面逐项核对。每张卡保存定位信息，工程判据与原文观察用 `evidence` 区分。序列和流程限定卡保留在文件中，单帧运行只加载 `single_frame`。

## 接入和复现

- [图像卡索引](image_cards.jsonl) · [新增图像复核记录](image_review.jsonl) · [文献卡](text_cards.jsonl)。
- 从工作区根目录用便携 Python 执行 `auroral_knowledge_base/expansion_03/build_image_references.py` 可重建索引和无框双视图，附加 `--sheet` 可生成审阅拼图。
- [默认推理配置](../../aurora_qwen/config.toml)已接入扩库。[轻量扩库配置](../../aurora_qwen/expanded_kb_local.toml)保留原轻量方案的模型和检索预算。
- 高轮数续训仍从旧训练指纹继续，使用原训练数据和配置。扩充卡通过检索进入推理。两处改动可以在对照中分别控制。
- [同预算检索验收](retrieval_check.json)覆盖 4 个开发裁剪。新配置有 3 个查询选择了新增卡。对照应用训练日期白名单及同帧、同日期和同事件排除。
