# 极光涡旋定位：首轮可追溯预实验

**入口：** [逐图对照与日志入口](runs/pilot_01/05_review/index.html) · [首轮实验记录](runs/pilot_01/NOTES.md)。

这是一次开发冒烟试验，不是盲测。三个参考框和六张待跑图从既有 113 张图选取，文件名日期不重叠，但事件独立性未验证，且均已参与知识库开发。推理用六张**整图**，不送人工框、待测框裁剪或逐图人工说明；报告阶段才把人工框用于几何对照。尚未验证专家真值或困难负例，所以不能算真实误报率，不能声称跨事件泛化。

## 流程

```mermaid
flowchart LR
    A[3 张参考裁剪] --> E[Qwen Embedding: 参考图对 12 张单帧卡]
    E --> C[固定全局 Top 3 卡]
    B[6 张整图] --> Q[两组 Qwen Instruct]
    F[3 张预先固定卡] --> Q
    C --> Q
    Q --> P[结构化描述、引用、实际短语]
    S[一个固定检测短语] --> D[同一个 Grounding DINO]
    B --> D
    P --> D
    D --> N[保留全部原始查询，裁界和 NMS 后 Top 10]
    N --> R[前 5 框裁剪及 Qwen Embedding 诊断重排]
    N --> V[可视化及人工框 IoU 诊断]
    R --> V
```

| 阶段目录 | 详细产物 |
|---|---|
| `00_inputs` | 参考裁剪和整图逐字节快照，来源和哈希，参考/待测名单，人工框与预审状态，12 张可用单帧知识卡全文，固定策略及参数。 |
| `01_retrieval` | 参考图和卡片的归一化向量、完整余弦矩阵、每参考图分数、聚合排名、选入卡片、计时和显存。公式是参考裁剪对卡片余弦的算术平均。 |
| `02_descriptions` | 每臂发送的卡片与完整提示，实际文本 token 数，每张图生成原文、结构化解析、回退原因、送给检测器的短语、输出 token 数、截断与否、计时及显存。 |
| `03_detection` | 每图每臂的全部 900 个模型查询，包括归一化框、未裁界像素框、原始 logits、最大 token 分数及 tokenizer 输入；另存官方阈值后结果和裁界、NMS 后的 10 个候选。 |
| `04_rerank` | 前 5 个候选的含边距裁剪、裁剪坐标、短语/图像向量、余弦及前后排名。重排只作诊断，没有融合分数，也不改变三臂主表。 |
| `05_review` | 逐图并排图与网页、18 行对照 TSV/JSON、用已保存数组复算的审计结果。 |
| `logs` | 各阶段终端日志及模型、环境、下载核验记录。 |

## 比较与复现注意

- 三臂每图各用一条短语、同一整图、同一检测模型、同一候选预算；固定卡与检索卡均为三张，使用同一个生成提示模板。检索基于参考裁剪，只做一次；对每张待测图不同的是**描述**，不是检索本身。
- 若生成短语不合格式，原回答仍保留，检测使用静态短语，报告不会把这些样本删掉。`status=uncertain` 不阻断检测；否则无法比较候选生成能力。
- 官方文字阈值只作用于保存的词片匹配；主表用相同的数值最大 token 分数、NMS 和候选预算。Top‑10 诊断保留低分候选，不能混同实际以 0.15 门槛输出的框。
- 使用本地 Qwen 套件和 [Grounding DINO Tiny 官方固定版本](https://huggingface.co/IDEA-Research/grounding-dino-tiny/tree/a2bb814dd30d776dcf7e30523b00659f4f141c71)，本次下载的 `model.safetensors` SHA‑256：`1a2412ef99bd74bcd3c2a246fa1e48581f8889a1300c9051974741314fc042f3`（与仓库公布的 LFS 文件哈希一致，不是 CDN ETag）。需要同一版本的处理器及 tokenizer 一并放在 `models/grounding-dino-tiny-a2bb814d`。

在项目根目录用 PowerShell 复现，结果写入一个新的目录：

```powershell
.\aurora_pilot\run_all.ps1 -OutputDirectory .\aurora_pilot\runs\pilot_reproduce
```

仅重算产物一致性，不加载权重：

```powershell
python -B .\aurora_pilot\audit_run.py .\aurora_pilot\runs\pilot_01
```
