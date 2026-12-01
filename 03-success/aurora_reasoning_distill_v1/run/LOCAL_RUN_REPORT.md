# 本地实跑记录：Qwen3-VL-Embedding-2B + Qwen3-VL-4B

> 机器：Windows / RTX 2060 6 GB / 31.7 GB RAM
> 日期：2026-11-19
> 结论先说：**方案能在这台机器上跑通**；但 4B 教师在单对校准样本上**没有比 v2 更好**，
> checklist 只是把"欠判"换成了"过判"。所以 gate 的结论仍然是"先别蒸馏"。

---

## 1. 环境

| 项 | 值 |
|---|---|
| GPU | RTX 2060，6144 MiB（跑前空闲约 5.1 GiB） |
| RAM | 31.7 GB（跑前空闲 15.7 GB） |
| PyTorch | 2.5.1+cu124（复用已有环境 `D:\CodexEnvs\classification`，未改动它） |
| Transformers | 4.57.6（装进 `run/pylibs`，约 181 MB，用清华镜像） |
| 其他 | accelerate 1.15.0、safetensors 0.8.0、qwen_vl_utils 0.0.14 |
| 模型 | `Qwen3-VL-Embedding-2B`（4.25 GB）、`Qwen3-VL-4B`（8.88 GB 参数，bf16） |

两个关键坑（都记下来，换机器会再遇到）：

1. **pip 的临时目录**在用户 Temp 下会被沙箱拒绝；把 `TEMP/TMP` 指到工作区就正常。
2. **pip 会把 torch 装成 2.14.1（CPU 版）**塞进 `pylibs`，从而**遮蔽**环境里带 CUDA 的 2.5.1。
   处理办法：`pip install --no-deps`，并删掉 `pylibs/torch`、`pylibs/numpy`，让它们回落到环境里的版本。
   验证结果：`torch 2.5.1+cu124`、`cuda=True`。

4B 装不进 6 GB：用 accelerate 分层放（GPU 4 GiB + CPU），加载 35 s，单次生成 45–103 s。

## 2. 跑了什么

| 运行 | 输入 | 输出文件 |
|---|---|---|
| ① Embedding-2B | 4 个 crop × 13 条文本（5 中 + 5 英 rubric + 3 条泛化基线） | `emb_result.json`、`emb_matrix.csv` |
| ② 4B 教师（整块 crop） | A=1219 卷曲 / B=1223 折叠，v3 checklist + v2 evidence | `teacher_result.json` |
| ③ 4B 教师（折点特写） | 同一对，crop 收紧到折点附近 | `teacher_result_zoom.json` |

## 3. 结果一：Embedding 能否分辨

指标：`cosine(crop, 文本)` 的 **vortex − fold** 差值。正=更像卷曲，负=更像折叠。

| 文本 | 差值 | 判读 |
|---|---|---|
| OP001 绕行 | **+0.092** | 方向对 |
| OP002 内部暗缝 | **+0.056** | 方向对，但很弱 |
| OP003 暗核 | **+0.105** | 方向对，最强 |
| OP004 射线束 | **+0.069** | 方向对 |
| OP005 折叠（负文本） | **+0.046** | **方向错**：折叠文本反而更像卷曲图 |
| OP004e | +0.113 | 英文里最强 |
| OP005e | +0.010 | 几乎为 0 |

两个观察：

- **正文本整体方向是对的**，其中"暗核""射线束"最强，"暗缝"最弱——而暗缝恰恰是我判据里最硬的一条。
- **负文本失效**：OP005 说"只折角、无卷曲"，却与卷曲 crop 更相似。
  这说明 2B 对"否定/缺失"类描述几乎没有分辨力，和你们之前"图文公共方向抑制没有稳定收益"的结论一致。

## 4. 结果二：4B 教师

| 运行 | 模式 | winner | pred | 耗时 | 合同检查 |
|---|---|---|---|---|---|
| 整块 crop | checklist (v3) | tie | A=[0,0,0,0] B=[0,0,0,0]，visibility=poor | 103.4 s / 55 tok | **winner_mismatch: tie≠uncertain** |
| 整块 crop | evidence (v2) | **A** | 无 pred（v2 不要求） | 44.6 s / 33 tok | OK |
| 折点特写 | checklist (v3) | **B** | A=[0,0,0,0] **B=[1,1,1,1]**，visibility=clear | 64.1 s / 51 tok | OK |
| 折点特写 | evidence (v2) | **A** | 无 pred | 45.0 s / 33 tok | OK |

逐字输出（节选）：

- v3 整块：`"Neither shows 180° wrap or internal seams."` → 它**没看见暗缝**，直接判 tie。
- v3 特写：`"B wraps sharply with internal seam and core."` → 它把**折叠**那张判成 4/4。
- v2 两次都说 `"A shows a distinct return hook"` → 答案对，但依据是"回钩"，不是暗缝。

也就是说：

1. **v2 在这对上两次都对**（靠整体印象）。
2. **v3 一次欠判、一次过判**，且与 v2 自相矛盾。
3. 唯一"变好"的是**可审计性**：v3 的判定能被 `validate_contract` 逐条核对，第一次的 `tie` 与 `visibility=poor`
   冲突被自动抓出来了——这种自相矛盾在 v2 的自由文本里根本看不出来。

## 5. 这说明了什么

- 判据本身（rubric）没错，但**4B 在这张 440 px 图上、这个裁剪尺度下，判不稳**。
  它把"亮"当成了"卷"，这正是 checklist 想治的病，但单靠提示词没治住。
- 我自己的判读（A=卷曲 4/4）与 4B 特写那次（B=4/4）**直接冲突**。
  这不是"模型错、我对"，而是**这对样本在特写尺度上确实有歧义**：B 的折角在局部看很像回钩。
  这也解释了为什么必须用**成对集**而不是单对来下结论。
- 因此 gate 的判断是对的：**order consistency 还没量，就不该蒸馏**。

## 6. 局限（必须写清楚）

- **n = 1 对**。两次运行、两个 prompt，不构成任何统计结论。
- 裁剪尺度不同（448 px vs 折点特写），两次 checklist 不可直接比较"改进/退步"。
- 温度 0、单次解码，没有多 seed；4B 分层放置不改变数值，但速度受 CPU 拖累。
- 4B 是 base instruct 模型，未做任何微调；这正是"零样本"要测的东西。

## 7. 下一步（按性价比排序）

1. **扩到 20–30 对**（正类 15 张 × 每图 2 个候选），只跑 `evidence` vs `checklist`，
   算 `order consistency` 与 `winner_mismatch`——这是 gate 真正要的两个数。
2. 若 checklist 的 tie 率 > 40%，把 P1 的 180° 降到 120°，并在提示里明确
   "visibility=poor 时 winner 必须是 uncertain"（这次就栽在这条上）。
3. 暗缝在 440 px 图上只有约 15×10 px；建议 crop 时按 2× 上采样并固定到 448，
   而不是把 65×45 的窗口硬拉到 448——后者会把暗缝糊掉。

---

## 附：文件

```
run/
├─ embed_run2.py            # 用官方 Qwen3VLEmbedder 跑 4 crop × 13 文本
├─ emb_result.json          # 相似度矩阵 + 每个 crop 的排序 + margin
├─ teacher_run.py           # 4B 教师（支持 --modes/--box-a/--box-b/--out）
├─ teacher_result.json      # 整块 crop：v3 tie/poor，v2 = A
├─ teacher_result_zoom.json # 折点特写：v3 B=4/4，v2 = A
├─ fig_local_run.png        # 汇总图
└─ pylibs/                  # 181 MB，transformers/accelerate 等（可删）
```
