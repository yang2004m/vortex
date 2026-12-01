# 三种方法全新训练与最终图册

本入口由用户手动运行。开发检查不启动正式训练；旧实验保持暂停。

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File "C:\Users\DeepLearningGroup\Desktop\classification\PPCAM论文其他实验复现_20261028\三方法全新训练_20261103\run_all.ps1"
```

可选仅检查（不做 GPU 前向、不启动正式训练）：在同一条命令末尾追加 `-CheckOnly`。
首次检查会进行 CPU 临时模型更新，检查产物明确标注为丢弃的 fixture，绝不传给正式训练。

## 三个方法

|组别|初始化|合成阶段|真实阶段|
|---|---|---|---|
|A PPCAM 纯真实弱监督|随机 seed26，pretrained=False|无|原 code_stable 分类 CE，100轮|
|B Qwen＋PSAM|官方冻结 Qwen3-VL-4B 视觉编码器；PSAM、objectness、框头、独立分类头全部随机|20轮，合成框＋生成掩膜＋类别|100轮，仅真实图类别／presence，加合成定位回放|
|C PPCAM 合成类别预训练|与 A 完全相同的随机初态|20轮，仅合成图类别 CE，完全不读取框和掩膜|原 code_stable 分类 CE，100轮|

不加载任何历史实验的 .pt/.pth 权重。B 必须保留官方基础视觉预训练；将基础 Qwen 也随机化会成为另一个问题。允许复用的是官方冻结视觉编码器的已签名特征缓存，不是已训练的 PSAM 或检测头。缓存的官方视觉权重 digest、预处理和文件 SHA 均受核验。

`vendor/stable/train.py` 和 `vendor/stable/models/*.py` 是用户 `classification/code_stable` 的逐字节副本，原目录只读。包装程序沿用原模型 factory、图像变换、类别逆频率加权 CE、AdamW、PPCAM 轮级 cosine、AMP（CUDA），增加清单加载、串行编排、更新计数和封存。Windows 数据加载 num_workers=0；不走 ImageFolder 目录的隐式类别推断，固定原 label 0/1。

PPCAM 的热图直接取原模型 eval 返回的正类通道。该模型为 coupled patch-to-patch attention sum × class feature，不能替换成旧复现 adapter 的 CLS-row PSA×SAF。不添加空间框监督、P 损失或检测头。

## 数据和训练约定

- 使用此前项目已经锁定的真实原图划分：训练415、验证93、保留77；三组真实训练图片、类别与每轮采样顺序相同。日期划分沿用，物理事件独立性未证明。
- 合成图沿用已有2304张：训练1536、验证384、测试384。独立人工父形态仅3/1/1，训练拟合良好并不能保证真实迁移；不新增合成图，不重抽划分。
- A/C 输入440灰度，使用原 Resize＋随机水平翻转＋ColorJitter＋Normalize。B 输入官方448RGB冻结特征，真实阶段使用原图视图；没有对缓存特征伪造像素增强。
- 合成阶段 A 无、C batch8、B batch16；真实阶段三组 batch8、drop_last=True，每轮51次尝试。C 合成阶段每轮192次；B 每轮96次。所有源训练样本每轮打乱，未使用早期小池课程。
- A 真实 lr=1e-4；C 合成 lr=1e-4、真实微调 lr=3e-5；两者 WD=.05，逐轮 cosine 到0。阶段交界重新建立优化器，保留本次模型。与原 code_stable 的默认配置差异已明确。
- B 合成 lr=1e-4、真实 lr=3e-5，WD=1e-4，逐步 cosine 到初始的0.1；clip1、FP32。真实阶段每批额外回放8张合成图。B 的真实损失是分类 BCE＋.5presence BCE；合成部分保留既有 objectness／框回归／P 掩膜／分类损失，不训练 S 分支。
- 主结果固定合成 final20 转入真实、真实 final100 展示。验证分类 CE/accuracy只作诊断；不按 F1、验证框、人工看图好坏选择权重或改阈值。
- A/C 是同网络下“额外合成类别预训练”的对照；B 与它们的骨干、基础预训练、监督、输入、回放不同。三组是实际流程对比，不能孤立归因为某个模块更优。

## 输出

每个成功运行生成独立 `runs/上海时间戳/`，不覆盖旧运行。总入口完成后打印 `index.html` 绝对路径，并写 `latest_completed.json`。

图册只对 `C:/Users/DeepLearningGroup/Desktop/classification/1` 下全部可读图片出图，保持原始文件版本及尺寸。当前清点100张，真正启动前再次核对内容 SHA。目录有增删改则停止，不漏图。

每张图：原图＋A/B/C，各有单框图、主热图；B 另有可开关的辅助结构 P 图。另存原始热图数值、原始 logits/目标分数、坐标 CSV、训练记录、checkpoint 和完整性收据。

PPCAM 固定热图 min/max 归一化、阈值>.2、最大8连通域输出至多一框；B 固定有效14×14圆盘内 objectness>=.3、最高分有效框输出至多一框。无候选不强行造框；不根据分类结果或人工框选择候选。PPCAM 色阶按图归一化，B objectness 色阶固定0–1，颜色深浅不能直接跨方法比较。

对与真实训练图精确相同、或帧名相同的目标图标注重叠；没有命中也不保证事件独立。真实框不进入本次训练、验证选择或评价。此轮不计算 F1、定位命中或 IoU，不把完整性 PASS 写成定位效果 PASS。

## 资源、检查和失败

三组串行，使用全局 GPU 命名互斥锁，不同时启动其他训练。沿用已经修复的原生进程身份检查：已确认的桌面软件正常允许，实际训练进程、未知身份或显存不足给出诊断；不杀任何其他软件、不禁用检查。沙箱隐藏外部进程身份时应在普通 Windows PowerShell 手动执行。

每组8小时、全部24小时，项目输出最多8GiB，磁盘至少剩余20GiB，PyTorch CUDA allocation最多3.5GiB，启动显存至少2300MiB；PPCAM AMP跳步上限256、跳步不重放。达到预算会明确停止，不能把未完成当完成。正式、CPU fixture、GPU fixture、冻结编码前向分别计数。

`-CheckOnly` 是可选诊断，正常运行一条命令即可。GPU 集成预检在正式运行内做一次临时更新，随后正式子进程重新随机初始化；没有自动失败恢复或重试。意外退出保存实际日志、计数和已落盘 latest checkpoint；重复运行命令会新建从头训练，不会暗中续训。若要续训需另行明确设计。
