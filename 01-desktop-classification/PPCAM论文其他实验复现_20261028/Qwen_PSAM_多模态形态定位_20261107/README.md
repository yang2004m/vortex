# Qwen形态文本辅助PSAM定位：独立服务器实验

本包在原B11定位网络旁加入冻结的Qwen文本原型。旧105个模型、旧数据与结果保持只读；本次任务头从头初始化。尚未进行正式训练，也未在本机执行真实Qwen文本编码。服务器入口会先执行真实文本编码、BF16预检与输入核验，通过后才开始训练。

## 先查看文本输入

打开 `文本输入说明.html` 或 `prompts.json`。实际送入 Qwen/Qwen3-Embedding-0.6B 的字符串为：

```text
Instruct: Represent the visible local geometry of an auroral ribbon for region matching, without inferring physical motion.
Query: A local auroral ribbon that bends back into a returning fold.
```

形态组共6条：局部回折3条、平滑桥接3条；类别控制组另6条。每条取最后有效token的向量并归一化，同组3条取平均再归一化，得到2个1024维原型。两组文本缓存合计12条文本编码；所有图片共享同一原型库。文本输入不含图片路径、样本标签、框坐标、模型预测或测试结果。文本编码器冻结，不生成解释语言。

目前仅使用原合成生成器能追溯的指定局部回折与配对平滑桥接标签。不能把它称为已验证的S形或螺旋细分类。真实图片不额外编造形态标签，形态损失忽略未知项。

## 网络与训练

冻结Qwen视觉特征F（14×14×2560）保留完整旁路；原PSAM产生残差修正，形成G。独立图像分类读出保持原B11设计。新增分支把局部视觉表示与文本原型投影至128维，通过相似度学习形态匹配；有融合的配置再以有界残差修正定位特征，交给原objectness与框回归头。融合门初始化为0，初始输出与B11完全一致；门最大绝对值0.2，不直接用文本图乘掉原特征。

每次独立实验：合成预训练20轮（batch16，学习率1e-4），真实图像标签适配100轮（batch8，学习率3e-5），真实阶段保留batch8合成replay。AdamW、cosine衰减与原B11一致。每次7020次正式优化（1920＋5100），两阶段分别重置优化器。

合成图的类别、框、曲线监督继续更新任务头与PSAM；新增形态辅助监督仅作用于有来源的局部区域。真实批次只提供图像标签，产生原图像分类与presence损失；真实框和人工选择不进入训练。合成replay继续提供定位与形态监督。不会用未知真实框计算定位F1。

视觉编码器和文本编码器始终冻结。已有视觉特征为原FP16缓存；任务头训练为BF16混合精度。100张目标图尚缺缓存，其视觉特征在训练前按原FP16视觉编码规则只编码一次；不将这100张用于训练。新任务权重与结果均写入本包新runs目录。

## 七个配置

|配置|目的|形态分支|用于定位的融合|
|---|---|---|---|
|M0|原B11基线|无|无|
|M1|视觉容量与属性监督控制|纯视觉MLP，相同属性标签|有|
|M2|通用类别文字控制|类别文本，局部区域匹配|有|
|M3|全局与局部对照|形态文本，全局池化匹配|有|
|M4|完整候选方案|形态文本，局部匹配＋局部监督|有|
|M5|辅助训练与推理融合对照|同M4|无|
|M6|语言语义控制|固定随机原型，同维度同损失|有|

默认核心4次为M0/M1/M4/M6，各seed26，共28080正式更新。三种子核心12次共84240更新；完整七配置三种子21次共147420更新。每组都全新初始化，不复用旧任务权重。M1与M4参数量接近，但并非精确相等：实测2243724与2241674，差2050。固定最终权重比较，不按新F1选轮次或修改阈值。

## Linux服务器运行

推荐Python3.10–3.12、支持BF16的NVIDIA GPU、可用磁盘至少20GiB。环境脚本创建独立.venv，安装PyTorch2.7.1/cu128与Transformers4.57.1；系统驱动必须支持该CUDA运行时。不会修改其他实验环境或结束其他进程。

解压完整包后，运行核心4次：

```bash
tar -xzf aurora_multimodal_full.tar.gz
cd aurora_multimodal
bash run_all.sh --profile core --seeds 26
```

完整21次（选择这一项则不必先启动上面的4次）：

```bash
bash run_all.sh --profile full --seeds 26 27 28
```

首次运行默认从Hugging Face下载Qwen3-Embedding-0.6B并记录解析到的版本和权重SHA。若服务器已有模型：

```bash
bash run_all.sh --profile core --seeds 26 --text-model /absolute/path/Qwen3-Embedding-0.6B --offline
```

如需固定远程模型版本，传入 `--text-revision COMMIT_SHA`。无网络且未提供本地权重时会停止，不以随机向量冒充Qwen文本编码。M6的随机原型只用于明示的控制配置。

终端实时打印每组、阶段、轮数、batch、loss和融合门。第二个终端可运行：

```bash
.venv/bin/python watch.py
```

前台命令随SSH会话关闭可能被终止，长时间运行建议由你手动在tmux等持久终端中启动。程序本身不提交后台重复队列。

安全暂停、查看与继续：

```bash
.venv/bin/python -m mm.pipeline pause
.venv/bin/python -m mm.pipeline status
bash run_all.sh --resume RUN_DIRECTORY_NAME
```

只允许已确认PAUSED的运行继续；暂停完成返回75，保留优化器、随机数、模型和下一批游标。FAILED不会自动重试。正式训练有GPU与包锁，不启动第二个同包队列；对其他CUDA计算进程只报告，不杀进程。预检阶段不支持断点继续。恢复前不改代码、提示词或封存输入。

若只下载代码包，需要另有完整B11 assets/data目录：

```bash
bash run_all.sh --assets-root /absolute/path/aurora_b_cloud --profile core --seeds 26
```

代码包已带小型来源几何文件，完整包还带视觉编码器权重、缓存和原图。两包都不包含旧任务模型权重，文本模型另行下载或指定。

## 自动输出

全部任务完成后，对固定source_final和final权重导出：完整合成测试384张、真实分类测试77张、同一目标100张。输出原始类别概率、候选与单框、objectness/P图以及坐标；阈值固定0.3，按first-valid取最多一个有效框，保留空输出。

`runs/运行名/index.html` 为中文同图对照；`metrics.csv` 和 `seed_summary.json` 为数值汇总；`exports` 保留原始数组、逐图记录和收据。合成测试可算完整框定位指标；真实数据只算已知图像标签分类指标，目标100图用于人工审查，不把模型间框重叠称为真值指标。

完成后打包结果：

```bash
.venv/bin/python pack_results.py --run RUN_DIRECTORY_NAME
```

## 已完成与未完成的验证

- CPU自检9项PASS，包括7配置前反向、初始化与B11一致、未知标签零梯度、单框解码、暂停继续与不中断结果逐项一致。共16次CPU假数据优化，正式更新0。
- 真实缓存特征CPU集成检查PASS：4配置合计16次任务头逐图前向，使用明确标记的测试文本向量，优化0；未运行真实Qwen文本编码。
- 两份Linux脚本通过bash语法检查。完整服务器CUDA环境、真实Qwen文字向量及GPU数值路径仍由运行入口预检；预检有2次丢弃任务头更新，正式训练重新初始化。
- 当前合成数据只有5个父形态（训练/验证/测试3/1/1）。增加文字不等于增加独立视觉形态，也不能预先宣称提升真实定位能力。需要比较M4对M0/M1/M6的实际结果。
- 每次新配置运行都是独立实验；同包再次新启动会建立新的run，不会自动跨run复用已完成训练。请一次选择好核心或完整范围。

来源：原本地B11代码/视觉权重与合成生成器几何均在清单中签SHA；Qwen文本编码遵循官方模型卡的指令格式和最后有效token池化：https://huggingface.co/Qwen/Qwen3-Embedding-0.6B 。
