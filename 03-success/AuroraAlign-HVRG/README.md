# AuroraAlign-HVRG（2026-11-15 修正协议）

本项目按 `D:/success/task003.md` 修正候选选择、结构化生成、冻结重排序和门控流程。
旧实验保留在原 `data/`、`results/`、`reports/`；**旧结果不能视为修正协议的验证结果**。
修复详情见 `reports/CODE_CORRECTION_20261115_中文.md`。

## 实际验证范围

- 62项测试通过，包括模拟生成器的重试/缓存测试和Embedding文件读写联调；不等于真实视觉准确率。
- 真实354张图、112条文本、81,352个候选的Phase 0–1已执行。
- 当前seed0各折内层验证选定：(0:20,S3)、(1:10,S0)、(2:10,S0)、(3:20,S0)、(4:30,S0)。
- 新4B全量描述、真实2B重新编码、完整重排序、门控及五折三种子未重新执行；不能沿用旧指标。

## 运行

```powershell
cd D:\success\AuroraAlign-HVRG
$taskPython = 'D:\success\.venv\Scripts\python.exe'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
New-Item -ItemType Directory -Path .pytest_tmp -Force | Out-Null
& $taskPython -m pytest tests -q --basetemp .pytest_tmp\manual_run
& $taskPython run_all.py --list
& $taskPython run_all.py --only phase0 phase1
& $taskPython run_all.py --from global
```

默认新产物写入 `runs/corrected_v2/`。`run_all.py`核对代码/配置、上游状态及输出哈希；
仅存在CSV不代表完成。失败或不完整生成会阻止编码和下游阶段。
单张调试可直接运行 `experiments/phase2_generate_global.py --limit 1`，该产物标记为部分运行，
不得冒充完整生成。失败重试预算已耗尽时保留失败，修改配置或更换运行目录后再执行；
`--force`仅重执行阶段，不会删除原始失败历史或重置同一输入的重试次数。

三种子需分别实际执行：

```powershell
& $taskPython run_all.py --seed 0
& $taskPython run_all.py --seed 1
& $taskPython run_all.py --seed 2
```

对应独立目录 `runs/corrected_v2_seed0/1/2/`；单个目录的CV检查只覆盖本次种子，
不会把一次五折运行称为完整三种子研究。跨种子汇总仍需另行收集三次实际结果，
当前未生成此类汇总或统计结论。

## 修正后的约束

- 每个外层折用同一个D8检查点评分训练、内层验证和测试，禁止拼接OOF分数选参。
- 预算/策略仅由本折内层验证选定；同折正负图候选预算及L/C/H/H9条件一致。
- H = Patch + Context图像 + Global Caption；没有额外整图图像，不能将其解释为H_plus。
- H9固定局部输入，替换同一数据角色内其他图像的全局描述并重新生成；不跨训练/验证/测试打乱。
- 单序列768 token，固定一次1024 token重试；完整schema才是有效缓存，原始响应始终保留。
- 生成身份包含原图SHA、坐标、上下文尺度、模型/processor标识、提示词、生成参数和全局描述身份。
- 112条原科学文本保留，用同一文本编码协议与生成描述重新编码；缺失描述不替换为`empty`。
- 分数尺度仅拟合内层训练数据；lambda按内层验证定位IoU指标选择，拒检阈值从内层验证冻结到测试。
- H8打乱H描述，与H7保持相同描述条件；H10使用真实固定通用句；H11使用随机单位文本向量。
- Setting A比较全部方法的同一候选池；Setting B未描述候选保留相同的训练校准D8分数。
- 门控仅在内层验证准入通过后训练；训练集不含内层验证；目标依据实际定位IoU增益，非任意候选升名次。
- 候选对比度来自候选像素，不借用人工目标框的形态/质量标签；格式和关键词提及不作为专家准确率。
- 保存逐图候选ID、框、分数、折/种子、阈值、校准、微平均及折均值；不硬编码实验结论。

## 仍需核验

缺日期图像的真实事件独立性、模型权重的上游修订身份、真实长JSON生成成功率、专家视觉准确率、
重复生成稳定性、完整预算的时间/显存成本和完整三种子结果均不能仅凭单元测试认证。
所有源图、人工框、旧项目模型和原报告保持只读。
源码备份：`code_backups/20261115_before_correction/`。
