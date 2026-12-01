# CLAUDE_UPDATE_DOCS_AND_COMMIT.md

你现在位于：

```text
D:\Study\classification
```

目标：用经过核实后的 v2.0 文档替换项目根目录中的旧版说明文件，并保存到当前 Git 工作分支。

---

## 一、当前应使用的文件

用户将提供或已放入以下三个新版文件：

```text
PPCAM_CODE_STRUCTURE.md
PPCAM_EXPERIMENT_PLAN.md
CODEX_AUDIT_ONLY_INSTRUCTION_V2.md
```

其中前两个文件替换项目根目录中的旧版本，第三个文件作为后续发给 Codex 的正式只读审计指令保存在项目根目录。

---

## 二、操作前检查

只读执行：

```powershell
cd "D:\Study\classification"
git branch --show-current
git status --short
git log --oneline -5
```

要求当前分支为：

```text
ppcam-experiment-expansion
```

如果不是该分支，停止并汇报，不得自动切换。

如果工作区已有与本次无关的修改，停止并列出，不得覆盖。

---

## 三、替换和新增文件

允许：

- 用用户提供的新版 `PPCAM_CODE_STRUCTURE.md` 覆盖同名旧文件；
- 用用户提供的新版 `PPCAM_EXPERIMENT_PLAN.md` 覆盖同名旧文件；
- 新增 `CODEX_AUDIT_ONLY_INSTRUCTION_V2.md`。

不得修改：

- 任何 `.py` 文件；
- checkpoint；
- 数据；
- 日志；
- 评价结果；
- 其他审计报告。

Git 已保留旧版本，因此不需要另建重复备份文件。

---

## 四、替换后检查

执行：

```powershell
git status --short
git diff -- PPCAM_CODE_STRUCTURE.md
git diff -- PPCAM_EXPERIMENT_PLAN.md
git diff -- CODEX_AUDIT_ONLY_INSTRUCTION_V2.md
```

确认变化仅涉及这三个 Markdown 文件。

重点检查新版是否包含：

1. Block 不是纯空间注意力；
2. Block 与 Block2 同时改变三个变量；
3. 真正纯空间 Block 位于 `VIT/models/VIT.py`；
4. PSAM 只在推理阶段，不参与分类反向传播；
5. 当前代码实际返回 SAF only；
6. 论文公式为 PSA×SAF，当前代码存在不一致；
7. P0-1 被定义为诊断实验；
8. 主干训练和定位 map 推理消融被拆开；
9. 每组实验前必须等待“确认开始该实验”。

如有任一项缺失，停止并汇报。

---

## 五、提交文档更新

确认无误后执行：

```powershell
git add PPCAM_CODE_STRUCTURE.md PPCAM_EXPERIMENT_PLAN.md CODEX_AUDIT_ONLY_INSTRUCTION_V2.md
git commit -m "Revise PPCAM experiment plan after code verification"
```

不得使用：

```text
git commit --amend
git reset --hard
git clean
git checkout .
git restore .
```

---

## 六、最终验证

执行：

```powershell
git status
git log --oneline -3
git branch --show-current
```

最终汇报：

1. 是否替换成功；
2. 新提交编号；
3. 当前分支；
4. 修改了哪些文件；
5. 是否修改了任何 Python 文件；
6. 工作区是否干净；
7. 是否可以把 `CODEX_AUDIT_ONLY_INSTRUCTION_V2.md` 交给 Codex。

完成后停止，不运行训练、不运行推理、不调用 Codex。
