# 本地候选框审查

正式服务只绑定 `127.0.0.1`，不需要第三方包、账号或外部服务。启动入口：

```powershell
python "C:\Users\DeepLearningGroup\Desktop\classification\PPCAM论文其他实验复现_20261028\review\automatic_annotation_321_20261101\code\review_server.py" --port 7957
```

然后在浏览器打开 <http://127.0.0.1:7957/>。默认读取同一审查根目录的 `data/manifest.json` 和动态新增的 `proposals/*.json`。可用 `--root <审查根目录>` 指定独立数据目录。

## 审查操作

- 默认进入首批20张。可切换全部、待审/待补查、不确定，或按原清单编号前往。
- 默认显示候选框；点击选择框，拖动移动，拖动八个控制点调整大小。“＋画框”用于补框，右侧可修改原图坐标、清晰程度与备注。
- “对照原候选”用蓝色虚线显示原始建议；“重新载入原候选框”可重新开始当前编辑。候选始终保留。
- “接受当前框”只确认当前框。“整图已查漏”必须单独勾选；修改框后会取消该勾选。
- “确认无目标”需要明确确认，会清空当前编辑框，保留原候选。未见目标建议、空框或尚未审查都不会自动确认负例。
- “看不清/待定”及疑似框始终保留为待审。可先保存，再继续复核。
- 点击“保存本图审查”或按 Ctrl+S。切图、离开页面前会提示未保存的修改。左右方向键可切图，Delete删除选中框。

## 独立保存与导出

每次保存只创建 `human_reviews/<id>/revision_NNNN.json`，并追加 `human_reviews/journal.jsonl`。记录包含原图SHA、候选文件/记录指纹、原候选快照、版本、审查时间、审查者、改动与人工结论。先前审查文件以独占创建保护，不能覆盖。

保存时会复核原图实际内容、候选版本和上一版人工审查；发现变化会要求刷新，避免保存到错误版本。图片接口只接受本次清单内的图片ID，不能按任意文件路径读取。

“导出已完成结果”生成一个独立下载JSON，且只包含每张图片**最新**一版符合以下条件的人工记录：

1. 人工明确判定有目标，至少一个框，所有框均清晰，且已勾选整图查漏；或
2. 人工明确确认无目标，框为空，且已勾选整图查漏。

同时检查原图SHA。未审、待定、疑似、尚未整图查漏的记录不会进入该JSON。没有合格记录时下载结果为空，不会制造“已批准”图片。

## 合成验证

运行：

```powershell
python "C:\Users\DeepLearningGroup\Desktop\classification\PPCAM论文其他实验复现_20261028\review\automatic_annotation_321_20261101\ui\tests\test_review_server.py"
node "C:\Users\DeepLearningGroup\Desktop\classification\PPCAM论文其他实验复现_20261028\review\automatic_annotation_321_20261101\ui\tests\test_geometry.mjs"
```

18项合成服务测试通过，覆盖完整审查资格、无目标显式确认、待定不当负例、版本追加、旧版本不覆盖、最新版本降级后退出导出、原图/候选变更拒存、冲突候选、边界坐标、白名单图片接口、同源保护与下载。16项坐标断言通过，覆盖适应、缩放、滚动、留白映射、反向画框、边界限制、移动和缩放。主界面JavaScript语法检查通过。结果见 `tests/validation_result.json`。

独立浏览合成示例的可选命令：

```powershell
python "C:\Users\DeepLearningGroup\Desktop\classification\PPCAM论文其他实验复现_20261028\review\automatic_annotation_321_20261101\ui\tests\test_review_server.py" --serve-fixture --port 17957
```

此命令仅使用 `ui/synthetic_fixture`，页面会明确标出“合成样例”，不属于真实321张结果。浏览器试验受到子任务浏览环境限制，测试端口未能连接，因此**未完成真实浏览器交互核验**。服务端同进程HTTP测试已完成；正式服务由主任务统一启动后进行页面检查。

本实现阶段没有启动正式7957服务，没有创建真实图片的人类审查、批准或导出记录，也没有修改原图、机器候选、旧标注库或训练数据。
