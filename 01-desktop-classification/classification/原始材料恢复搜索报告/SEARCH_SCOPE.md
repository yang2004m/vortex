# SEARCH_SCOPE.md — 搜索范围记录

## 版本信息

- 搜索日期：2026-07-16
- 搜索性质：第一轮快速搜索（只读）
- 执行会话：独立只读恢复搜索任务

---

## D盘实际扫描目录

### D:\Study（已扫描）

| 子目录 | 状态 | 备注 |
|--------|------|------|
| `D:\Study\classification` | 部分扫描 | 排除.git、data、审计报告、原始材料恢复搜索报告 |
| `D:\Study\P2论文` | 已扫描 | PPCAM论文草稿、投稿记录、实验记录xlsx |
| `D:\Study\Elsevier` | 已扫描 | LaTeX转换稿、论文源文件 |
| `D:\Study\Elsevier_backup_20260713_132112` | 已扫描 | Elsevier备份 |
| `D:\Study\TS-CAM` | 已扫描 | 主要实验目录，含训练日志、checkpoint、消融实验 |
| `D:\Study\TS-CAM-master` | 已扫描 | TS-CAM原始代码库，含关键数据集(5475_aurora, new_aurora) |
| `D:\Study\极光论文` | 已扫描 | 参考论文PDF |
| `D:\Study\academic-research-skills` | 已扫描 | 与PPCAM无关（学术研究技能项目） |
| `D:\Study\balabala` | 已扫描 | 与PPCAM无关 |
| `D:\Study\浩楠` | 已扫描 | 论文留底压缩包 |
| `D:\Study\可投期刊` | 未深入 | 非优先 |
| `D:\Study\大论文参考` | 未深入 | 非优先 |
| `D:\Study\培` | 未深入 | 非优先 |
| `D:\Study\第7组...` | 未深入 | 非优先 |

### D:\数据集（已扫描）

| 子目录 | 状态 | 备注 |
|--------|------|------|
| `D:\数据集\all_data_0304` | 已扫描 | 按日期组织的极光数据子目录(N20031221G-N20040118G) |
| `D:\数据集\图片数据集` | 已扫描 | VOC格式数据集 |
| `D:\数据集\波纹极光弧` | 已扫描 | VOC格式，波纹极光弧 |

### 其他D盘目录

| 目录 | 状态 |
|------|------|
| `D:\Study.zip` (classification.zip) | 已列出内容（项目压缩包备份） |

### 排除的目录

- `D:\anaconda` — Python环境
- `D:\pycharm` — IDE
- `D:\Program Files(x86)` — 系统程序
- `D:\GameVideos`, `D:\WeGameApps` — 游戏
- `D:\$RECYCLE.BIN`, `D:\System Volume Information` — 系统
- `D:\baiduwangpan` — 网盘
- `D:\360安全浏览器下载` — 浏览器下载

---

## F盘实际扫描目录

### F:\Aurora_data（已扫描）

| 子目录 | 状态 | 备注 |
|--------|------|------|
| `F:\Aurora_data\fanglolo` | 已扫描 | 9977张图片，含automatic_label(JSON)、bbox.py、bw/、bw2/ |
| `F:\Aurora_data\总极光数据_38044` | 已扫描 | 38044张原始极光、分割后极光、检测结果、骨架 |
| `F:\Aurora_data\涡旋小论文_matlab` | 已扫描 | MATLAB脚本、Alllabel2003_38044.txt |
| `F:\Aurora_data\涡旋小论文实验` | 已扫描 | my_dataset(positive/negative)、检测结果 |

### F:\（其他目录）

| 目录 | 状态 | 备注 |
|------|------|------|
| `F:\compare_result` | 已扫描 | cam0(空)、cam1(1236张CAM图) |
| `F:\experient_results` | 已扫描 | block1/block2/outputs/good_for_val(104张)/query_imgs |
| `F:\the_final_fold` | 已扫描 | 18366张极光原图 |
| `F:\the_final_fold2` | 已扫描 | 71048张极光原图 |
| `F:\train_data(real)` | 未深入 | 待第二轮 |
| `F:\new_val_datas` | 未深入 | 待第二轮 |
| `F:\gw` | 未深入 | 疑似不相关 |
| `F:\academic-research-skills` | 未深入 | 待第二轮 |
| `F:\360Downloads` | 未深入 | 待第二轮 |
| `F:\BaiduNetdiskDownload` | 未深入 | 可能含下载的压缩包 |

### 排除的目录

- `F:\Program Files (x86)` — 系统程序
- `F:\SteamLibrary`, `F:\WeGameApps` — 游戏
- `F:\MyDrivers` — 驱动
- `F:\MultiMediaOpt` — 多媒体

---

## 扫描统计

| 项目 | 计数 |
|------|------|
| D:\Study 扫描文件/目录数 | ~156,983 |
| F:\Aurora_data 扫描文件/目录数 | ~232,224 |
| F:\compare_result 文件数 | 1,239 |
| F:\experient_results 文件数 | 1,607 |
| F:\the_final_fold 图片数 | 18,366 |
| F:\the_final_fold2 图片数 | 71,048 |
| 发现的checkpoint文件数（D盘） | ~70+ |
| 发现的压缩包数 | 12 |

---

## 第一轮搜索方式

- 列出目录结构（find/ls）
- 按名称搜索关键文件和文件夹
- 记录文件大小和修改时间（通过 `ls -la` 和 `find`）
- 统计图片目录中图片数量（`find | wc -l`）
- 列出压缩包内部文件清单（`unzip -l`），未解压
- 对小型文本和脚本搜索关键词（`grep`）
- 对checkpoint仅记录路径和大小，未加载模型
