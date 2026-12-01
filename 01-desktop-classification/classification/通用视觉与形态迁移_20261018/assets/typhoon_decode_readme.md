# 台风原始样本解码补充

此补充只增加新项目内的vendor、解码脚本及派生PNG。原 `asset_manifest.json`（SHA256 `c442ff8e187ab0465e30bc8bc4ac04b70fdceae39a55747b0edafec9114a3e6e`）和32份原始HDF5均未修改。正式输入以 `typhoon_decode_manifest.json` 的 `records` 为准，按 `training_eligible` 筛选。

## 环境及来源

系统已有的h5py3.11属于Python3.12，无法直接给指定Python3.10加载。它仅用于一次只读元数据交叉检查。

随后使用官方PyPI `h5py==3.10.0` 的CPython3.10 Windows AMD64 wheel，下载保留在 `wheels/`。官方发布SHA256与本地一致：

`93dd840bd675787fc0b016f7a05fc6efe37312a08849d9dd4053fd0377b1357f`

来源：<https://pypi.org/project/h5py/3.10.0/>；许可BSD-3-Clause。原PyPI JSON、wheel、pip失败和成功日志、本地pip启动器均保留。安装仅采用 `--no-deps --no-index --no-compile --target vendor`，指定D盘环境没有安装或升级包，NumPy仍为1.23.5。pip本地启动器只在当前进程跳过与下载无关的Windows MIME注册表发现，未修改系统或标准库文件。

## 数据和固定映射

32个HDF5均为 `Data` 数据集，512×512、float64、全部有限值；每份均具有 `long_name=Brightness temperature`、`units=K (kelvin)`。数据本身和元数据保留。

采用同一个固定物理温度范围180–330 K，越冷越亮：

```text
uint8(rint(255 × clip((330 − temperature_K) / 150, 0, 1)))
```

该范围是本实验预先选择的宽温度显示范围，并非声称是发布者推荐归一化。不使用逐图minmax。先得到512×512灰度三通道PNG，再用固定Pillow LANCZOS生成224×224PNG。两种尺度均逐像素重算核验。

这32图来自少数台风事件的聚集便利样本，不代表全集；其中包含未形成清晰螺旋的云团。全部只用于无标签外观/一致性适配，不提供极光类别、目标框、旋臂mask或目标中心真值。

## 已排除的一项质量异常

`2017090215-201716-HMW8-1.h5` 出现14725个恰为130 K的像素（占5.62%），触及图像边缘；在固定映射图中表现为顶部白色楔形。其正式缺测含义尚未从发布者元数据确认，因此只标记“疑似覆盖/缺测边界”。

root已在模型训练前同意该图 `training_eligible=false`。原HDF、512/224PNG和contact全部保留，未修补或替换像素。其余31项 `training_eligible=true`。其他图少量低于180 K的云像素只记录显示截断统计，不据此排除。

## 复查

```text
D:\CodexEnvs\classification\python.exe -B code/decode_typhoon.py --verify
```

此命令只读核验冻结原资产、wheel/vendor签名及32组原始HDF、512/224PNG，并重算所有派生像素，不使用GPU。图像QA记录位于 `review/assets_probe_typhoon_visual.json`。原草稿contact及原草稿manifest保留，最终contact已修正行标题重叠。
