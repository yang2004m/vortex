# 外部资产及许可

这些资产只支持本次有界可行性实验，不代表已做大规模基础模型训练。完整可追溯清单为 `asset_manifest.json`；下载请求、HTTP Range、失败与中断记录在 `evidence/network/download_log.json`。原始下载 bytes 和本地 SHA256 均保留。

## DINOv2 通用视觉教师

- 官方仓库：<https://github.com/facebookresearch/dinov2>。
- 固定代码提交：`7764ea0f912e53c92e82eb78a2a1631e92725fc8`。
- 模型：`dinov2_vits14`，ViT-S/14，384维。
- 权重 SHA256：`b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9`。
- 许可：Apache-2.0；保留原始 `LICENSE`、`MODEL_CARD.md`、`README.md`。
- 从旧实验的20项已签名资产逐项校验后原样复制，再对新副本逐项验签；原官方代码未修改。`teacher_asset_manifest.json` 原样保留。

离线加载方式：

```python
import json, sys, torch
from pathlib import Path
assets = Path("assets").resolve()
m = json.loads((assets / "teacher_asset_manifest.json").read_text(encoding="utf-8"))
sys.path.insert(0, str(assets / m["code_directory"]))
from dinov2.hub.backbones import dinov2_vits14
teacher = dinov2_vits14(pretrained=False)
teacher.load_state_dict(
    torch.load(assets / m["weights"], map_location="cpu", weights_only=True),
    strict=True,
)
teacher.eval()
```

构建时保留官方默认 `img_size=518`，以便原位置嵌入权重严格加载；实际输入尺寸可以是14的倍数。RGB归一化为 ImageNet mean `[0.485,0.456,0.406]`、std `[0.229,0.224,0.225]`。输出 `forward_features(x)["x_norm_patchtokens"]`；224×224输入输出 `(N,256,384)`，280×280输入对应20×20 token网格。CPU实测记录在 `../review/assets_probe_dino_cpu.json`，未使用GPU、未安装依赖。

## Galaxy Zoo 2 小样本

- 发布者原始版本：<https://zenodo.org/records/3565489>，DOI `10.5281/zenodo.3565489`。
- 许可：CC BY 4.0；原始API metadata与README保存在 `external/galaxy_zoo2/`。
- 署名：Willett et al. (2013), Galaxy Zoo 2; image release doi:10.5281/zenodo.3565489。
- 抽样：原ZIP顺序前32个真实JPEG/PNG成员，排除AppleDouble `._` 侧文件；未按外观或类别筛选，是便利小样本，不能声称代表全集或32张都是螺旋。
- `external/galaxy_zoo2/images` 保留原始JPEG bytes，每图原ZIP CRC32和本地SHA256核验。
- 未获取分类表、旋臂mask或极光框。全部用于无标签外观/一致性学习或诊断，分类标签和自动弧提取不能当作涡旋空间真值。

## Digital Typhoon 原始小样本

- 官方发布：<https://agora.ex.nii.ac.jp/digital-typhoon/dataset/V3/index.html.en>。
- 版本：V3-2025.R2，WP-1（西北太平洋红外通道1）。
- 许可：CC BY 4.0，官方许可页面原始HTML保留。
- 署名：Digital Typhoon Dataset (National Institute of Informatics), doi:10.20783/DIAS.664。
- 预定抽样：在原WP-1.zip字节位置0、1/4、1/2、3/4之后，取得首8个合法HDF5图像成员，共32个；不按外观筛选，是按归档位置聚集的便利样本，不能当成独立事件均匀采样。实际成功数量及任何pending以manifest为准。
- `raw_hdf5` 保留原始HDF5 bytes，ZIP CRC32和本地SHA256核验。不下载完整约59GB归档，也不声称核验了完整归档的官方SHA。
- 当前指定解释器缺少h5py。遵照本任务不改依赖的约束，若缺少该模块，原始HDF保留但解码标为pending，不能作为已可用PNG或已核验像素值。未安装任何包。
- 图像原语义是按最佳路径位置居中的校准红外亮温观测，未提供或伪造旋臂mask、极光框或旋转中心标签。不能把所有裁剪中心教成极光目标。

## 限额与完整性

每源最多64图，全部网络 payload 总额不超过256MiB。完整3.35GB星系ZIP与约59GB台风ZIP均未下载；只按明确HTTP Range提取成员。成员数据用ZIP CRC32与本地SHA256校验；由于不下载整个归档，**完整归档摘要未核验**。网络读取中断时将整个请求长度保守计入预算，失败记录不删除。所有数据公开无需登录、授权账户或付费。

使用 `D:\CodexEnvs\classification\python.exe -B code/prepare_assets.py --copy-teacher --cpu-check` 可复查离线教师；重新执行获取会复用已验签网络缓存，不修改原图bytes。正式训练冻结资产后不要再次执行获取命令，以免更新取证时间和manifest。
