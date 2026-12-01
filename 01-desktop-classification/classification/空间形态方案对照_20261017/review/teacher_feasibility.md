# 结构伪监督与冻结教师可行性审查

本次实际取得并验证的教师是 **DINOv2 ViT-S/14 (`dinov2_vits14`)**。DINOv3 ViT-S/16 没有取得权重，也没有进行推理或训练。所有新增文件均位于本实验根目录；没有安装或升级 D: 环境包，没有修改原模型、数据或旧实验。

## DINOv3 访问结果

[官方 README](https://github.com/facebookresearch/dinov3#pretrained-models)要求先申请、获准后通过邮件取得权重地址。[官方 Hugging Face 模型 API](https://huggingface.co/api/models/facebook/dinov3-vits16-pretrain-lvd1689m) 实际返回 `gated="manual"`。对[官方权重文件](https://huggingface.co/facebook/dinov3-vits16-pretrain-lvd1689m/resolve/main/model.safetensors)进行无凭证 `HEAD` 请求，实际返回 HTTP 401。本次未申请访问、未接受许可条款、未读取或使用任何凭证、未尝试绕过权限或第三方镜像。

README、LICENSE、公开模型 API 和代码 commit 响应均保存在 `assets/dinov3_access_evidence/`；每个文件来源与 SHA256 记录在 `review/teacher_feasibility.json`。这组证据只证明当前会话无法匿名获取 DINOv3 权重，不代表 DINOv3 永久不可申请。

## 实际取得的公开回退教师

- 官方代码仓库：[facebookresearch/dinov2](https://github.com/facebookresearch/dinov2)。固定代码 commit：`7764ea0f912e53c92e82eb78a2a1631e92725fc8`。
- 官方公开权重：[dinov2_vits14_pretrain.pth](https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth)。SHA256：`b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9`。
- 官方 MODEL_CARD 与 LICENSE 均标明 Apache-2.0。使用无 register tokens 版本，384 维，patch14。只下载所需官方模块与来源材料，没有执行安装脚本。
- `assets/teacher_asset_manifest.json` 逐一记录 20 个 DINOv2 资产文件的来源 URL、字节数、SHA256；代码文件另记 Git blob SHA。加载前检查全部 SHA256；本地 `torch.load(..., weights_only=True)` 后严格匹配 state_dict。运行时无网络、无 torch.hub 调用、无默认模型缓存写入。

已存在环境：Python 3.10.22，torch 2.5.1+cu124，timm 0.6.13，未装 transformers。教师直接使用已检视的官方本地 PyTorch 模块，不依赖 timm 的模型实现或新增软件包。

接口为 `FrozenDinoTeacher(asset_root=ROOT/'assets', device=device, image_size=280)`；构造阶段不加载模型。`forward(normalized_gray)` 返回 `{'dense': FP32[B,384,20,20]}`，仅包含最后 LayerNorm 后的 patch tokens，排除 CLS，完全 detached。教师参数全部冻结，父模块调用 `.train()` 时仍保持 eval。首次延迟加载保留 CPU RNG，避免改变配对实验随机序列。

原灰度预处理已从旧 `补充实验_任务1_2_4_5/code/training.py:148–155` 实查：Resize 440、Grayscale、ToTensor、Normalize([0.5],[0.5])，源文件 SHA256：`d4a845dc5bb7b8dc690f194f613ca0bdd4368c9b5836bb8cb50891169a6eeda8`。教师先反归一化到 [0,1]，整幅双线性抗锯齿缩放 440→280，再复制为 RGB，并使用官方 ImageNet mean=(.485,.456,.406)、std=(.229,.224,.225)。不裁剪视场。280/14=20；patch 中心在原图距左/上边缘 `11+22*i` 像素处，对应零基采样坐标 `10.5+22*i`。

CPU 4 线程、1 张合成连续曲线图验证：输出 [1,384,20,20]、FP32、finite、无梯度、22,056,576 个参数全部冻结；连续两次前向最大绝对差 0，CPU RNG 保持；首次加载加前向约 1.47 秒。未使用 GPU，未训练任何模型。这仅证明资产和接口可运行，不证明极光任务有效。

## soft-clDice 与脊线伪目标

`soft_cldice(pred_probability, target_probability, iterations=10, smooth=1e-6)` 返回标量 **loss**。独立 PyTorch 实现遵循 [clDice 作者官方实现](https://github.com/jocpae/clDice)中的轴向 min-pooling 腐蚀、max-pooling 膨胀及迭代 soft skeleton；以前景 skeleton precision / sensitivity 的调和平均构造损失。固定 target detached，FP32 计算，逐样本汇总后对有效样本平均。不能把这一软代理声称为全局连通性保证。

对于 target skeleton 质量为零的样本（包括全背景），该项不提供拓扑信号，予以排除；全部排除时返回与预测计算图相连的零值和有限零梯度。背景误激活由配套 BCE/Dice 项惩罚。全常量前景也可能没有被该有限迭代方法提取出 skeleton，采用同一约定。要声称真实拓扑监督，需要可信人工前景 mask；本实验没有此类 mask。

`ridge_target(inputs, size=80)` 只读加载旧冻结 `geometry_features.py`，SHA256：`71eded3509a306fd6092e569377b1e3b30fc143ec41ca459bc4edd67c795a4c6`；取 `compute_geometry(inputs,patch_size=22)['full'][:,0:1]` 后双线性缩放到 80，得到 detached FP32 自动脊线概率。没有逐图 min/max、类标签、框或 mask。该目标可能遗漏暗弱/宽结构、受到边界及交叉线影响；它是亮脊线自监督目标，不能据此报告真实涡旋拓扑改善。

`test_structure_supervision.py` 的 10 项 CPU 行为测试全部通过，涵盖断裂路径修复、空预测、空目标、无拓扑背景样本不稀释有效样本、有限非零梯度、target detached、soft skeleton、输入验证、冻结教师延迟加载和常量图无伪脊线。合成路径完整/断裂/部分修复 loss 分别为 0、0.111111、0.020408。详细机器可读结果见 `review/teacher_feasibility.json`。
