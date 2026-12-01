# 独立 M1 回执：等待实施定稿

## 范围

已只读检查 `protocol.json`、三个说明/建模文件，以及当前 `model.py`、`losses.py`、`synthetic.py`、`data_io.py`、`run_experiment.py`、`runtime.py` 和数据准备接口。未改动权威输入、配置或代码，未占 GPU。

## 输入快照

完整路径、字节数、SHA-256 记录在同目录 `m1_acceptance.json` 的 `input_snapshot`。该轮 JSON SHA 为 `de8186be1bf558deb2f62c0c20282b379e8fde46397c965802610287731b7c7f`。

## 状态

**BLOCKED：等待实施文件和外部清单定稿后的正式复验。** 此状态不代表方向失败，不批准长训练。作者已明确说明当前 runner/清单仍在修改，因此不把实施中接口直接当成最终缺陷。

## 证据与发现

- 四臂结构相同、G 仅控制辅助几何监督、共同合成定位监督、A0/A1 等量重建样本替换，在合同上已明确。共享解码器同时供重建和定位使用，编码器 no-grad/eval/frozen，模型接口与该限定一致。
- 坐标为可见框中心、连续 xyxy，推理绝对 sigmoid、固定阈值与 NMS；历史 39/45 和 40 非专家负图不选任何设置；预算与基线配对复核均已写入合同。
- 首次读取时 `synthetic_batch` 无跨族过滤，随后读取已见 `family_sample` 的全目标族拒采；等待最终来源 SHA 及 runner 调用路径核验。
- 首次读取时 `create_binding` 把全部 data 元数据当路径，随后读取已见 manifests 专用 fallback；等待最终来源 SHA 核验。
- **P1 待核**：external 的域名和数量接口仍在修改。作者说明最终 GZ32 + Typhoon31，并排除一个缺测样本。runner 当时仍要求 Typhoon32，prepare_data 当时域名另有不同；最终清单、统计及严格读取必须一致，不得静默替代。
- 合成270度标准已限定为狭窄程序概念；少量真实空间监督仍缺数据，当前结果只能是合成监督到真实历史图的迁移诊断。

## 返工与复验

作者提供定稿 protocol/code SHA 后，本审查者原身份继续只读复验。完整 M1 通过也不替代 P1 的真实数据清单、非零共享梯度、mask 无泄漏、配对微批损失及权重严格重载检查。正式长训仍须 M1 与 P1 同时 PASS。
