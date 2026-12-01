第2次CPU准备检查：meta模型验证器把普通注意力模块的float scaling当成LoRA的dict scaling。
TypeError发生在meta参数校验，无前向、无优化、无生成。修正验证器，仅检查dict形式的LoRA scaling。
没有改变模型配置、目标rank或缩放系数；当前B任务不受影响。
