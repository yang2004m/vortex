# Aurora-tscam全量推理结果

共5475张原图，使用Qwen3-VL-Embedding-2B提取2048维特征，再由已训练MSP A7和D8五折seed0模型均值打分。候选尺度64/110/176像素，步长为半个尺度，经视场过滤和IoU 0.3 NMS，最多保存Top-5。分数不是概率；本次不设置拒检阈值，不据此给所有图片判为涡旋。

- predictions.json：两模型全部输出框、分数、图片来源及可视化路径。
- features_index.json：原图全局索引、特征分片和字段定义。
- full_image_features.npy：(5475,2048)，float32、L2归一化的整图特征。
- features/shard_*.npz：原图和全部候选区域特征、坐标、图片索引、两模型五折分数及均值。均为float32特征，可用allow_pickle=False读取。
- boxed/MSP、boxed/D8：两模型的Top-5框叠图，原图不修改。
- local_verification.json、output_file_checksums.json：完整性核验和每分片SHA256。

```python
import numpy as np
z = np.load('features/shard_0000.npz', allow_pickle=False)
print(z['full_image_features'].shape)
image_index = z['image_indices'][0]
mask = z['candidate_image_index'] == image_index
patch_vectors = z['candidate_features'][mask]
patch_boxes = z['boxes_xyxy'][mask]
```

5475张图片可能包含历史训练数据；本次是全量推理，不是新留测集的准确率评估。
