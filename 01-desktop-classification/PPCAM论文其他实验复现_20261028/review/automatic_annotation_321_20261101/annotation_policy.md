# 321图自动候选标记规则（待用户审查）

日期：2026-11-01，Asia/Shanghai。用户授权全部321图自动候选，先展示20图。原图、旧人工记录、模型输出与训练保持不改；新建议只存本目录。

## 工作对象与语义

候选目标为**局部可见回卷/卷入单元**：包含构成此单元的弯臂、回钩/折返端和局部中心/凹部，使用紧致原图xyxy框。亮带相连不意味着整条跨图长弧都属于同一实例；光晕和无关尾部不随意包入。框包含可见结构，不补造视野外形态。

S型不是必要或充分条件。可清楚追踪的复合S可作一个候选；相邻两弯的同一性不明时保留歧义，不随意合并/拆分。普通长弧、波浪、亮点或圆光晕不只凭弯曲/明亮/闭合判为涡旋。单回钩可能有形态意义，但不能一概确诊。以上是本轮操作定义，不是文献提供了唯一的检测框标准。

饱和、暗弱、边缘截断、叠弧连接不可辨、目标定义或边界不明：status=uncertain；可提供suspected候选框并明确疑点。没有明显回卷但图像可辨时可作no_target_suggested；这不是人工负例确认。

静态形态不能证明实际旋转、流速、涡量或形成机制。clear表示可见形态清楚，非物理确诊或校准概率。所有候选最终由用户审查；不生成正式定位F1、TP/FP/FN或训练Gold。

## 视觉工作要求

逐张通过view_image看未经标记的原图，核全幅；批量一次最多4—6张，每张在输出旁标识index和ID。不得凭文件名、旧框或现有模型预测猜标。不能用简单亮度阈值代替语义读图，也不强制每图出框。旧source_reference不得用于首轮标记。

原图440×440，坐标为原图连续像素xyxy，左上原点、不加1面积；0≤x1<x2≤width，0≤y1<y2≤height。每个候选尽量覆盖同一完整可见回卷单元，保留适量可见边界，不把整条长光带当局部目标。可以多框，不能先验只答一个。

只写所分配proposals分片文件。每20图生成一个独立批次文件，顶层records。每项保存image_id/index/source_sha256/status/boxes/notes；boxes为[{xyxy:[...],label:'auroral_vortex',certainty:'clear'或'suspected',note:'可见依据/疑点'}]。full_image_complete_approved一律false，annotation_origin='assistant_visual_proposal'，user_review_status='pending'。

status枚举：candidate（至少一clear候选）、uncertain（歧义，可有suspected框）、no_target_suggested（未见明确目标，仍待用户）。notes用1—2句简短中文，既写可见依据，也明确不能确定的内容。

原图SHA和ID由盲标manifest绑定。作业记录须如实保存实际查看的范围与方法；不称独立人类专家或已验收真值。文献来源另见literature；规则仍待用户确认。
