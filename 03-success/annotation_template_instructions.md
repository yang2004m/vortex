# 极光图像预标注：字段说明与AI填写指令

将本文件、annotation_template.json、review_template.json和《标记.md》一起提供给AI，并上传原始图像。JSON不支持注释，因此字段说明独立保存。

## 可直接复制给AI的指令

请根据我上传的单张极光图像填写下列JSON，最终只输出合法JSON，不输出Markdown代码围栏或额外文字。每次只处理当前图片，不使用上一张图片的观察结果。

你生成的是供人工判读的预标注，不是专家真值。只能描述单帧实际可见的光学形态，不得推断运动方向、旋转速度、时间演化、等离子体流场或物理成因。不预设图片中存在涡旋，不把明亮、弯曲或近圆形单独作为涡旋证据。不把局部hook/curl/fold自动等同于涡旋，也不强制所有涡旋必须完整闭合。优先遵守用户另行提供的判读规范。区域类别采用强制二分类：只输出布尔值true或false，不输出第三类别；证据薄弱、连接不清等局限写入双语解释，不作为类别。

## 精细检查要求（填写JSON前执行）

必须遵守《标记.md》的多尺度检查和边界复核流程：先查看未标框整图，再查看覆盖全幅的重叠原生分辨率窗口；对候选结构查看带上下文的原生局部图及2—4倍最近邻放大图。窗口用于搜索，不是固定目标框；跨窗口结构必须联合检查。只有实际查看后才能记录为已检查，不得把生成了局部图或读入了像素等同于视觉判读完成。

逐段检查弧的起止、转折、暗缝、交叉与连接位置，复核每个框四侧的截断、遗漏和多余背景。无法确定时写清具体疑点及所在位置，不用整批共用的泛化描述替代观察；也不因局部信息不清而忽略其余可判读结构。区分涡旋与非涡旋证据；局部细节不明不自动推翻其余可判读证据。

坐标在整幅原图上复核，归一化数值建议至少6位小数，并以《标记.md》的floor/ceil规则转换；检查实际像素框后再定稿。增加小数位不证明像素级准确。矩形框不等于分割掩膜，不得声称逐像素语义分类已完成。

保留原有字段并增加本版模板中的双语和结构化字段；详细检查记录按review_template.json另存为同名_review.json，按《标记.md》第六部分记录程序检查与实际视觉检查。图像副本、说明和review记录保存为独立文件；“最终只输出合法JSON”仅约束结构化标注正文，不免除实际绘框及复核文件的交付。只接受旧字段的严格读取程序需要适配新增字段；已有输出不会因模板更新自动补齐。

## 全部描述的双语规则

所有自然语言内容必须_zh/_en成对，包括观察、原因、结论说明、疑问、错误和未完成原因。先写基于本图的中文，再忠实译成英文；两者位置、事实、区域ID、否定及不确定性必须一致。不得在某个语言版本加入额外的spiral、rotation、core或物理解释。列表两侧等长、同序、一一对应。

坐标、尺寸、ID、布尔值、null、文件名、路径、颜色和机器枚举共用，不为翻译另建一套值。描述不适用或无证据时也需两种语言，例如“无明确证据。”与“No clear evidence.”；没有条目的数组同时填[]。必填文字不能只填一种语言或保留空字符串。模板中的空值仅为占位。

## 本版重点：让解释提供可核验的判别信息

1. description只描述当前局部实际可见的外观与关系，不把类别结论塞进描述。
2. visible_facts按独立事实逐条列出，不强制凑数量，也不将全部事实压成一条长句。
3. supporting_evidence明确哪些观察支持涡旋；新增opposing_evidence明确哪些观察支持非涡旋。没有就双语写无明确证据，不为凑论证补造。
4. structure_relationships指出具体涉及哪两段、哪个位置及可见关系；uncertainties只写尚未解决的关键疑点及其影响，不能两个字段整段复制。
5. explanation须解释为什么综合证据更偏向true或false。写出所选解释相对主要替代解释的依据；证据较弱时明确说明这是有限证据下的最佳预判，不假装确定。
6. 不要求固定正负比例，不把去掉第三类别理解为删除所有疑点。禁止每个区域都套用“This local appearance ... is insufficient ...”之类通用结尾。
7. 不自动把局部连接不清当成非涡旋，也不因发现弯折就自动判true。判断针对研究定义，不能凭目录名称或人类标签倒推。
8. 字段间允许必要的信息复用，但最终解释必须增加判别作用，不能只是description加“Alternative interpretation”。

## 字段作用

| 字段 | 类型与填写者 | 填写要求 |
|---|---|---|
| image_file | 字符串；AI | 上传图片的实际文件名，含扩展名。若无法取得，填空字符串，不编造文件名或本地路径。 |
| human_is_vortex | 布尔值或null；仅人工 | AI始终保留null；人工填写true或false。null仅表示尚未完成二分类审核，不是第三类别；人工暂时不能判断时继续留空，不能硬填负类。 |
| model_regions | 数组；AI | 按可独立判读的局部结构选择区域，不设固定数量上限。正例候选、易混淆负例和不确定结构均可，不只选择涡旋。不要为凑数量创建区域。没有可辨识结构时填[]；空数组不代表人工确认整图为负类。 |
| region_id | 字符串；AI | 按顺序填R1、R2、R3……Rn。同一图内唯一；R1优先放最值得检查的结构，不表示它一定是涡旋。 |
| bbox_xyxy_normalized | 四个数字的数组或null；AI | 格式[x_min,y_min,x_max,y_max]，范围0到1；参照整张原图，左上为(0,0)、右下为(1,1)，x向右、y向下。应满足x_min<x_max、y_min<y_max。紧凑覆盖所描述的完整局部判读结构，仅保留必要边距，不只框最亮部分，也不纳入大片无关背景或合并独立结构。无法可靠估计则填null；模型建议框不是像素级真值。 |
| description_zh | 字符串；AI | 1—3句中文，说明当前区域实际可见的弧段、走向、弯曲、折返、连接或交叉关系。看不清的关系明确写无法确定。以可见事实为主，不用“这是涡旋”代替描述，不写与当前图像无关的通用定义。 |
| description_en | 字符串；AI | 忠实翻译description_zh，保持相同的位置、形态和不确定性，不增加中文未确认的spiral、core、rotation等内容。用于后续区域—文本匹配。 |
| model_is_vortex | 布尔值；AI | 对当前区域作最佳二分类判断，只能填true或false，不得填字符串或null。true表示综合证据更支持符合判读规范的涡旋形态；false表示综合证据更支持非涡旋形态。属于模型预判，不是人工真值。不得仅因未确认连续卷绕就机械填false；解释须比较具体证据及替代解释。 |
| explanation_zh / explanation_en | 成对字符串；AI | 用2—4句形成“关键观察→该观察的判别作用→为何更支持所选类别而非主要替代解释→具体局限”的理由。先中文后忠实英文。不复制description后只追加Alternative interpretation，不用套话代替比较，不编造事实或物理机制。 |

## 新增结构与字段

下表的“成对字符串”指同时具有同名_zh和_en字段；“成对列表”指两种语言的字符串数组同序等长。

| 位置与字段 | 类型 | 填写要求 |
|---|---|---|
| image_size_wh | 两个整数或null | 实际读取的[W,H]，无法取得填null。 |
| image_readability.status | 枚举 | readable / partially_readable / unreadable；正式输出必须选一项。 |
| image_readability.assessment_zh/en | 成对字符串 | 可判读性结论及解释，对应status。 |
| image_readability.influencing_factors_zh/en | 成对字符串 | 对比度、模糊、白亮、遮挡、截断等实际限制，不凭暗区推断云层。 |
| image_readability.has_overlay | 布尔值或null | 是否有框、箭头或文字，无法判断填null。 |
| image_readability.overlay_description_zh/en | 成对字符串 | 叠加标记情况及其影响；未见或无法判断也需双语。 |
| model_regions[].bbox_xyxy_pixels | 四整数数组或null | 同一归一化框经floor/ceil转换后的连续xyxy；不能与绘图另取一套数值。 |
| model_regions[].location_zh/en | 成对字符串 | 结构在原图中的方位。 |
| model_regions[].bbox_scope_zh/en | 成对字符串 | 框内完整局部结构和必要边距；组合框需说明所涉ID与共同观察原因。 |
| model_regions[].visible_facts_zh/en | 成对列表 | 最多4条可见事实，不能混入物理推断。 |
| model_regions[].structure_relationships_zh/en | 成对字符串 | 指明涉及弧段及连续、交叉、分离或无法确定的具体依据。 |
| model_regions[].supporting_evidence_zh/en | 成对字符串 | 支持候选形态的具体证据；没有则双语写无明确证据。 |
| model_regions[].opposing_evidence_zh/en | 成对字符串 | 当前可见的非涡旋支持证据及其判别意义；无明确证据时如实双语说明，不把缺少涡旋证据自动当反证。 |
| model_regions[].alternative_explanations_zh/en | 成对字符串 | 仅说明本区域相关的非涡旋解释。 |
| model_regions[].uncertainties_zh/en | 成对字符串 | 具体疑点、所在位置和缺少的信息；无额外疑点也需双语说明。 |
| whole_image_preassessment.category | 二选一枚举 | 只能填vortex或non_vortex，表示AI对整图的最佳二分类预判；不输出第三类别或用画质代替类别。图像可判读性独立记录。整图须结合全图检查，不按某一个负区域代替整图判断。 |
| whole_image_preassessment.assessment_zh/en | 成对字符串 | 与category一致的整图预判说明。 |
| whole_image_preassessment.basis_zh/en | 成对字符串 | 引用区域ID和具体事实；无区域时不得编造ID。 |
| whole_image_preassessment.alternative_explanations_zh/en | 成对字符串 | 整图主要替代解释及限制。 |
| human_review_focus | 对象数组 | 最多3项，每项有question_zh和question_en，对应同一问题；无条目填[]。 |
| annotation_output.annotated_image_file | 字符串 | 实际生成的副本文件名，未生成时填空并双语说明原因。 |
| annotation_output.drawn_region_ids | 字符串数组 | 实际成功绘制的ID；无则[]。 |
| annotation_output.undrawn_regions | 对象数组 | 不能绘制的区域，每项含region_id、reason_zh和reason_en；无则[]。 |
| annotation_output.region_colors | 对象数组 | 每项region_id和color_hex，对应实际配色；无则[]。 |
| annotation_output.notes_zh/en | 成对字符串 | 原图保留、颜色含义、预标注性质及实际输出限制。 |

## review_template.json使用说明

检查窗口inspection_windows和局部图local_views必须记录实际文件、原图像素范围和visually_inspected；未知或未确认填null，确定未查看填false。observations_zh/en记录实际观察或未执行原因。未生成条目用[]，不能保留W1、L1等示例冒充已完成。

program_checks与visual_checks每项含check_id、status和details_zh/en；status为passed / failed / not_performed / not_applicable。visual_checks的view_ids引用实际窗口或局部图ID；整图检查可用check_id说明并在details中双语记录文件名。程序通过不等于视觉检查已通过。

region_reviews的四侧boundary_checks分别包含status和details_zh/en。connection_uncertainties_zh/en、adjacent_structures_zh/en、combination_box_reason_zh/en需双语；needs_combination_box是共用布尔值或null。没有组合框需求时也双语说明不需要的原因。

uncompleted_items_zh/en是成对列表；limitations_zh/en和final_notes_zh/en是成对字符串。所有复核结论只能填写实际执行的结果。此文件仅记录检查，不改写人工标签。

## 必须保持的一致性

1. 类别仅二分类：区域model_is_vortex使用布尔值true/false；整图category使用字符串vortex/non_vortex；human_is_vortex由AI保留null。禁止输出uncertain、suspicious_uncertain等第三类别。自然语言仍须诚实写明证据局限；uncertainties_zh/en是说明字段，不是类别。
2. 不得替人工填写human_is_vortex。
3. 坐标、中文描述、英文描述和解释应针对同一个区域。一处可独立判读的结构对应一个紧凑框，相邻但独立的结构分别标注，不因数量限制合并为大框；也不为增加数量将同一完整结构切成无意义碎框。多个区域可合理重叠，不重复描述同一结构。只有确实依赖多个弧段关系时才增加组合框，并在description_zh和description_en中说明组合框涉及的区域ID（如有）及共同观察的原因。组合框不替代独立结构的紧凑框。不将图像机械地分为左中右三个区域，不按固定窗口大小或图像比例扩大框。
4. 某区域为false不代表整图为false；其他区域可能存在目标。
5. “连接无法确定”不等于“不连接”，“未确认涡旋”不等于“确认非涡旋”。
6. 亮度饱和、遮挡或投影重叠若未经确认，必须用可能或不确定表述。
7. 没有可辨识区域时model_regions填[]，不生成虚构结构。文件损坏、原图缺失或完全不可判读导致无法负责任地完成任务时，记录为未完成并请求可用原图，不将处理失败强行写成non_vortex，也不伪造完整二分类结果。
8. 若图像有框、箭头或文字，不将叠加标记当形态证据；在相关区域解释中说明其影响。

## 输出模板


{
  "image_file": "",
  "image_size_wh": null,
  "human_is_vortex": null,
  "image_readability": {
    "status": null,
    "assessment_zh": "",
    "assessment_en": "",
    "influencing_factors_zh": "",
    "influencing_factors_en": "",
    "has_overlay": null,
    "overlay_description_zh": "",
    "overlay_description_en": ""
  },
  "model_regions": [
    {
      "region_id": "R1",
      "bbox_xyxy_normalized": null,
      "bbox_xyxy_pixels": null,
      "location_zh": "",
      "location_en": "",
      "bbox_scope_zh": "",
      "bbox_scope_en": "",
      "visible_facts_zh": [],
      "visible_facts_en": [],
      "structure_relationships_zh": "",
      "structure_relationships_en": "",
      "supporting_evidence_zh": "",
      "supporting_evidence_en": "",
      "opposing_evidence_zh": "",
      "opposing_evidence_en": "",
      "alternative_explanations_zh": "",
      "alternative_explanations_en": "",
      "uncertainties_zh": "",
      "uncertainties_en": "",
      "description_zh": "",
      "description_en": "",
      "model_is_vortex": null,
      "explanation_zh": "",
      "explanation_en": ""
    }
  ],
  "whole_image_preassessment": {
    "category": null,
    "assessment_zh": "",
    "assessment_en": "",
    "basis_zh": "",
    "basis_en": "",
    "alternative_explanations_zh": "",
    "alternative_explanations_en": ""
  },
  "human_review_focus": [
    {
      "question_zh": "",
      "question_en": ""
    }
  ],
  "annotation_output": {
    "annotated_image_file": "",
    "drawn_region_ids": [],
    "undrawn_regions": [
      {
        "region_id": "",
        "reason_zh": "",
        "reason_en": ""
      }
    ],
    "region_colors": [
      {
        "region_id": "R1",
        "color_hex": "#ff3030"
      }
    ],
    "notes_zh": "",
    "notes_en": ""
  }
}

上面只有一个区域的结构示例，不表示只能输出一个或三个区域；按实际需要向model_regions追加相同结构的对象。正式输出时应填写所有可填写项；human_is_vortex始终留null，model_is_vortex必须填写布尔值true或false；整图category只能为vortex或non_vortex。原图坐标无法可靠估计时可以保留null；区域不可辨识时用空数组替代示例区域。

## 人工使用说明

人工只需填写human_is_vortex。这个操作仅确认整图标签，不确认区域框、区域描述或模型判断。它们仍为模型生成的弱标注，不能用作未经复核的专家级区域评价真值。保留模型原始判断，不因人工整图标签不同就自动改写描述。
