from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
from PIL import Image

ROOT = Path(__file__).resolve().parent
font_manager.fontManager.addfont("C:/Windows/Fonts/msyh.ttc")
font_manager.fontManager.addfont("C:/Windows/Fonts/msyhbd.ttc")
plt.rcParams.update({"font.family": "Microsoft YaHei", "svg.fonttype": "none"})

W, H = 2400, 3320
fig = plt.figure(figsize=(20, H / W * 20), facecolor="#f8fafc")
ax = fig.add_axes([0, 0, 1, 1], xlim=(0, W), ylim=(H, 0))
ax.axis("off")

INK, MUTED, LINE = "#142935", "#425969", "#515f73"
WHITE, LIGHT = "#ffffff", "#e7edf2"
E, E_BG = "#18675a", "#eaf6f0"
Q, Q_BG = "#234e82", "#eaf1fa"
D, D_BG = "#60448b", "#f1ecf8"
N, N_BG = "#884520", "#fbf1e7"

LEFT, MID, RIGHT, CW = 76, 850, 1624, 700
L, M, R = [x + CW / 2 for x in (LEFT, MID, RIGHT)]
AW = RIGHT + CW - LEFT


def label(x, y, value, *, size=14.4, color=INK, bold=False, align="left"):
    ax.text(x, y, value, fontsize=size, color=color, fontweight="bold" if bold else "normal",
            ha=align, va="top", zorder=5)


def frame(x, y, w, h, *, fill=WHITE, edge=LIGHT, radius=15, width=1):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={radius}",
                                fc=fill, ec=edge, lw=width, zorder=2))


def block(x, y, w, h, title, lines, *, fill=WHITE, edge=LIGHT, accent=INK,
          title_size=19.2, size=14.4, gap=30):
    frame(x, y, w, h, fill=fill, edge=edge)
    label(x + 23, y + 16, title, size=title_size, color=accent, bold=True)
    for index, line in enumerate(lines):
        label(x + 23, y + 54 + index * gap, line, size=size, color=MUTED)


def line(points, color=LINE, *, dashed=False, width=1.7, arrow=True):
    dash = (0, (4, 4)) if dashed else "-"
    if len(points) > 2:
        ax.plot(*zip(*points[:-1]), color=color, lw=width, ls=dash, zorder=3)
    if arrow:
        ax.add_patch(FancyArrowPatch(points[-2], points[-1], arrowstyle="-|>",
                                     mutation_scale=15, color=color, lw=width, ls=dash,
                                     shrinkA=0, shrinkB=1, zorder=4))
    else:
        ax.plot(*zip(*points[-2:]), color=color, lw=width, ls=dash, zorder=3)


def section(y, title, desc):
    label(LEFT, y, title, size=27, bold=True)
    label(LEFT, y + 49, desc, size=15, color=MUTED)


def band(x, y, title, color):
    frame(x, y, CW, 63, fill=color, edge=color)
    label(x + 24, y + 12, title, size=19.5, bold=True, color=WHITE)


label(LEFT, 52, "极光涡旋识别训练与推理全流程", size=49, bold=True)
label(LEFT, 143, "五视图输入　·　Embedding 正反例检索　·　Instruct 整图二分类　·　DINO 最高分单框",
      size=21, color=MUTED)
label(LEFT, 196, "拟改造方案　|　复用现有模型权重作为起点，整图二分类头与检索融合仍需训练和验证",
      size=16, color=Q, bold=True)

section(268, "一　共享数据与五视图生成", "先对原始帧分组，再生成模型输入。所有派生窗口和裁图都继承原图的集合归属。")
block(LEFT, 360, CW, 246, "原始观测和人工标注", [
    "输入　极光原图、观测日期、时刻与事件 ID",
    "帧级监督　至少一个确认涡旋 → 正例",
    "完整复核且确认无涡旋 → 负例",
    "框级监督　涡旋框 [x0, y0, x1, y1]",
    "输出　完整标注帧清单、原图哈希和真值框",
])
block(MID, 360, CW, 246, "划分训练、验证和测试", [
    "输入　逐帧标签、框、日期与原始图像指纹",
    "按观测日期隔离，绑定同一时刻的各处理版本",
    "训练集学习参数并建图库，验证集选择阈值和权重",
    "测试集在配置锁定后运行",
    "输出　训练、验证、测试清单及训练参考图库",
])
frame(RIGHT, 360, CW, 246)
label(RIGHT + 23, 376, "生成整图与四个重叠象限", size=19.2, bold=True)
label(RIGHT + 23, 415, "输入　同一张 440 × 440 原图", size=14.4, color=MUTED)
label(RIGHT + 23, 449, "按 45%／55% 的边界裁四个角", size=14.4, color=MUTED)
label(RIGHT + 23, 483, "相邻象限重叠 44 px", size=14.4, color=MUTED)
label(RIGHT + 23, 517, "输出　原图、四个窗口与各自偏移", size=14.4, color=MUTED)
label(RIGHT + 23, 551, "依据偏移把局部框映射回原图", size=14.4, color=MUTED)
sample = ROOT.parent / "data_last/images/h_N20040202G195312_ccc124b3723d/original.jpg"
with Image.open(sample) as src:
    thumb = src.convert("RGB").resize((170, 170))
sx, sy, s = RIGHT + 492, 410, 166
ax.imshow(thumb, extent=(sx, sx+s, sy+s, sy), zorder=3)
for x0,y0,x1,y1,color in [
        (0,0,.55,.55,"#61d9e0"), (.45,0,1,.55,"#fcc66d"),
        (0,.45,.55,1,"#e4b4ff"), (.45,.45,1,1,"#a4f2a8")]:
    ax.add_patch(Rectangle((sx+x0*s, sy+y0*s), (x1-x0)*s, (y1-y0)*s, fill=False,
                           ec=color, lw=1.3, zorder=4))
line([(LEFT+CW, 480), (MID, 480)])
line([(MID+CW, 480), (RIGHT, 480)])

section(660, "二　离线训练与权重产物", "Embedding 先训练与建库。Instruct 分类头学习整图表示和检索特征的联合判别。DINO 使用真值框独立训练。")
band(LEFT, 753, "E　Qwen Embedding　形态检索", E)
band(MID, 753, "Q　Qwen Instruct　整图判别", Q)
band(RIGHT, 753, "D　Grounding DINO　目标定位", D)

train_y = (844, 1039, 1234, 1429)
train_h = 170
training = [
    (LEFT, L, E, E_BG, [
        ("构造正反例三元组", [
            "输入　训练集中的带标签整帧、人工裁图与局部窗",
            "一条记录　查询、跨日期同类正例、形似反例",
            "优先用折返、邻弧等难反例，区分整图与局部配对",
            "输出　图像三元组与训练、验证配对清单",
        ]),
        ("微调共享编码器", [
            "初始化　Qwen3-VL-Embedding-2B 与已有 LoRA",
            "输入　查询、正例、反例，分别编码并归一化",
            "优化　让正例余弦相似度高于反例",
            "输出　Embedding LoRA 与分尺度检索评估",
        ]),
        ("构建训练参考索引", [
            "输入　训练集正例、负例与微调编码器",
            "整图查整图库，局部查相近尺度图库",
            "过滤查询自身、同拍摄时刻、日期与已知同事件",
            "输出　训练图库索引、参考 ID 和检索结果",
        ]),
        ("固定特征接口", [
            "每个视图取两类各自最高相似度 s+、s−",
            "记录差值 Δ=s+−s−，保留参考编号与分数",
            "产物 E　LoRA、索引、特征定义及缺失值规则",
            "供训练与推理的 Instruct 分类头使用",
        ]),
    ]),
    (MID, M, Q, Q_BG, [
        ("构造帧级分类样本", [
            "输入　完整原图 + 固定整图判断提示",
            "人工标签 y∈{非涡旋, 涡旋}，每帧只有一个",
            "同步生成 E 的五视图正反检索数值特征",
            "输出　整图、帧标签、检索特征三者一一对应",
        ]),
        ("学习整图视觉表示与分类头", [
            "初始化　Qwen Instruct 与已有 LoRA 权重",
            "提取固定位置隐藏向量 h，拼接检索特征 e",
            "Linear([h; e]) 输出两个类别分数",
            "帧级交叉熵，先冻结主干训分类头，再验证联训",
        ]),
        ("验证 Embedding 的增益", [
            "在相同验证集比较仅整图表示与检索特征融合",
            "比较涡旋图召回、非涡旋图误放行和概率分布",
            "按预先定义的验证目标选择阈值 τ 与权重",
            "输出　锁定的分类头、概率阈值和预处理设置",
        ]),
        ("导出整图分类器", [
            "产物 Q　底模／LoRA、二分类头及阈值 τ",
            "保留固定提示、图像缩放、隐藏向量提取位置",
            "推理输出　两个类别分数与整图涡旋概率",
            "每帧分类一次，判决控制 DINO 是否运行",
        ]),
    ]),
    (RIGHT, R, D, D_BG, [
        ("构造整图和窗口定位监督", [
            "输入　五个视图、人工涡旋框与固定英文短语",
            "把完整可见的真框转换成对应窗口坐标",
            "完整确认无目标的视图赋空框，跳过切断的真框窗",
            "输出　图像、短语、框坐标和目标列表",
        ]),
        ("微调文本条件检测器", [
            "初始化　已有微调 DINO 权重，先做五视图基线",
            "如继续适配，沿用冻结图像骨干和文本编码器方案",
            "输入　视图和短语，优化模型原生检测损失",
            "输出　检测器检查点及框、分数的评估记录",
        ]),
        ("用验证集选择定位权重", [
            "五视图候选全部换算回原图后统一排序",
            "主要指标　最高分框是否命中任一真框",
            "IoU ≥ 0.50 计命中，同时保留逐窗候选诊断",
            "输出　入选检测器、固定短语和视图配置",
        ]),
        ("导出定位器", [
            "产物 D　检测器参数、处理器和 tokenizer",
            "固定整图与四象限的裁剪比例及输入尺寸",
            "推理输出　每个视图的候选框和文本匹配分数",
            "与整图分类头的概率分别记录",
        ]),
    ]),
]
for x, center, color, fill, items in training:
    for i,(title, lines) in enumerate(items):
        y = train_y[i]
        block(x, y, CW, train_h, title, lines, fill=fill, accent=color, gap=27)
        line([(center, 816 if i == 0 else train_y[i-1]+train_h), (center, y)], color)

line([(LEFT+CW, 1495), (809, 1495), (809, 927), (MID, 927)], E, dashed=True)
label(LEFT + 12, 1621, "实线为执行或数据流。绿色虚线为训练索引特征进入 Q 的分类样本。", size=14, color=MUTED)

section(1712, "三　单张原图推理与输出规则", "装载训练产物 E、Q 和 D。两个分支先为整帧分类提供信息，只有分类通过才触发五视图检测。")
block(LEFT, 1803, AW, 114, "读取待测整帧并准备五个视图", [
    "输入　原图、帧编号、日期或事件信息　　输出　整图 + 四个重叠象限，保存每个窗口在原图中的坐标与尺寸",
], size=15)

block(LEFT, 1969, CW, 171, "E  五个视图进行正反检索", [
    "输入　整图、四个象限、微调编码器与训练索引",
    "分别编码后，在相应尺度内独立查正例和形似反例",
    "执行同源排除并保存每路的参考 ID 和排名",
    "输出　各视图的参考卡与相似度",
], fill=E_BG, accent=E, gap=27)
block(MID, 1969, CW, 171, "Q  整图提取一个视觉表示", [
    "输入　完整原图 + 固定整图分类提示",
    "经过 Instruct 的视觉编码与语言主干",
    "从固定位置提取帧级向量 h",
    "输出　每张原图一个向量 h",
], fill=Q_BG, accent=Q, gap=27)
line([(L, 1917), (L, 1969)], E)
line([(M, 1917), (M, 1969)], Q)

block(LEFT, 2184, CW, 147, "检索结果转为模型特征", [
    "输入　五个视图分别检索出的正例与反例",
    "输出　每视图 [s+, s−, Δ]，拼成向量 e",
    "按训练时约定的顺序、归一化与缺失规则生成",
], fill=E_BG, accent=E, gap=28)
line([(L, 2140), (L, 2184)], E)
block(MID, 2184, CW, 147, "融合并计算整图概率", [
    "输入　[h; e] → 计算涡旋与非涡旋两个分数",
    "Softmax 得到 p_vortex，阈值 τ 来自验证集",
    "输出　一帧一个概率与二分类判决",
], fill=Q_BG, accent=Q, gap=28)
line([(LEFT+CW, 2261), (MID, 2261)], E)
line([(M, 2140), (M, 2184)], Q)

block(RIGHT, 1969, CW, 171, "保存用于定位的五个视图", [
    "输入　整图、四个重叠象限和窗口原图坐标",
    "定位使用相同的固定形态描述",
    "locally curling auroral arc.",
    "输出　仅在整图为涡旋时交给 DINO",
], fill=D_BG, accent=D, gap=27)
line([(R, 1917), (R, 1969)], D)

cy = 2441
line([(M, 2331), (M, 2379)], Q)
ax.add_patch(Polygon([(M, 2379),(M+231,cy),(M,2503),(M-231,cy)], closed=True,
                     fc=Q_BG, ec=Q, lw=1.35,zorder=2))
label(M, 2420, "p_vortex ≥ τ ？", size=18.2, color=Q, bold=True, align="center")

block(LEFT, 2386, CW, 146, "非涡旋  直接结束定位", [
    "条件　p_vortex < τ",
    "输出　类别为非涡旋，框列表 []",
    "记录　概率、阈值与检索证据",
], fill=N_BG, accent=N)
line([(M-231, cy), (LEFT+CW, cy)], N)
block(RIGHT, 2386, CW, 146, "涡旋  启动 DINO 五视图检测", [
    "条件　p_vortex ≥ τ",
    "每视图输入　窗口图像 + 同一个固定短语",
    "每视图输出　局部框、匹配分数与窗口 ID",
], fill=D_BG, accent=D)
line([(M+231, cy), (RIGHT, cy)], Q)
line([(R,2140), (R,2386)], D, dashed=True)

block(MID, 2585, CW, 157, "回映示例　右上象限", [
    "原图中的窗口　[198, 0, 440, 242]",
    "DINO 框换算到窗口像素　[22, 70, 86, 143]",
    "加窗口偏移 (198, 0) → [220, 70, 284, 143]",
    "五个视图的候选都转成同一原图坐标后再比较",
], fill=WHITE, accent=D, gap=26)
block(RIGHT, 2585, CW, 157, "回映原图并统一按分数排序", [
    "先从模型输出换算到本窗口的像素坐标",
    "加窗口偏移，裁到原图范围，排除无效框",
    "汇总五个视图，按 DINO 分数选最高的一框",
    "输出　原图坐标、DINO 分数与来源视图",
], fill=D_BG, accent=D, gap=26)
line([(R, 2532), (R, 2585)], D)
block(LEFT, 2800, AW, 153, "最终结果　每帧最多一个框", [
    "非涡旋　class=非涡旋，boxes=[]　　涡旋且有有效候选　class=涡旋，boxes=[最高分框]",
    "涡旋但无有效候选　boxes=[]，保留“分类为正、定位未产框”的状态",
    "分别记录整图概率 p_vortex 和 DINO 框分数，同时导出原图坐标与单框叠图",
], title_size=22, size=15.7, gap=30)
line([(L, 2532), (L, 2800)], N)
line([(R, 2742), (R, 2800)], D)

section(3022, "四　验证与失败定位", "在同一批独立测试帧上分别检查检索、整图门控、区域定位及最终输出。")
block(LEFT, 3111, CW, 139, "查分类", [
    "整图召回、非涡旋图误放行率",
    "检查被拒绝的真涡旋及其正反参考",
], fill=Q_BG, accent=Q)
block(MID, 3111, CW, 139, "查定位", [
    "人工涡旋帧 Top-1 真框命中率",
    "检查五个窗口中最高分框的 IoU 和来源",
], fill=D_BG, accent=D)
block(RIGHT, 3111, CW, 139, "查整套系统", [
    "最终正确框比例、非涡旋图出框率",
    "保留原图、阈值、检索、候选及最终结果",
], fill=E_BG, accent=E)

basename = ROOT / "五视图极光涡旋系统训练与推理详图"
fig.savefig(basename.with_suffix(".png"), dpi=330, facecolor=fig.get_facecolor())
fig.savefig(basename.with_suffix(".svg"), facecolor=fig.get_facecolor())
plt.close(fig)
