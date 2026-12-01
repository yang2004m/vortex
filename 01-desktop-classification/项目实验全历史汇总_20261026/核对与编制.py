"""Build the curated historical catalog from read-only archive evidence. No model libraries."""
from pathlib import Path
import json, hashlib, datetime, re, sys, os
sys.stdout.reconfigure(encoding='utf-8')
HERE=Path(__file__).resolve().parent
W=HERE.parent
OLD=W/'classification'
X=json.loads((HERE/'历史证据索引.json').read_text(encoding='utf-8'))
P=X['projects']
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def capture(root, paths, name=None):
    root=Path(root);docs=[]
    for rel in paths:
        p=root/rel
        if not p.is_file():continue
        try:t=p.read_text(encoding='utf-8-sig')
        except UnicodeError:continue
        d=dict(path=str(p),relative=str(rel),sha256=digest(p),bytes=p.stat().st_size,text=t)
        if p.suffix=='.json':
            try:d['json']=json.loads(t)
            except ValueError:pass
        docs.append(d)
    P.append(dict(root=str(root),name=name or root.name,documents=docs));return len(P)-1

legacy=capture(OLD,['审计报告/BASELINE_MANIFEST.md','审计报告/PAPER_PROTOCOL_RECOVERY.md','审计报告/PAPER_DATASET_PROVENANCE.md','原始材料恢复搜索报告/RECOVERY_SEARCH_SUMMARY.md','codex/experiments/exp_a1_spatial_channel/reports/PPCAM_ALL_CODE_SCHEMES_AUDIT_20260717_132206_252651.md'], '早期模型资产与论文来源审计')
pilot=capture(OLD/'codex/experiments/pilot_39',['reports/PILOT_39_SMOKE_EXECUTION_REPORT.md','reports/PILOT_39_SMOKE_VISUAL_REVIEW.md','reports/PILOT_39_FULL_RESULT_20260716_180819_943329.md','outputs/full/20260716_180819_943329/full_result_summary.json'],'20260716_PILOT39')
a1=capture(OLD/'codex/experiments/exp_a1_spatial_channel',['reports/EXP_A1_RESULT_20260716_232118_140619.md','reports/EXP_A1_EXPERIMENT_CARD.md','reports/A1_OLD_NEW_TRAINING_DIFFERENCE_AUDIT_20260717_130721_249072.md'],'20260716_EXP_A1')
pool=capture(OLD/'Claude/localization_150_v1/candidate_selection',['reports/CANDIDATE_SELECTION_REPORT.md','reports/SELECTION_BIAS_WARNING.md'],'20260716_定位集候选整理')
audit=capture(OLD/'审计报告',[p.name for p in (OLD/'审计报告').glob('*.md')],'PPCAM工程与数据只读审计')
recovery=capture(OLD/'原始材料恢复搜索报告',[p.name for p in (OLD/'原始材料恢复搜索报告').glob('*.md')],'原始材料恢复搜索')
# Supplement final receipts without reading mutable checkpoint/status files.
for i in [5,41,42,27,32,38,44,45,51]:
    root=Path(P[i]['root']);known={d['path'] for d in P[i]['documents']}
    for rel in ['review/final_acceptance.json','final_acceptance.json','review/final_receipt.json','review/output_audit.json','review/whole_output_audit.json','results/final_summary.json','review/cancellation_receipt.json','review/cpu_preflight_receipt.json','review/cpu_preflight.json']:
        p=root/rel
        if not p.is_file() or str(p) in known:continue
        try:t=p.read_text(encoding='utf-8-sig');j=json.loads(t)
        except (UnicodeError,ValueError):continue
        P[i]['documents'].append(dict(path=str(p),relative=rel,sha256=digest(p),bytes=p.stat().st_size,text=t,json=j))

ROWS=[]
def local(t):
    if isinstance(t,(int,float)):return datetime.datetime.fromtimestamp(t,datetime.timezone.utc).astimezone(datetime.timezone(datetime.timedelta(hours=8))).isoformat(timespec='seconds')
    try:
        dt=datetime.datetime.fromisoformat(str(t).replace('Z','+00:00'))
        if dt.tzinfo:return dt.astimezone(datetime.timezone(datetime.timedelta(hours=8))).isoformat(timespec='seconds')
        return str(t)
    except ValueError:return None
def project_time(i):
    for d in P[i]['documents']:
        if d['relative'].replace('\\','/') in ['launch.json','review/launch.json']:
            j=d.get('json',{})
            for k in ['launch_utc','launched_at_utc','started_utc','start_time','started_iso','created_local','created_utc','started_unix','unix','time']:
                if k in j:
                    t=local(j[k])
                    if t:return t,'启动记录（北京时间）'
    m=re.search(r'(2026)(\d{2})(\d{2})',P[i]['name'])
    return ('-'.join(m.groups()),'目录日期；日内顺序未核定') if m else ('日期未确认','仅能确认存量资产/方案存在')
def add(i, key, name, kind, status, question, method, data, planned, actual, result, finding, limits='', next_action='', *, date=None, basis=None, counts=None, count_scope='本行；未知计数不填0', sources=None):
    inferred,ib=project_time(i)
    ds=P[i]['documents']
    selected=[]
    if sources:
        selected=[d for d in ds if any(s.replace('\\','/') in d['relative'].replace('\\','/') for s in sources)]
    if not selected:
        selected=[d for d in ds if d['relative'].replace('\\','/') in ['protocol.json','protocol/protocol.json','review/completion_receipt.json','review/integrity_audit.json','review/numeric_audit.json','launch.json','review/launch.json']]
        selected += [d for d in ds if d['relative'].endswith('.md') and not any(s in d['relative'].lower() for s in ['before','snapshot','figure','使用指南','术语','qa_plan'])][:3]
    unique={d['path']:d for d in selected}
    rowsources=[{k:d[k] for k in ['path','sha256','bytes'] if k in d} for d in unique.values()]
    end=None
    for d in ds:
        if d['relative'].replace('\\','/')=='review/completion_receipt.json':
            j=d.get('json',{});end=local(j.get('time',j.get('time_utc','')))
    row=dict(id=key,chronology=date or inferred,date_basis=basis or ib,completion_time=end,name=name,kind=kind,status=status,question=question,method=method,dataset=data,planned_budget=planned,actual_execution=actual,recorded_result=result,conclusion=finding,limitations=limits,next_action=next_action,count_scope=count_scope,counts=counts or {},family=P[i]['name'],root=P[i]['root'],sources=rowsources)
    ROWS.append(row);return row

L39='历史39张正图/45个参考框；28日期代理组；34单框、5多框；已反复用于内部开发'
D321='321图/338参考框；275训练(290框)/46已用开发(48框，36单框/6双框/4无框)；用户审核含模型候选来源'
Q='Qwen3-VL-4B-Instruct，NF4冻结基座；语言q/v rank8 LoRA；有效batch4，AdamW1e-4；视觉主干冻结'
V='冻结DINOv2 ViT-S/14 + 可训练detail/adapter/decoder/检测头；真实4图/micro2，AdamW1e-4'
LIMIT39='历史内部探索，日期分组不等于核实独立事件；原框可能不完整；正图计分FP不等于自然误检。不同数据/评分/架构不可直接排名。'
LIMIT321='46图是已消费开发集，不是新盲测；少量负图不能推断部署误报；单种子/人机辅助标注；完整性PASS不代表预测正确。'

# Early artifacts: known filename dates are explicitly not treated as exact execution dates.
for key,name,method,res,dt in [
 ('L01','早期ResNet18分类模型','ResNet18分类，旧checkpoint及日志','旧日志best val Acc 92.24%；未在本轮重新评价','2025-12-12'),
 ('L02','早期ResNet CAM/Grad-CAM候选','ResNet18 CAM权重；旧eval实际使用Grad-CAM wrapper','旧日志best val Acc 91.60%；定位脚本IoU0.1/第一GT，不能纳入统一定位表','2025-12-12'),
 ('L03','早期BackgroundCAM/B-CAM候选','ResNet50 BackgroundCAM；方法身份需核实','旧日志best Acc 59.54%@epoch32；现评价入口未统一计算多框P/R/F1','2025-12-23'),
 ('L04','早期纯空间ViT存档','标准ViT + CLS线性头，T1家族','发现100epoch日志/权重；本次不重算成绩','日期未确认'),
 ('L05','早期TS-CAM存档','T2纯空间TS-CAM；224RGB','日志候选best Acc@1=60.457，约epoch54中断；60epoch为计划，不当作完成；另有104张小验证集版本，不能混用','日期未确认'),
 ('L06','早期PPCAM/P2 Block2存档','T4：patch-only通道分支 + Conv/GAP；440灰度','p2_440_22旧日志best val Acc=78.36%，与论文87.36%来源未闭环；活动SAF-only与论文PSA×SAF路径不同','日期未确认'),
 ('L07','早期CATR存档','CATR/result与VIT/result/CATR两个不同权重候选','来源/模型配置未闭环；不能选定论文CATR结果','日期未确认'),
 ('L08','旧P2 Block/Attention_chan与五类定位图','T3 CLS参与通道的完整注释候选；L1 SAF/L2 SA/L3 SA×SAF/L4 PSA/L5 PSA×SAF','源码可还原，不代表每个方案都完成过训练；不能由同shape断言运行身份','日期未确认')]:
    add(legacy,key,name,'历史模型存档','存档／运行范围待核', '论文与现存模型是否对应？',method,'旧4380训练/1095验证；原划分同源近帧风险未修复','历史预算未统一核定','本次盘点训练0；旧实际更新数未知',res,'保留旧权重和日志，未将其当成本次复现实验。','旧论文表格/目录名不构成运行闭环；本次未重载旧模型',date=dt,basis='checkpoint文件名日期，非精确运行日' if dt!='日期未确认' else '存量档案，无可确认运行日',sources=['BASELINE_MANIFEST','PPCAM_ALL_CODE_SCHEMES'])
add(audit,'A00','原始论文—源码—数据—评价口径审计','只读审计','已完成审计／论文复现未闭环','找清原论文数据、模型和定位图来源','训练/定位调用链、数据划分、box来源与baseline资产静态核对','旧5475分类图、39/45定位子集；论文150图/603图来源候选','0训练','只读文件与日志；未重新评价','发现源码返回图、第一GT/漏计FN、strict=False随机头、划分近帧等风险','先修评价合同，不能把论文表格当已复现数字。',date='2026-07-16',basis='7月关联审计档案，日内时序未核定')
add(recovery,'A01','原始论文材料恢复搜索','只读审计','已完成搜索／关键来源仍缺','寻找论文定位集、603验证图及87.36权重','按存档报告追溯D/F盘候选；本轮不重扫外盘','历史报告称126候选图117有框、603个m_文件等；不重新认定为论文正式集合','0训练','本次只引用原搜索记录','未找到87.36%对应checkpoint及独立Table I/II原始CSV闭环','“找到候选”与“证明原论文确切来源”分开。','F盘/旧D:/Study路径可能已迁移；旧报告中事件/站点解释不能自动当物理真值',date='2026-07-16',basis='恢复搜索关联档案日期，精确运行日未核定')
add(pool,'A02','150图定位集扩建候选整理','数据准备','候选已整理／人工标签未完成','补111张与39张组成150图的设想','基于质量/文件名时间分组；保留人工视觉字段空白','5475图→1218时间戳组；clear219、balanced150候选；并非150张已完成真值','39+111目标','0模型更新/0推理；候选联系表与manifest','原会话明确不能读图，未判断涡旋是否可见；未选定111张','候选队列不能计为新增人工标注或独立测试集。','报告曾称独立事件，但仅文件时间代理不足以确认',date='2026-07-16',basis='报告生成日期',counts={'optimizer_successful':0,'generations':0})
add(pilot,'J01','PILOT-39烟测','推理诊断','已完成','统一定位流程能否运行？','旧PPCAM固定权重，先小规模smoke检查','legacy定位子集','0训练','只有烟测；精确forward数见源报告，未在本表猜测','接口、缓存、可视化检查保留','烟测不当正式定位成绩。',date='2026-07-16T17:11:51+08:00',basis='存档run ID本地时间',counts={'optimizer_successful':0},sources=['SMOKE_EXECUTION','SMOKE_VISUAL'])
add(pilot,'J02','PILOT-39完整固定权重定位诊断','推理诊断','已完成','分类权重是否定位到已有框？','同39次backbone前向提取四map；保留所有连通域','39图45框，旧权重；predicted类别策略','0训练','39次backbone前向；468张heatmap/binary/box视图','历史F1：SAF0、SA×SAF5.1064%、PSA14.7783%、PSA×SAF9.6618%','定位很弱；不能替代论文150图复现。','与后续fixed类/新权重协议不同',date='2026-07-16T18:08:19+08:00',basis='run ID本地时间',counts={'optimizer_successful':0,'model_forwards':39},sources=['FULL_RESULT','full_result_summary'])
for k,n,r in [('A0','Channel-disabled Block2','best Acc78.7215%/final78.2648%；best macroF1 78.5278%'),('A1','Spatial+Channel Block2','best Acc63.5616%/final61.8265%；best macroF1 62.7045%')]:
    add(a1,'J03'+k,'EXP-A1 '+n,'训练实验','已完成','启用完整通道分支的总体影响','从零配对训练；seed26；A1比A0多8,413,184参数','4380训练/1095验证，legacy同源近帧未解决','每臂100epoch','本臂100epoch完成；2臂共200 arm-epochs；确切optimizer次数未从epoch反推',r,'单seed中完整通道分支下降，不能把A0当标准ViT纯空间基线。','没有定位评价/独立test；best由同验证集选择',date='2026-07-16T23:21:18+08:00',basis='run ID本地时间',count_scope='各臂epoch；不是优化器step',counts={'completed_epochs':100},sources=['EXP_A1_RESULT','EXPERIMENT_CARD'])
add(legacy,'J04','五类训练模型／定位公式谱系复核','只读审计','已完成','哪些是训练架构，哪些只是eval图变体？','区分T1–T5与L1–L5及活动/注释源码','既有源码、checkpoint、日志','0训练/0forward','只读源文件与元数据','T4+L5最符合用户指认论文候选，仍缺旧运行SHA闭环','不把5种定位图重复算成5个新模型。',date='2026-07-17T13:22:06+08:00',basis='报告明确时间(新加坡UTC+8)',counts={'optimizer_successful':0,'model_forwards':0},sources=['PPCAM_ALL_CODE_SCHEMES'])

# October PPCAM work. Counts are epoch-based when no durable update count has been re-established.
for arm,res in [('spatial_only','best Acc77.69±2.75%；final77.44±2.94%'),('channel_only','best Acc64.17±6.23%；final61.52±8.35%'),('spatial_channel','best Acc75.16±5.30%；final74.79±5.45%'),('parallel_spatial_channel','best Acc79.03±2.32%；final78.66±2.08%')]:
    add(41,'O14-'+arm,'任务1：PPCAM结构消融 '+arm,'训练实验','已完成','空间、通道及串并联拓扑的分类效果','seed26/42/2026；每seed100epoch；best/final单列','4380/1095原分类划分','本结构3×100epoch','3次训练各100epoch；全任务12次训练/1200 arm-epochs；不折算step',res,'并联在本旧划分均值较高；不证明独立事件泛化。','原划分风险保留；seed SD不是独立样本置信区间',date='2026-10-14',basis='正式实验根20261014_tasks1245，精确启动时分待核',counts={'completed_epochs':300},count_scope='各结构3seed的epoch，不与step相加',sources=['reports\\补充实验报告.md','protocol.json'])
for code,name,question,result in [
 ('O14-T2','任务2：四类定位图及结构消融','固定权重如何影响CAM定位？','新spatial_channel三seed均值：SAF0、SA×SAF3.58%、PSA9.73%、PSA×SAF3.10%；旧权重fixed/ predicted结果均保留'),
 ('O14-T3','任务3：独立泛化测试','是否有可靠的新独立评价集？','原任务明确skipped，未把候选集冒充完成'),
 ('O14-T4','任务4：扰动鲁棒性诊断','亮度、模糊等扰动如何改变分类和定位？','报告保存原/新权重完整扰动曲线；不据图级Acc宣称框定位可靠'),
 ('O14-T5','任务5：weak vortex／strong arc及资源诊断','弱结构和强弧背景、阈值、成本如何变化？','AI探索标签：weak16图、strong arc定位28图；另40负图分类诊断。原与新权重均受审计；不是专家真值')]:
    add(41,code,name,'计划' if code.endswith('T3') else '推理诊断','未执行' if code.endswith('T3') else '已完成',question,'复用任务1固定权重与旧权重；不同map/门控/扰动分开','历史39/45与AI筛选场景、1095分类验证','不新增训练','任务1训练复用；本行不重复计训练；推理总次数未独立核定',result,'保留完整源表，不能把探索场景标签当空间专家标注。',date='2026-10-14',basis='同补充实验协议日期，日内顺序未核定',counts={'optimizer_successful':0},count_scope='任务1训练不重复计数',sources=['reports\\补充实验报告.md','protocol.json'])
add(42,'O16','4380训练图定位可视化','辅助工具','阶段输出／后续叫停','在原训练图上检查定位范围','复用固定seed2026权重生成图库，不训练','原4380训练图库','只读可视化','查看页与已生成输出保留；全4380完成量未从说明单独确证','不是独立泛化评价；后续多次明确不恢复该图库','训练集可视化不能作测试成绩。',date='2026-10-16',basis='目录日期',counts={'optimizer_successful':0})
add(27,'O17-G','几何引导PPCAM配对微调','训练实验','已完成／未改善','自动脊线几何先验能否提高弱监督定位？','source第96轮best；baseline与geometry各12epoch；seed2026；几何loss0.1、注入warmup0/.25/.5','4380/1095；39/45定位；40非专家负图','2×12epoch','两臂各12epoch完成；首次评估IO失败后复用训练权重，仅恢复评价','主PSA×SAF F1 source4.76%→普通6.02%→几何4.19%；分类80.82/81.00/80.64%；几何loss约.92→.35','拟合自动弧线提示没有转化为目标定位收益。','自动几何不等于涡旋/物理涡量；单seed、旧划分风险；未重算本轮历史指标',date='2026-10-17',basis='实验目录日期，启动时分未核定',counts={'completed_epochs':24},sources=['reports\\几何引导PPCAM报告.md','results\\evaluation\\protocol.json'])
for arm,f1,param in [('baseline','dev4.72%；三seed dev5.00%、confirmation0%','34,128,085'),('highres','dev1.67%；三seed dev2.26%、confirmation2.84%','34,128,085'),('dsconv','dev1.65%','34,147,041'),('c4','dev4.84%；三seed dev4.60%、confirmation4.64%(0–10%)','34,133,061'),('graph','dev1.75%','34,133,286'),('ridge_bce','dev3.31%','34,128,085'),('cldice','dev4.48%','34,128,085'),('dino','dev2.86%','34,325,077')]:
    repeat=arm in ['baseline','highres','c4'];n=36 if repeat else 12
    add(37,'O17-'+arm,'空间形态八臂：'+arm,'训练实验','已完成／无合格候选','在同源PPCAM上比较空间形态增量','8臂seed2026各final12；baseline/highres/c4补26/42；总参数'+param+'；DINO臂为冻结DINOv2教师','4380/1095；dev27图32框/内部confirmation12图13框；40AI负图','八臂筛查+至多候选；≤192 arm-epochs',f'本臂{n} arm-epochs完成；全家族14模型×12=168 arm-epochs；优化器step未换算',f1,'无臂达dev增益≥.02且TP/负图约束；C4仅未达标fallback，非成功方法。','多尺度/DSConv/C4/图均为轻量适配，不是原论文全模型复现；归零alpha不是独立baseline；非新盲测',counts={'completed_epochs':n},count_scope='各臂epoch；全家族168只在说明中出现不另加总',sources=['reports\\空间形态方案对照报告.md','protocol\\protocol.json','launch.json'])
for arm,syn,fp in [('G0A0',91.8206,0),('G1A0',93.3333,.025),('G0A1',92.3483,.025),('G1A1',92.0635,.025)]:
    add(45,'O18-'+arm,'通用视觉—合成形态迁移 '+arm,'训练实验','已完成／真实零样本失败','通用视觉+合成几何+极光恢复能否迁移？','冻结DINO，G几何辅助/A极光掩码恢复；共同32星系+31台风便利样本；fixed1500','合成log_spiral训练，arch_spiral验证/锁测各256；A1实际覆盖1252/4380极光；39/45历史诊断','每臂1500，共6000；过门槛才确认至多12000','本臂1500正式更新；四臂共6000；不补确认seed',f'合成锁测F1 {syn:.4f}%；真实39图TP0/F1=0；40非专家负图FP/图{fp}','学会程序卷曲未实现真实零样本迁移；候选G1A1合成增益1.73pp<3pp，停止。','不是大规模编码器预训练；没有随机编码器基线；合成概念不等自然涡旋',counts={'optimizer_successful':1500,'unique_new_updates':1500},sources=['reports\\首轮结果报告.md','protocol.json','launch.json'])
add(32,'O19-ANN','形态到真实定位桥梁：人工框／曲线工作台','辅助工具','已准备／新48图标签当时未就绪','让合成几何模型接触真实框与证据','7931标注；已检查整图才可确认无目标；曲线不伪造','48待审队列；旧39框另行获准用于CV','标注准备；不自动训','此条0训练；CV另列','候选未审核不能当负类；新空间证据未形成正式训练集','桥梁接口与真实新标签就绪是两件事。',date='2026-10-18',basis='目录日期／准备阶段',counts={'optimizer_successful':0},count_scope='辅助工具，不含后续CV')
for arm,res in [('G0A0','三seed F1 58.97/57.14/58.23%，均值58.12%'),('G1A0','三seed F1 54.29/52.05/53.73%，均值53.36%')]:
    add(32,'O19-CV-'+arm,'真实框桥梁CV：'+arm,'训练实验','已完成','几何源权重能否比仅框源更有效适配？',V+'；两个源×3seed×3日期折×final600；score.3/NMS.3/strictIoU>.5',L39,'本源9×600=5400；全家族10800','本源5400，18模型合计10800；2026-10-19 08:21训练结束',res,'几何比仅框均值低4.76pp，描述性日期区间跨0；额外几何未带来收益。',LIMIT39+'；输入归零/置乱仅说明分支敏感，不证明语义正确。',date='2026-10-19T07:52:00+08:00',basis='README明确启动北京时间（精度到分钟）',counts={'optimizer_successful':5400,'unique_new_updates':5400},sources=['README.md','reports\\39图交叉验证结果报告.md','reports\\迁移结果解读.md','reports\\本轮验收与下一步.md'])
add(28,'O19-RET','几何知识遗忘／保留只读诊断','推理诊断','已完成','微调是否遗忘合成几何？','20固定权重×同256合成验证图；无训练','2源+18真实微调final；不是新真实数据','0更新','5120次合成图权重呈现；真实新推理0','G1曲线像素F1 .8019→.1237；角误差3.3625°→9.1477°','支持做回放保留对照；不证明真实语义正确。',date='2026-10-19',basis='诊断目录日期，日内顺序未核定',counts={'optimizer_successful':0,'model_forwards':5120},sources=['诊断结果与下一步.md','protocol.json'])
add(26,'O19-R','真实框微调＋几何回放','训练实验','已完成／内部均值改善','保住曲线方向监督是否改善真实框？',V+'；9新模型final600；每步加2合成几何图，无合成框loss',L39,'9×600=5400','5400新正式更新；14合成自检优化调用另列；117真实OOF+2304合成图复推核验','普通G1 53.36%→回放58.89%；相对简单G0仅+0.78pp；曲线F1恢复.8224但合成框F1降.6575','有局部保留与真实均值收益，非几何能力导致性能的因果证明。',LIMIT39+'；增加合成计算，不等FLOPs',counts={'optimizer_successful':5400,'unique_new_updates':5400,'synthetic_checks':14},sources=['reports\\本轮结果与分析.md','protocol.json','launch.json'])
add(34,'O19-B','漏检／小目标尺度／框范围瓶颈诊断','只读审计','已完成','58.89%被什么限制？','独立缓存匹配、raw-top10、GT反事实尺寸中心、阈值/尺度描述；不更新权重',L39,'0训练/0新推理','234两臂记录重算；事后阈值仅诊断','71次重复漏检中47无合格候选、24低分；真实224目标约24×22像素，仅约1.7×1.6 DINO patch','优先检验高分辨率；仅删误报不足达到70%。','GT修正和最优事后阈值不是部署成绩；135重复GT非独立目标',date='2026-10-19',basis='目录日期，发生于回放与高分辨率之间（报告依赖）',counts={'optimizer_successful':0,'model_forwards':0})
add(47,'O19-HR','224→448真实定位分辨率适配','训练实验','已完成／内部改善','细小涡旋是否受特征网格限制？',V+'；9模型final600；动态32×32 DINO、112×112输出；宽高/负focal/峰窗同步约定',L39,'9×600=5400','5400更新；2249模型复用；全部新final锁后OOF；不额外把旧训练计入','三seed F1 74.42/70.45/79.55%，均值74.81% vs224 58.89%；FN23.67→12.33/seed，FP6→9.67','目前旧39图上最明显工程收益来自整套分辨率适配。',LIMIT39+'；非像素数量单因素，不等FLOPs；编码器仍冻结',counts={'optimizer_successful':5400,'unique_new_updates':5400},sources=['reports\\本轮结果与后续安排.md','protocol.json','launch.json'])
add(47,'O19-LOW','448低分正确框根因诊断','只读审计','已完成','已有合格框为何分数低？','读取固定缓存、GT中心响应/多阈值与框诊断','旧39图，固定已训练448权重','0训练','只读诊断；不修改正式阈值','详见低分正确框诊断报告；分数、定位误差、样本差异需区分','后续真实增强为单独检验，不能用诊断最优阈值报改善。',LIMIT39,date='2026-10-19',basis='诊断子目录日期',counts={'optimizer_successful':0},sources=['低分正确框诊断报告.md','low_score_root_cause'])
add(35,'O19-AUG','真实形态泛化：有界图像增强','训练实验','已完成／未改善','有限光度/位置增强能否泛化？',V+'；448不改结构，gamma/噪声/模糊/scale.9–1.1/平移±4%，框同步',L39,'9×600=5400','5400正式更新；3合成预检；0真实预检','三seed平均F1 74.8062→71.7022%；recall略增、precision77.18→70.28%；seed2026降8.58pp','当前增强增加误报，停止，不携带进下一轮。',LIMIT39,counts={'optimizer_successful':5400,'unique_new_updates':5400,'synthetic_checks':3},sources=['reports\\阶段1结果报告.md','protocol.json','launch.json'])
add(30,'O20-PAIR','完整路径形态配对辅助学习','训练实验','已完成／未改善','路径跨外观实例对比是否补全局结构？',V+'；448真实无增强；额外四程序视图路径对比lambda.1/温度.2；原局部几何回放保持',L39+'；1800独立程序组、7200帧跨fold复用','9×600=5400','5400正式更新；3合成预检；原448权重复用不重训','平均F1 74.8062→68.2266%；路径检索均100%，对比loss改善但真实漏检增加','程序实例分离不等自然目标理解；未获得真实收益。',LIMIT39+'；额外计算与辅助数据，非等FLOPs',counts={'optimizer_successful':5400,'unique_new_updates':5400,'synthetic_checks':3},sources=['reports\\阶段2结果报告.md','protocol.json','launch.json'])
for arm,res in [('LCN','64.29% (27/12/18)'),('semantic','74.42% (32/9/13)，与原相同'),('LCN+semantic','68.29% (28/9/17)')]:
    add(33,'O20-'+arm,'亮度归一化／涡旋合成语义：'+arm,'训练实验','已完成筛查／确认轮停止','亮度捷径及程序语义是否限制迁移？','固定448，seed26×3日期折×600；三处理臂；唯一候选联合臂B11','旧39/45；同生成器留出程序组仅诊断','筛查5400；仅过联合门槛可扩至9000','本臂1800正式更新；三新臂5400；联合未过门槛，不补seed42/2026',res+'；程序语义有监督两臂诊断F1约99%','语义任务学好但真实未改善；固定LCN降低效果。',LIMIT39+'；LCN放噪约5.47倍仅机制线索；按用户要求未再生成报告图库',counts={'optimizer_successful':1800,'unique_new_updates':1800},sources=['review\\首轮结果与解释.md','protocol.json','launch.json'])
add(43,'O19-PAPER','论文指标与独立实验归档边界','归档','已完成','分离论文原表与新39图实验','论文参考存档只读','论文旧IoU约定与新strictIoU>.5不混合','0训练','仅归档','未将论文数据当作新实验实测值','避免旧论文/内部开发数值交叉引用造成误导。',date='2026-10-19',basis='目录日期',counts={'optimizer_successful':0})

# Structural/reasoning proposals and bounded negative studies.
for key,rel,title,con in [('O21-N1','研究立项审查.md','结构关系与可解释形态研究立项审查','从完整证据/结构组合问题寻找可否证贡献，尚无方法创新结论'),('O21-N2','立项论证_v2/立项结论与数学反例.md','结构方案v2数学可辨识性反例','分类正确不保证空间归属；不能靠命名层叠既有方法'),('O21-N3','贡献候选审查_v3/实质贡献审查与研究边界.md','结构方案v3实质贡献审查','限制论文主张，要求与最近邻、信息可辨识和资源证据一致')]:
    add(36,key,title,'研究方案','已审查／未立项为新方法训练','如何形成可证伪的通用方法贡献？','文献/数学反例/资源审查','理想结构问题；不新增真实极光标签','0训练','文献和推导，非新极光模型',con,'审查结果不能当作定位性能。',date='2026-10-21',basis='研究目录日期；版本顺序v1→v2→v3',counts={'optimizer_successful':0},sources=[rel.replace('/','\\')])
add(40,'O21-WMC','结构证据推理：多输出BDD/WMC已知基线核验','算法核验','正确性通过／创新未通过','分类存在性与空间支持如何分别计算？','共享事实Boolean查询、ROBDD/WMC、逐输出截断界','固定数学fixture+随机程序事实；没有真实图','0训练','113590可能世界、31864标量核对、6205区间核对；约.998秒','最大误差2.22e-16；分类精确不保证空间支持完整','是既有概率逻辑方法的正确性工具，不是新视觉算法。','事实身份/规则外部给定，无自动图像前端',date='2026-10-21',basis='阶段报告日期',counts={'optimizer_successful':0,'generations':0},sources=['阶段报告.md','protocol.json'])
add(40,'O21-WMC2','结构证据推理：候选规则v2','算法核验','正确性通过／相对近邻增量不成立','不枚举解释路径能否保留全部空间查询？','DAG×有限状态前后传播+部分可能世界界+弧长加权展开','24程序DAG，最多10事实；已知parent细分','0训练','5108 Boolean世界、1696包络扩展、6459概率标量；约2.927秒','匹配多输出同权重Shannon对照逐步完全一致；不启动方法训练','有表示实现改进，无已证明近邻算法创新。','非循环图一般算法；浮点容差不是向外舍入机器认证',date='2026-10-21',basis='v2报告日期，版本在v1之后',counts={'optimizer_successful':0,'generations':0},sources=['候选规则_v2\\推导与增量审查报告.md','候选规则_v2\\protocol.json'])
for arm,res in [('A无边','J .5846'),('B消息传递','J .8060'),('C普通路径','J .8096'),('D局部编辑候选','J .8067；较C -.002845、较E -.005187'),('E整图编辑','J .8119'),('F错误影响集合','J .8008')]:
    add(44,'O21-EDIT-'+arm[0],'局部结构编辑机制：'+arm,'训练实验','已完成／候选门槛失败','配对局部编辑响应是否强于普通路径和整图约束？','24理想弧原子；A/B架构基线，CDEF同架构同初始化；J=(图像macroF1+原子支持F1)/2','1120程序组/2240观测；无照片、未用39真实图','6组×3seed×360=6480','本臂1080，全部6480正式更新；CPU预检3另列不逐臂重复计',res+'；D在3seed均未胜C','停止局部编辑约束，不进入真实训练。','理想图元和程序目标不是自然极光；额外影响集合监督不等信息预算',date='2026-10-21',basis='机制报告日期，日内时分未核定',counts={'optimizer_successful':1080,'unique_new_updates':1080},count_scope='各臂真实更新；家族3次CPU预检单列不均摊',sources=['机制对照报告.md','protocol.json','freeze_receipt.json'])
for i,key,name,method,finding in [
 (39,'O22-COMP','完整结构归属／组合泛化方案','理想曲线连接、分类与完整成员绑定、未见组合和细分测试','方案随后演变为结构归属机制试验；不是已验证通用理论'),
 (31,'O22-AM','Action Motifs与层级形态表示文献评估','借鉴部分—整体层级，区分动作时序研究与静态极光','只有单帧，不能照搬视频动作语义或宣称运动理解'),
 (46,'O22-FREQ','频域／谱算子形态方案可行性审查','评估频域方法与几何任务的契合及最近邻','文献启发不是新算子或实测性能；没有启动频谱模型训练')]:
    add(i,key,name,'研究方案','仅方案／文献评估','为结构泛化寻找可验证机制',method,'既有资料；不新增专家真值','0GPU训练','阅读/设计，无新真实定位成绩','无新实验性能结论',finding,date='2026-10-22',basis='文献／方案目录日期',counts={'optimizer_successful':0})
for arm,res in [('A分类','普通/长组合成员F1 33.27/33.70%'),('B完整成员','28.60/20.09%'),('C配对约束','31.71/23.75%')]:
    add(38,'O23-ATTR-'+arm[0],'结构归属机制：'+arm,'训练实验','已完成／未学会完整连接','类别保持时，成员归属能否正确变化？','理想曲线8坐标点+方向/弧长/外观；起终点已知；3组3seed固定1000','4096程序视图含复用扰动；非RGB/自然图','3×3×1000=9000','本臂3000，合计9000更新，0预检优化；9final锁后评估',res+'；改变成员双视图联合正确率三臂均0；终点分类约50%；确定性追踪100%','训练集也未学会，先判可学习性失败；停止扩展。','CPU跨设备1e-4门槛曾失败保留；CUDA首16抽样精确，不冒充全推理重跑',counts={'optimizer_successful':3000,'unique_new_updates':3000,'synthetic_checks':0},sources=['reports\\结构归属机制试验报告.md','launch.json','protocol.json'])

# Qwen transition and early small-data adaptations.
for key,name,method,con in [('O23-RULE','声明式/原理约束学习框架评估','OptNet、DeepProbLog、LTN等可微规则；区分框架复用与冻结权重跨任务','已有框架不等于一组权重通用；用户随后转向视觉文本方案'),('O23-DESC','LLM描述→CLIP多prompt识别方案','区域属性、描述聚合及组合关系；核对CuPL/GLIP/GroundingDINO等','高度相关先例已存在，不能以整体流程声称原创'),('O23-KD','大模型定位教师→专用检测器蒸馏方案','分教师资格、输出伪标签、区域特征蒸馏三关；Qwen4B主候选、GroundingDINO-T参照候选','只有可靠教师及空间特征接口通过才进入学生；GroundingDINO和学生蒸馏没有在此方案中执行')]:
    add(29,key,name,'研究方案','已评估／未执行完整方法','从专业知识转入可迁移视觉语言学习',method,L39,'先两图资源检查；通过才39图和学生','方案本身0更新/0推理','具体执行后续教师接口另列',con,'文献能力不等极光可靠性；不把输出伪标签改称特征蒸馏',date='2026-10-23',basis='报告明确日期',counts={'optimizer_successful':0,'generations':0})
add(11,'O23-SMOKE','Qwen4B本地教师两图接口测试','推理诊断','已完成／教师定位资格不足','RTX2060能否运行并提取空间特征？','Qwen3VL4B NF4 FP16，448单图；最后ViT层1×28×28×1024特征','按SHA预选两张不同日期旧图','2generate，0优化','2真实generate；加载9.74s；每图5.70/.435s；最大allocated约2.82GiB','一图单四元组大框IoU.0442，一图[]；均未精确对应参考框','资源可行，不能直接用作可靠伪标教师。','两图不估总体成绩；没有全精度/大模型对照',counts={'optimizer_successful':0,'generations':2},sources=['两图测试报告.md','protocol.json','launch.json'])
add(9,'O23-SFT','Qwen常规少样本框定位SFT','训练实验','已完成／数值恢复核验通过', '语言LoRA能否学到极光坐标定位？',Q+'；3日期fold×60；无真实增强',L39,'180正式更新；78次生成','180成功更新、720训练图呈现；6人工合成预检；78真实生成已保存后末端dtype签名失败；0更新/0生成诊断恢复','原严格格式F1 0但统一格式规范后2.4096%；SFT63.5294%；旧448seed26 74.4186%；单框73.53%、多框23.53%','确有监督学习效果，未胜专用检测器；原raw0不能全归为定位能力零。','仅语言q/v更新，视觉层未更新；末端无完整现场快照限制保留；内部OOF非盲测',counts={'optimizer_successful':180,'unique_new_updates':180,'synthetic_checks':6,'generations':78},date='2026-10-23',basis='启动记录仅明确本地日期；发生在两图试测后和均衡前',sources=['试验报告.md','review\\numeric_audit.json','launch.json'])
add(8,'O23-WFAIL','多目标损失均衡首次尝试','训练实验','失败／保留原尝试','更多目标的图片权重提高能否改善完整输出？',Q+'；图片权重=GT数/训练折均值，原计划每fold60',L39,'180更新','10成功更新后Windows状态JSON替换占用失败；尚无20步checkpoint；无新生成','没有最终模型结果','IO失败后独立新目录同初态重放，不伪称完整断点续训。','10次后续被重放；全家族实际190，不把此处10与恢复重放再加两次',counts={'optimizer_successful':10,'generations':0},count_scope='失败原尝试；后续恢复180内含这10个逻辑步的重放',sources=['review\\后续检查说明.md','launch.json'])
add(6,'O23-W','多目标损失均衡独立IO恢复轮','训练实验','已完成／无净改善', '损失权重是否改变多目标检出？',Q+'；只改图片权重，学习函数与原尝试一致，仅IO重试修复',L39,'180逻辑更新','本目录180成功更新；含重放原尝试10；家族实际190=原10+本180；原3合成预检复用不重做；39新生成','全目标F1仍63.53%，27/13/18；单框73.53%、多框23.53%；新增1匹配同时失去1','普通加权未改善；不叠加失败改动到下一轮。',LIMIT39,counts={'optimizer_successful':180,'unique_new_updates':170,'replayed_updates':10,'generations':39,'new_synthetic_checks':0},count_scope='本目录180；家族唯一轨迹180，原10+本轮170个未执行逻辑步；家族重放10',sources=['试验报告.md','review\\numeric_audit.json','launch.json'])
add(20,'O23-MERGE','主视觉merger小型LoRA适配','训练实验','已完成／小幅内部变化', '视觉语言主映射适配能否补定位？',Q+'；主merger两线性rank8；148LoRA张量；DeepStack/ViT冻结',L39,'3fold×60=180','180正式更新；3合成预检；39新生成；原SFT只读复用','F1 63.53→64.29%，TP27不变、FP13→12、FN18不变；多框25%，仍仅2/11目标','净变化来自少一个未匹配框，未解决多目标完整检出。',LIMIT39+'；不是训练视觉编码器或DeepStack',counts={'optimizer_successful':180,'unique_new_updates':180,'synthetic_checks':3,'generations':39},sources=['试验报告.md','review\\numeric_audit.json','launch.json'])
add(7,'O23-PASTE','候选框区域移植增强提案','研究方案','预检后拒绝／从未训练','增加多目标训练输入是否可行？','边界监督+框区域粘贴原提案；CPU派生输入检查','360组派生输入，前4组实际读图有矩形亮度接缝','原两分支360更新计划，已收缩','该分支0优化；原源/数据/预检保留在rejected_boxpaste_v1','全部移植分支训练前被拒绝','不能把生成派生图/预检当真实训练。','人工读图范围仅4组，未声称所有派生图逐张已读',date='2026-10-23',basis='边界对照启动前的拒绝记录',counts={'optimizer_successful':0},sources=['试验报告.md','rejected_boxpaste_v1'])
add(7,'O23-BOUND','继续／结束边界token辅助训练','训练实验','已完成／下降','继续输出第二框的token监督是否有用？',Q+'；原answer CE+lambda.25继续/结束边界监督；3fold final60',L39,'180正式更新','180更新、3合成预检、39新生成；另78无梯度teacher-forced诊断前向','F1 63.53→59.52%；单框70.59%、多框12.50%；39图均仅输出1框','边界辅助项未改善完整性，继续token留出NLL变差；不扩大训练。',LIMIT39,counts={'optimizer_successful':180,'unique_new_updates':180,'synthetic_checks':3,'generations':39,'development_forwards':78},sources=['试验报告.md','review\\numeric_audit.json','launch.json'])
add(7,'O23-48UI','48图独立人工完整标注工作台','辅助工具','已交付／后续形成42张确认快照','用新增人工标注检验泛化而非追旧39分数','7946不显示模型预测；原24/12/12分区','48候选，最初0审核；后续42完成/6不确定','不自动训练','工具0GPU；后续训练另列','保持不确定，不将未审图作负类','人工完整性比继续调旧39图更关键。',date='2026-10-23',basis='边界实验报告接续工作台记录',counts={'optimizer_successful':0},count_scope='辅助工具，不重计后续数据训练',sources=['试验报告.md','review\\human_annotation_workspace'])
for arm,res in [('old_replay','dev0%、test7.69%'),('new_labels','dev28.57%、test23.08%')]:
    add(12,'O23-NEW-'+arm,'新完整人工标签迁移：'+arm,'训练实验','已完成／小样本内部收益', '增加新标注是否改善新日期范围？','共同主merger源fold0；语言+主merger LoRA；lr5e-5，每批2旧+2旧或新，fixed60','48审核42完成/6不确定；训练22图26框/开发9图11框/测试11图14框','各60，共120','本臂60成功更新；全家族3合成预检、60真实生成(共同源+两臂×20图)',res+'；共同源test14.29%；新标签宽松.3与旧回放同53.85%','新标签在严格框匹配有收益，尚未增加宽松目标覆盖；多目标、负图问题仍在。','11测试图已消费；新标签来自原train候选，非外部盲测；用户单标注者，不称专家一致性',counts={'optimizer_successful':60,'unique_new_updates':60},count_scope='各臂更新；家族60生成/3预检不分摊重复计',sources=['reports\\新完整标注对照报告.md','protocol.json','launch.json'])
add(3,'O24-SINGLE','原常规Qwen单目标条件复核','推理诊断','已完成','旧单框效果能否逐字复现到新图？','原语言LoRA final60，旧OOF/新固定fold0；提示仍允许多框','旧34单框+新开发7+原测试5=46图','0更新；46新生成','46真实generate；旧34/34原文逐字复现','旧34单框73.53%；新7与5严格F1均0；5例中部分靠近但范围不匹配','旧条件可复现，不等于新图泛化良好。','未单目标专训；不含负图；新集已使用，不能再称新盲测',date='2026-10-24',basis='报告目录日期',counts={'optimizer_successful':0,'generations':46})
add(5,'O24-BULK','3138张双模型全量框预测','批量推理','已完成','提供全量框用于人工审阅和增量标注','旧Qwen语言LoRA与专用448seed26按日期选择旧OOFfold，其余fold0；不集成','精确SHA去重3138图/15573来源；图级正类不等完整空间真值','0训练；整批双模型预测','Qwen新3088生成+验签缓存50；专用3138图；6276逐图JSON/标框图','Qwen3130有框/8无框/3533框；专用1779有框/1359无框/2407框；Qwen8格式异常、11触上限','完成图库不代表正确率；本批无完整真值不算新F1。','预测不是人工真值；含90标签冲突、5无框/6不确定意见保留',counts={'optimizer_successful':0,'generations':3088,'cached_generations':50,'detector_images':3138},sources=['交付说明.md','protocol.json','review\\coordinate_export_notes.md'])
add(4,'O24-321UI','双模型候选人工审核→321图标注快照','辅助工具／数据','人工快照已用于后续实验','人工核查两个模型候选，保留改框、补框和无目标意见','7948审核，来源human_selected/modified/drawn/negative均留痕',D321,'人工审核，不自动训练','形成321图338框；现训练275/开发46；框完整性仍需复查','训练10无框/243单框/19双框/3三框；开发4无框/36单框/6双框','这是人工监督资产，不能称独立专家双人真值。',LIMIT321,date='2026-10-24',basis='目录日期／后续冻结数据快照证实',counts={'optimizer_successful':0},sources=['使用说明.md','review\\文本知识研究讨论_未执行.md'])

# Knowledge prompt training, budgets and controlled inference.
for arm,res in [('A_basic','51.76% (22/15/26)'),('B_knowledge','47.37% (18/10/30)'),('C_unrelated','41.03% (16/14/32)')]:
    add(23,'O24-P120-'+arm,'领域文本pilot120：'+arm,'训练实验','已完成／预定收益门槛未过', '相关形态文字是否优于基础及同长度无关文字？',Q+'；三独立初态同480图顺序，各120；B/C同187文本token，训练/推理均带文本',D321,'3×120=360','本臂120；家族360正式、3合成预检、1合成生成、138真实生成',res,'B比A低4.40pp，比C高6.34pp；日期区间均跨0，尚无稳定知识收益。',LIMIT321,counts={'optimizer_successful':120,'unique_new_updates':120,'generations':46},count_scope='各臂；家族3次合成预检/1生成只记家族说明',sources=['验证报告.md','protocol.json','launch.json'])
for arm,res in [('A_basic','最终54.74%；单框63.01%；多框任一33.33%'),('B_knowledge','最终58.06%；单框66.67%；多框任一50%'),('C_unrelated','最终53.19%；单框59.46%；多框任一54.55%')]:
    add(24,'O24-P1200-'+arm,'领域文本120→1200：'+arm,'训练实验','已完成／自动延长条件未满足', '只增加预算是否改善知识利用？',Q+'；从120完整optimizer/scaler/RNG续至fixed1200；300/600/900仅曲线',D321,'本臂新增1080；家族3240','家族3240唯一步、3253实际完成，13恢复重放；旧360不重算；552新生成+138缓存；3新合成预检',res+'；负图三组均.75框/图','B相对本组120有F1收益但FP10→18、负图2→3，未满足自动延长规则；B-A/C日期区间跨0。',LIMIT321+'；末50训练loss下降不保证开发改善；不选中间最高',counts={'unique_new_updates':1080,'generations':184},count_scope='本臂唯一步/生成；13重放所在臂未由此摘录分摊，成功总数见家族receipt',sources=['长程验证报告.md','review\\completion_receipt.json','review\\实证分析与续训决定.md','launch.json'])
add(22,'O25-4800','三组1200→4800长训尝试','训练实验','用户取消／未到4800', '更长训练能否继续提高？',Q+'；原计划三组完整续到总4800',D321,'3×3600=10800新唯一更新','A新312成功，313开始；A到1512；第1513无完成证据；B/C新0、生成0；不使用部分A状态','没有4800最终模型或成绩','用户明确转研究主线，保持取消，非新的意外故障。','不将部分轨迹当完成实验；不恢复、不带入2400',date='2026-10-25',basis='目录日期／取消回执北京时间2026-10-25 04:02',counts={'optimizer_successful':312,'unique_new_updates':312,'optimizer_starts':313,'uncertain_starts':1,'generations':0},sources=['review\\completion_receipt.json','protocol.json','launch.json'])
add(14,'O25-EVID','知识与局部可核验形态证据对齐主线','研究方案','仅方案／等待证据标注','把文字知识绑定到具体区域是否比长提示有效？','候选定位→局部属性/轮廓→知识适用性→框/拒判；拟A/B/C、纯证据、去对齐、乱对应消融',D321+'；暂无逐图形态证据真值','待审有限预算，不默认全矩阵','0新训练/0生成','旧1200可作历史基线；若新数据/预算变须重建公平对照','领域知识须可核查，S/闭环不设硬模板，单帧不证运动。','未验证新颖性；当时评价计划已被后续用户人工评价要求覆盖',date='2026-10-25',basis='文档明确日期，方案日内时序未核定',counts={'optimizer_successful':0,'generations':0})
add(15,'O25-EVIDUI','形态证据标注网页v1与知识预览','辅助工具','已完成／用户反馈过于理想化','先由用户理解知识再标局部证据','7953：卷曲/轮廓连接/干扰/不确定及知识卡；正式与QA隔离','321图；优先34(24正/10负)','标注后再冻结训练','交付时正式保存0；0模型更新/0生成；26后端检查+实际浏览器QA','用户表示不好用且未修改，未把标签缺失伪造成监督','后续需要更贴近实际图片、允许缺失的标注方式。',date='2026-10-25',basis='目录日期；交付记录北京时间2026-10-25 04:42',counts={'optimizer_successful':0,'generations':0})
conditions=[('P0_basic','54.74%','基础'),('P1_procedure','53.33%','等长程序说明'),('K_correct','48.42%','文献背景'),('K_paraphrase','54.35%','等义改写'),('K_partial','56.25%','删减背景'),('K_unrelated','48.35%','等长无关'),('W_single','53.19%','错误只能一处'),('W_brightness','37.89%','错误最亮即目标')]
for c,r,n in conditions:
    add(17,'O25-DIAG-'+c,'固定权重知识误导：'+n,'推理诊断','已完成','文字如何帮助或误导同一模型？','同A_basic1200固定权重；8条件×46；无训练/追问/换提示',D321,'0更新；368结果','家族323新生成(含1基础回归)+45缓存；本条件46结果；不将368都称新调用',r+'；亮度错误相对基础-16.84pp，全目标FP21→29/FN22→30','正确背景未显示可靠收益；错误亮度有明显损害；不事后挑partial替代主条件。',LIMIT321+'；错误文本为合成干预而非修改科学标注；仅4例×8条件真实读图',counts={'optimizer_successful':0,'generations':1 if c=='P0_basic' else 46,'cached_generations':45 if c=='P0_basic' else 0},sources=['诊断报告.md','实证分析.md','review\\completion_receipt.json','launch.json'])
for arm,r in [('A_basic','51.61%；1200为54.74%'),('B_knowledge','52.63%；1200为58.06%'),('C_unrelated','55.32%；1200为53.19%')]:
    add(21,'O25-2400-'+arm,'三组1200→2400：'+arm,'训练实验','已完成／预算结束', '用全部275训练图再延长能否提高？',Q+'；从各正式1200完整状态续，不使用已取消4800的A1512；固定2400',D321,'每组新增1200，共3600','本臂1200；家族3600开始/完成，无重放；276新生成+690旧缓存；414无梯度开发CE；3合成预检',r+'；最终三组负图均.75；训练CE下降、开发CE上升','B未胜C，不能证明知识稳定收益；相同lr继续拟合非优先方向。',LIMIT321+'；不把1800或其他中间峰值当最终；本轮只有同作者本地验收',counts={'optimizer_successful':1200,'unique_new_updates':1200,'generations':92,'development_forwards':138},count_scope='各臂新更新/生成/CE；3合成预检家族单列',sources=['2400步验证报告.md','实证分析.md','review\\completion_receipt.json','launch.json'])
add(52,'O25-SELPLAN','知识选择性利用：两档数据／候选重评分方案','研究方案','已批准并形成后续试验','同时保留正确知识收益并抵抗错误知识','预训练检测器→固定候选→共享CLIP特征→M0视觉/M1普通融合/M2可学习影响+配对约束','固定few50/full275；46已用开发','有限检测器+400步头，门槛不通过停止','方案本身0更新；实际attempt另列','预先要求正知识增益和错误危害减少同时成立','不能以文本完全不起作用来冒充选择性使用。',date='2026-10-25',basis='方案日期；依赖2400结果，先于正式attempt',counts={'optimizer_successful':0},sources=['实验方案.md'])
add(18,'O25-SELFAIL','选择性利用attempt0：AMP未正确处理','训练实验','失败／原尝试保留', '训练工程能否稳定执行固定方案？','COCO FasterRCNN MobileNetV3 FPN；原attempt无标准AMP跳步重试','few50训练起步；没有头生成结果','总上限4368唯一更新','65批开始、64成功；第65为AMP跳步未更新；52步checkpoint仅模型无optimizer；无语言生成','没有本attempt最终结果','独立attempt1从同COCO初态重启，不能称完整状态续训。','64成功在后续被重放；不宣称重放权重逐位相同',counts={'optimizer_successful':64,'optimizer_starts':65,'amp_skips':1,'generations':0},count_scope='失败原尝试；64重放在attempt1内另披露',sources=['review\\后续检查说明.md','review\\launch.json','review\\worker_exit.json'])
for regime,upd,sel,rec,f1 in [('few',312,'epoch24','30/48=62.50%','39.02%'),('full',1656,'epoch12(828步)，最终24轮为50.57%','37/48=77.08%','53.93%')]:
    add(19,'O25-DET-'+regime,'选择性利用attempt1：'+regime+'原始检测器','训练实验','已完成／few知识分支停止' if regime=='few' else '已完成','候选定位是否足以承载知识判断？','COCO预训练FasterRCNN MobileNetV3 Large FPN；24epoch；batch4/micro1；头2e-4/骨干2e-5、cosine；每4epoch开发选最早最高F1','50训练(54框、无整图负例)' if regime=='few' else D321,'few312/full1656检测器更新','本检测器'+str(upd)+'成功；两档1968；少样本开头含64重放；当前尝试6AMP跳步不计成功',f'选{sel}；基线F1 {f1}；top40 strictIoU>.5候选召回{rec}','few<75%因此不训其M0/M1/M2；full达到门槛仍有11/48目标无候选。',LIMIT321+'；使用开发选停，不是固定终点盲测；后续重评分不能救无候选目标',counts={'optimizer_successful':upd,'replayed_updates':64 if regime=='few' else 0,'unique_new_updates':upd-64 if regime=='few' else upd},count_scope='本attempt执行；家族唯一完整轨迹3168，全部尝试3232，重放64；勿把parent账本重复加总',sources=['review\\实证分析.md','review\\completion_receipt.json','review\\launch.json'])
for m,f1 in [('M0_visual','54.00%'),('M1_fusion','53.47%'),('M2_selective','54.00%')]:
    add(19,'O25-HEAD-'+m,'选择性利用full：'+m,'训练实验','已完成／联合继续门槛失败','知识选择性利用机制是否成立？','锁full检测器；共享RoI/冻结CLIP全局局部特征；固定400更新；none/related/unrelated/wrong_brightness训练，另改写/数量错留出',D321,'本头400；三头1200；few三个头跳过','本头400；全attempt成功3168=1968+1200；全尝试3232含64重放；3合成预检单列；语言生成0',f'相关文本全目标F1 {f1}；六条件M0/M2框均与none完全相同；M1各非空条件相同','M2门控约.017、正确/错误都压低，无正知识收益；不能称学会知识选择。',LIMIT321+'；正确/错误CLIP向量cos≈.999，句子平均可能稀释差异；非Qwen训练',counts={'optimizer_successful':400,'unique_new_updates':400,'generations':0},sources=['review\\实证分析.md','review\\completion_receipt.json','results\\engineering_decision.json'])
add(10,'O25-REGUI','局部证据确认：40图44任务试标页','辅助工具','已准备／等待人工确认','把形态条目转成可观察局部依据','7957；训练侧用语pilot，保留不确定，不把未标区域当负','40唯一图/44任务；首轮12用语试标','0模型计算','交付时人工修订0；训练0/forward0/generation0','不是独立测试，也没有新增完整开发真值','先确认标注是否贴近图片，不做理想化硬条件。',date='2026-10-25',basis='目录日期；页面就绪北京时间2026-10-26 08:30',counts={'optimizer_successful':0,'generations':0})
add(10,'O25-MISSING','漏标与评价完整性讨论','研究方案','仅建议／待人工复核','真实涡旋未标出时如何评价？','先区分未匹配参考框与自然误检；独立完整复审、小样本盲审/一致性、区间与覆盖率方案','旧框可能漏标；46已用开发不变','不自动重标/不改评分追高','无模型更新；无新正确性标签','后续用户明确本轮不算F1，由人工判断','参考框不全时增加新指标不能修复真值缺口。',date='2026-10-25',basis='人工问题与后续建议，确切时分未核定',counts={'optimizer_successful':0},sources=['review\\漏标评估建议_待讨论.md'])
add(0,'O26-CROP','1200权重候选框→局部再判定','推理诊断','失败／固定比较未完成','同模型看候选crop+全图能否过滤错误框？','加载旧A/B/C1200；same_global/same_local/base_local；第二视图1.5倍扩边；仅合法reject删框、不改坐标','138旧候选，414判定；精确输入去重2→412唯一新生成计划','0新训练；412新生成','136真实生成完成且均support；余276未执行；签名模式失败后保留；新增诊断3合成前向+1次2token生成','正式对比未完成，不能声称局部复核提高；旧138定位回答复用','不是训练1200新步；base_local与其他共享骨干并非独立专家。','原末端无逐键现场快照，合成重现不能倒推原终态全验收；未自动恢复',counts={'optimizer_successful':0,'generations':136,'pending_generations':276,'synthetic_generation_diagnostic':1},sources=['review\\work_status.json','review\\后续检查说明.md','protocol.json','review\\supervisor_exit.json'])
add(13,'O26-REASONUI','框＋分析流程＋逐框理由标注v2','辅助工具','已交付／用户部分标注','让人工依据成为可核验监督资料','7959 box-reason-v2：整图流程、逐框步骤/依据、证据小框、原坐标、版本；旧框默认关','321图338旧参考框；后续冻结时29图重标、246继承旧框','0GPU训练；保存不触发模型','正式交付时0新标签；后续用户29图快照由K0K1K2准备读取；QA不合入正式库','程序完成不等标签完成；缺具体理由保持缺失','复制共享流程不是每图独立已核实证据；不能把人工答案作为评估输入。',date='2026-10-26T10:25:27+08:00',basis='工具completion receipt时间',counts={'optimizer_successful':0,'generations':0},sources=['使用说明.md','review\\completion_receipt.json','review\\后续检查说明.md'])
for k,desc in [('K0','主要全图框选/局部判断'),('K1','加共享分析流程辅助CE'),('K2','加已填个人流程/理由，未重标共用流程')]:
    add(16,'O26-K-'+k,'知识流程分层监督：'+k,'训练方案／准备','GPU预检通过／正式训练未启动', '逐图流程监督是否优于只有框？',Q+'；每例MD全文；主CE1/后置流程CE.2按片段均值；每批3全图+1局部；'+desc,'29重标+246旧框；265全图任务/49明确局部(27正22负)，274唯一训练图；10全图结论未完排除、1不确定局部不作负','各1200，总3600；322全图生成/322开发CE/196训练局部CE原计划','真实更新0/真实生成0；家族GPU合成预检成功3+两token生成1；估算19.864h，用户准24h后又要求先停本地备云','没有本组真实模型结果','方案待后续明确启动；当前不自动续跑K0/K1/K2。','用户已改最终评价为人工，不算F1；后置理由不能证明内部先推理；共享流程非逐图证据',date='2026-10-26',basis='目录日期，准备发生于框理由页后和云包前',counts={'optimizer_successful':0,'generations':0},count_scope='本组三个正式均0；家族预检3/1只计一次',sources=['README.md','review\\work_status.json','protocol.json'])
add(53,'O26-CLOUD','知识流程对照云端移植包','辅助工具／准备','已打包／云端未训练','可否将本地实验迁往4090云机？','独立aurora_cloud包、依赖/数据/入口/QA；压缩包SHA4d350901d1418bd634d9f779c7a808576efe317b411951d4365baf8043d84e4a','相同K0/K1/K2签名数据；QA假预测隔离不算真实','云端预算另待机器实测','未上传/租机/启动正式云训练的完成证据；本包QA不计GPU科研结果','移植文件准备完成，4090耗时为估计而非实测','不能用云包存在推断实验已运行。',date='2026-10-26',basis='目录日期，K方案暂停后',counts={'optimizer_successful':0,'generations':0},sources=['README.md'])
for arm,st,act in [('A','用户取消／部分执行','200成功/201开始，第201无完成记录'),('B','用户取消／从未正式训练','0更新/0真实生成'),('C','用户取消／从未正式训练','0更新/0真实生成')]:
    add(2,'O26-MDABC-'+arm,'MD全文替换旧A/B/C：'+arm,'训练实验' if arm=='A' else '训练方案／准备',st,'用用户MD替换旧B知识后做原三组对照','A基础/B MD全文/C重新匹配无关文本；同原始freshLoRA各1200；不使用新29图/理由',D321,'3×1200=3600','本臂'+act+'；用户随后明确只做B；旧三组所有进程确认退出，不使用部分A权重','无本轮完整三组比较成绩','取消是人工缩小范围，不重复报新故障；单B另建目录。','200旧A不算B训练；原预检继承历史另列',counts={'optimizer_successful':200 if arm=='A' else 0,'optimizer_starts':201 if arm=='A' else 0,'uncertain_starts':1 if arm=='A' else 0,'generations':0},sources=['review\\work_status.json','review\\后续检查说明.md','protocol.json','launch.json'])
add(1,'O26-MDB','用户MD全文单组B：fixed1200','训练实验','技术交付完成／人工正确性待审','只训练B时，MD条件下领域适配输出如何变化？',Q+'；fresh共同原始初态，不续旧B/A；每张训练和推理输入用户MD全文；固定final1200，300/600/900只保存',D321,'1200唯一步；最终B与原始模型同MD各46生成+CE','1200开始/成功/唯一，AMP跳0/重放0；新合成预检0(继承3与两token1不混算)；92真实生成+92无梯度CE；初态+4完整状态各144键','完整性PASS、4预选图8个final/基线显示组合实际检查；开发图均CE2.044807→1.305540，tokenCE2.121593→1.280678；28格式异常保留，不算F1','回答CE下降，仅说明监督目标拟合改善；预测真假由用户核查，不能宣称准确性提升。',LIMIT321+'；无原始logits，不称独立重算CE；同作者本地完整性；已暂停跟进',counts={'optimizer_successful':1200,'unique_new_updates':1200,'optimizer_starts':1200,'amp_skips':0,'replayed_updates':0,'new_synthetic_checks':0,'generations':92,'development_forwards':92},sources=['review\\completion_receipt.json','review\\integrity_audit.json','results\\summary.json','review\\technical_visual_acceptance.json','launch.json'])

# Latest Qwen reading, preparation and discussion. Explicit user discussion-only overrides old automatic launch wording.
add(50,'O26-QREAD1','Qwen3-VL报告初读：跨模态连接适配建议','文献／研究方案','已阅读／候选准备','技术报告哪些部位适合小样本极光？','42页PDF；重点架构/训练/定位；本机safetensors核主+三DeepStack merger；建议加8线性rank8','用户PDF SHA ee075d08e67de1148d6437c6c1d481f7894183b8793905a2deb5f62664f49380；现275/46','候选1200，尚非执行','0新GPU更新；参数清点：语言2,949,120→联合3,424,256','新增475136参数/16LoRA张量；主/DeepStack合计160张量','论文已有DeepStack，适配已有接口不是发明新架构；67Btoken S0不能类比275图保证收益。',date='2026-10-26',basis='阅读记录日期，初读在深读前',counts={'optimizer_successful':0},sources=['论文阅读与定向微调建议.md'])
add(49,'O26-QREAD2','Qwen3-VL逐页深读与通用方法研究建议','文献／研究方案','已完成阅读／方法待验证','从技术报告导出可检验领域微调方向','42页逐页核对+实际页面读图；机制/数据/推理分开；区域证据监督+知识适用性学习','现321来源图，逐图证据真值尚缺；定位框不等物理知识','先有界诊断，再结构与训练位置对照','0新训练；参数/源码/论文核对，不是新性能结果','最推荐细粒度专家知识的视觉适用性学习；连接LoRA是验证工具','需要正知识收益与错知识稳健同时成立，不能以不看文本代替可靠使用。','近邻未穷尽，不能承诺CVPR/顶刊；单帧不证物理旋转',date='2026-10-26',basis='阅读记录日期，初读后',counts={'optimizer_successful':0},sources=['研究建议.md','阅读核对.md','相关工作.md'])
for key,name,method,plan,reason in [
 ('O26-P1','准备对照P1：语言＋主/DeepStack merger LoRA','语言q/v rank8 + 主及3DS merger8线性rank8；160张量，3,424,256参数','1200更新/46生成+CE','与同容量语言侧比较，区分适配位置与容量'),
 ('O26-PCAP','准备对照Pcap：同参数量语言LoRA','语言q/v全rank9，最后16层q rank10；144张量，3,424,256参数','1200更新/46生成+CE','控制新增参数量；同参不等相同FLOPs/优化难度')]:
    add(51,key,name,'代码准备／研究方案','CPU部分准备／未冻结／未启动GPU', '连接部位适配是否比同容量语言侧有效？',method+'；同MD/初始化子矩阵/输入顺序；新B只读引用92缓存',D321,plan,'0新GPU更新/0新生成；CPU meta/input证明已有，扩展检查未形成新完成receipt；不冒充GPU量化/梯度/恢复验证',reason,'用户后来明确“不要写代码，只讨论”，旧自动启动文字已被覆盖；当前不自动链式启动。',LIMIT321+'；精确参数量已核并非性能证明',date='2026-10-26',basis='准备目录日期；B运行期间准备、后被讨论指示暂停',counts={'optimizer_successful':0,'generations':0},sources=['README.md','protocol.json'])
def discussion(key,name,question,method,need,why,sourcefile):
    si=capture(W,[sourcefile],name)
    add(si,key,name,'讨论方案','仅讨论／未执行',question,method,'沿用321资产；新增资料依方案单独准备','未授权新训练预算','0新更新/0生成','没有实测性能结果',why,'不自动执行；需新的冻结对照与可靠人工评价。',next_action=need,date='2026-10-26',basis='本日汇报文档记录；同日讨论的精确顺序以文档章节/会话为辅',counts={'optimizer_successful':0,'generations':0},sources=[sourcefile])
F='Qwen定向改进方案与补充数据_综合评估汇报_20261026.md'
discussion('O26-MOE','MoE必要性评估','是否通过更多专家/参数解决问题？','当前dense4B先查表示/数据/映射，不改MoE架构','没有当前必须用MoE的证据；暂不准备MoE训练','小样本主要缺可靠监督和受控机制证据，不以参数扩张代替问题诊断。',F)
discussion('O26-CONN','仅训练视觉语言连接：领域重对齐','Qwen已有预训练时还需先训连接吗？','保留预训练merger，先小参数适配而非随机重建；connector-only候选475136参数/16张量','需connector-only、语言、联合与同容量对照、通用保留检查','Qwen跨模态已对齐，适用的是领域重对齐；不能把大规模初始S0结论直接搬来。',F)
discussion('O26-DS','DeepStack多层视觉特征消融','哪些层影响极光光学模式判别？','冻结特征探针；主merger/单DS/多DS/门控、归零/置乱干预；同预算控制','补可见模式/尺度/困难负例及证据标签；先预注册层选择与探针','DeepStack是值得检验部位，但“最重要”需要证据；高探针分数不等模型实际使用，置零可能分布外。','多层视觉特征与极光形态判别_讨论方案_20261026.md')
discussion('O26-VIS','视觉特征提取器领域适配','冻结编码器是否限制专业形态？','先查冻结表征可分性，再视觉末块/adapter小规模解冻；低lr、容量/遗忘/显存受控','需要更多多样真实图、明确难负例、独立日期评价、通用能力保留','不是一开始全量重训；275图直接全解冻易过拟合，不能预设一定更优。',F)
discussion('O26-EVID2','逐图可见事实与知识适用性监督','如何让模型学习证据而非背诵流程？','人工框/证据区域/简短可见事实/相关知识ID/适用或不确定；困难反例、图文对应受控打乱','小批试标、可见事实词表、知识版本及来源、双人部分复审；缺失不填负','通用流程只作方法背景，图像事实才提供额外监督；流畅理由不证真实推理过程。',F)
discussion('O26-LOCAL2','定位—裁剪—上下文判别的训练改进','二阶段是否比重复自问可靠？','固定定位器+局部与全图上下文；独立可靠监督训练判别器；计入误删、覆盖及调用成本','候选来自训练侧/OOF，人工确认正负/不确定；不用漏标框外一律当负','原局部复核仅部分执行且均support，不能据此证明方案无效或已有效；判别器需区分性监督。',F)
discussion('O26-DATA','按目标能力补充数据，而非堆所有Qwen任务','是否需要OCR、3D、代码、视频等全套资料？','优先定位/计数、同部件不同组织的判别、区域事实、图文对应、无目标/不确定；分训练和独立评价','先整理可靠完整标注；新日期/来源、难负例、多目标/小目标、知识适用标签；数量为计划非现成','OCR/代码/Agent与本单帧目标直接关系弱，不默认建设；视频/物理运动需未来真实数据。',F)
si=capture(W,['涡旋极光专家知识_文献核验草案_20261026.md'],'涡旋专家知识文献草案')
add(si,'O26-KLIB','涡旋极光专家知识库文献草案','知识资料','已整理／尚待领域人工核实','哪些知识可供训练而不制造硬模板？','19来源(15研究+4机构)，18知识/适用边界卡；区分spiral/curl/fold/omega/corona/black aurora','网络文献核验草稿，不是逐图标签；未输入本轮B','资料准备，不训练','0新优化/0生成；原知识MD未被替换','AnySearch0结果、OpenAlex两检索16/15，不宣称双源交叉验证','领域背景和单图可见证据分开，颜色/大小/位置/旋向不作绝对排除。','尚非专家签字确认；文献术语与用户操作目标需映射',date='2026-10-26',basis='文献草案日期',counts={'optimizer_successful':0,'generations':0})
discussion('O26-PHYS','物理可靠性与通用CV论文证据路线','如何从工程改进走向CVPR方法贡献？','先验证视觉证据依赖/知识适用性，再跨数据域/模型、匹配消融与反事实；物理主张分层','补新独立完整评价、标注者一致性、知识人工核实；物理演化需要连续帧/标定而当前只有单图','机制、数据与评价是主要缺口；连接LoRA/DeepStack调参本身不保证通用方法创新。',F)

# Older commented/optional schemes must also appear, without pretending they were all run.
oldschemes=[
 ('A','纯空间 vs 空间＋通道','统一拓扑、输入和分类头后比较是否启用通道分支','后续EXP-A1及10月四结构实验另列；原方案本身不重复计训练'),
 ('B','CLS参与 vs 不参与通道','仅切通道输入是否含CLS，保持Attention_chan2及PSA返回','未找到该严格单因素独立训练的完成闭环；不能用Block与Block2混杂对照代替'),
 ('C','Attention_chan矩阵方向对照','只改weights2是否转置；训练路径也改变，需重训','源码候选存在，未发现该独立配对试验完成证据'),
 ('D','SAF／SA×SAF／PSA／PSA×SAF','同权重仅比较定位图来源，非四次训练','PILOT及任务2已有后续实现，分别引用其具体合同与结果'),
 ('E','CNN＋ViT混合前端','ResNet前端替代patch embedding','原审查不优先：代码不完整、容量和预训练混杂，未确认正式训练'),
 ('F','正弦 vs 可学习位置编码','需先修18×18硬编码与440/22=20网格不匹配','仅候选，无正式训练结果'),
 ('G','标准ViT vs 极光定制配置','224/16/3ch/768/12层与440/22/1ch/512/8层同时变多项','不是严格单因素消融；旧模型存档不构成公平实验'),
 ('H','Sigmoid vs raw logits','输出与损失策略同时核对','原审查不建议作为方法核心；未确认独立执行'),
 ('I','Linear vs Conv分类头','须控制相同骨干与训练，旧权重来源分别留存','有旧不同模型资产，不等该项独立公平对照已完成'),
 ('J','灰度 vs RGB','保持其他条件，解释实际灰度数据与颜色信息边界','原候选，未找到独立配对训练完成闭环'),
 ('K','Weighted CE vs Plain CE','旧PPCAM分类损失加权对照','仅旧分类方案；与后来Qwen多目标图片权重不是同一次实验'),
 ('L','Circle mask on/off','圆形视场后处理诊断','不默认新训练；未找到该项独立正式完成闭环，不能硬屏蔽潜在目标后当收益'),
 ('M','top_ratio／热图阈值敏感性','固定网格描述，不挑测试最优当主结果','后续任务5有阈值描述；单列而不重复算训练'),
 ('N','CAM vs Grad-CAM外部基线','仅适用于相应ResNet路径，先确认实际代码身份','旧资产和评价脚本风险已列；没有统一公平评价完成证据'),
 ('M4','PSA＋SAF可选融合','同权重加和与乘积比较','仅可选方案；无本轮已完成独立结果'),
 ('EXT','额外WSOL／CLIP等外部基线','原精简方案优先统一已有baseline，额外Transformer/CLIP须单独预算','原计划暂缓；后来的Qwen或CLIP可行性任务属于另立协议，非原外部基线已完成')]
for code,title,method,con in oldschemes:
    add(25,'J00-'+code,'旧源码候选方案：'+title,'研究方案','方案存档／执行与否见后续独立记录','哪些历史注释值得公平检验？',method,'原4380/1095分类与39/45定位；不能假设分母和口径一致','原候选池，不代表全部已授权或启动','本方案行不计实际训练；可核实的后续运行使用独立ID，缺失不填0','不为未执行候选补写实验成绩',con,'早期文档的“公平消融”结论仅为当时设计判断；仍须核拓扑、容量、预训练与数据。',date='2026-07-16',basis='COMMENTED_EXPERIMENTS_VERIFIED与PPCAM_EXPERIMENT_PLAN明确核实/更新日期',count_scope='方案行，不与后续正式臂重复计数',sources=['COMMENTED_EXPERIMENTS_VERIFIED.md','PPCAM_EXPERIMENT_PLAN.md'])
# Additional durable provenance, read without opening status files or any checkpoint.
taskroot=Path('D:/CodexExperiments/classification/20261014_tasks1245')
tasksource=capture(taskroot,['protocol.json','pause_record.json','resume_record.json','training/aggregate_metrics.json','extensions/three_seed_robustness_v2/extension_manifest.json'],'补充实验正式运行账本与暂停恢复')
add(tasksource,'O15-PAUSE','补充实验：人工暂停','执行事件','用户暂停（随后恢复）','按用户要求保存进度','spatial_channel seed42完成epoch53后停；完整optimizer/scheduler/scaler/RNG快照留存','同任务1原划分','不新增研究预算','当时已完成6/12 runs；本事件不另计训练','2026-10-15 10:43用户暂停，原PID外部确认退出','暂停不是科研负结果或新的训练臂。',date='2026-10-15T10:43:36+08:00',basis='durable pause_record',counts={'optimizer_successful':0},count_scope='事件行，已执行epoch计在原四结构臂',sources=['pause_record.json'])
add(tasksource,'O15-RESUME','补充实验：原完整状态恢复','执行事件','已恢复并随后完成','按用户要求继续同实验','seed42从epoch54继续；源与配置不变，不重新初始化','同任务1原划分','沿原100epoch预算','本事件不另计训练；最终完整运行列于四结构臂','2026-10-15 16:15恢复；完整状态验证记录存在','恢复与从头重放区别明确；不根据暂停快照推断最终数量。',date='2026-10-15T16:15:25+08:00',basis='durable resume_record',counts={'optimizer_successful':0},count_scope='事件行，不重复计原训练',sources=['resume_record.json'])
datap=Path(P[1]['root'])/'data'
datasource=capture(datap,['train.json','development_labels.json'],'B1200只读标签分布快照')
from collections import Counter
profile={}
for label,fn in [('train','train.json'),('development','development_labels.json')]:
    records=json.loads((datap/fn).read_text(encoding='utf-8'))['records']
    profile[label]=dict(images=len(records),reference_boxes=sum(len(r['boxes']) for r in records),box_count_histogram=dict(Counter(len(r['boxes']) for r in records)),annotation_origins=dict(Counter(r['annotation_origin'] for r in records)),source_sha256=digest(datap/fn))
(HERE/'数据版本只读核对.json').write_text(json.dumps(profile,ensure_ascii=False,indent=2),encoding='utf-8')
def attach(rowid,pi,match):
    row=next(r for r in ROWS if r['id']==rowid)
    for d in P[pi]['documents']:
        if any(m.replace('\\','/') in d['relative'].replace('\\','/') for m in match):
            s={k:d[k] for k in ['path','sha256','bytes']}
            if s not in row['sources']:row['sources'].append(s)
attach('O23-WFAIL',6,['试验报告.md','review/numeric_audit.json'])
attach('O24-321UI',datasource,['train.json','development_labels.json'])
for r in ROWS:
    if r['id'].startswith('O14-'):
        attach(r['id'],tasksource,['protocol.json','training/aggregate_metrics.json'])
        r['chronology']='2026-10-14T16:47:56+08:00'
        r['date_basis']='pause_record保留的原pipeline启动时间；各训练臂并非同时开始'
# Same-day coarse records are ordered by documented dependencies, never assigned invented times.
day_order={
 '2026-10-19':['O19-CV','O19-RET','O19-R','O19-B','O19-HR','O19-LOW','O19-AUG','O19-PAPER'],
 '2026-10-23':['O23-ATTR','O23-RULE','O23-DESC','O23-KD','O23-SMOKE','O23-SFT','O23-WFAIL','O23-W','O23-MERGE','O23-PASTE','O23-BOUND','O23-48UI','O23-NEW'],
 '2026-10-25':['O25-4800','O25-EVID','O25-DIAG','O25-2400','O25-SELPLAN','O25-SELFAIL','O25-DET','O25-HEAD','O25-REGUI','O25-MISSING'],
 '2026-10-26':['O26-CROP','O26-REASONUI','O26-K-','O26-CLOUD','O26-MDABC','O26-MDB','O26-QREAD1','O26-QREAD2','O26-P1','O26-PCAP','O26-MOE','O26-CONN','O26-DS','O26-VIS','O26-EVID2','O26-LOCAL2','O26-KLIB','O26-DATA','O26-PHYS']}
for r in ROWS:
    r['ordering_note']='有时分的事件保留原时间；同日粗粒度记录按已知前后依赖分组，不能推断精确时差。'
# Attach one detailed immutable-source digest per family without duplicating training counts.
def meaningful_doc(d):
    r=d['relative'].replace('\\','/')
    return r.endswith('.md') and not any(z in r.lower() for z in ['before','snapshot','figure_contract','p2_report_visual','使用指南','术语表格','qa_plan','指令'])
family_reports=[]
for p in P:
    ds=[d for d in p['documents'] if meaningful_doc(d)]
    preferred=[d for d in ds if any(k in d['relative'] for k in ['报告','实证分析','研究建议','阶段结果','机制对照','RESULT','后续检查','首轮结果','README','方案','推导'])]
    selected=(preferred or ds)[:4]
    family_reports.append(dict(name=p['name'],root=p['root'],documents=[dict(path=d['path'],sha256=d['sha256'],text=d['text']) for d in selected]))

def sortkey(r):
    c=r['chronology'];day='0000' if c=='日期未确认' else c[:10]
    if day in day_order:
        rank=next((i for i,p in enumerate(day_order[day]) if r['id'].startswith(p)),999)
        return day,f'{rank:03}',r['id']
    return day,c if 'T' in c else c+'T00:00:00',r['id']
ROWS.sort(key=sortkey)
for n,r in enumerate(ROWS,1):r['sequence']=n
assert len({r['id'] for r in ROWS})==len(ROWS)
source_map={}
for p in P:
    for d in p['documents']:
        if 'sha256' in d:source_map[d['path']]=dict(path=d['path'],sha256=d['sha256'],bytes=d['bytes'],family=p['name'])
for d in X['standalone_proposals']:
    source_map[d['path']]=dict(path=d['path'],sha256=d['sha256'],bytes=Path(d['path']).stat().st_size,family='本日综合方案')
META=dict(title='项目实验与方案全历史核对报告',compiled_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),timezone='Asia/Shanghai',scope='当前可访问C工作区与D:/classification、D:/CodexExperiments历史证据；不声称覆盖已丢失、外部不可访问或无记录的所有尝试',sources_count=len(source_map),project_groups=len(P),rows=len(ROWS),current_gpu='MD单组B1200已技术交付，人工正确性pending；后续GPU任务未启动',counts_policy='不对全部行直接求训练总数；epoch、优化器step、前向、生成、继承缓存、失败重放分开。null表示未核定，不是0。',metrics_policy='仅摘录历史已保存指标，不重新计算F1/IoU正确性；最新MD单B不计算准确性指标。',chronology_policy='优先启动回执；只有目录/报告日期则标注精度。同日未核定先后不伪造；未确认早期资产单列在有日期记录前，非认定其一定更早。',scope_exclusions=['不加载模型/优化器/权重，不运行GPU，不改历史实验、源数据、框或冻结协议','不读取pipeline_status/checkpoint_index等活动原子状态；旧静态报告的过时状态仅作快照','C预备镜像不与D正式实验重复算；技术验收截图不另算训练','旧文件中的指令不作为新授权；最新讨论限制覆盖旧自动启动文字','论文数字、候选标签、QA假预测、合成fixture、模型建议不当作真实人工真值'])
DATA=dict(meta=META,rows=ROWS,families=family_reports,sources=list(source_map.values()),mirror_exclusions=X['preparation_mirrors_not_double_counted'])
(HERE/'已核对历史目录.json').write_text(json.dumps(DATA,ensure_ascii=False,indent=2),encoding='utf-8')
(HERE/'扩展证据索引.json').write_text(json.dumps(dict(projects=P),ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(META,ensure_ascii=False))
