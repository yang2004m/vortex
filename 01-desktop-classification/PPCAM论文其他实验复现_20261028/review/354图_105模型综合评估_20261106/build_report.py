"""Bilingual tables, portable review HTML and descriptive report for354 images."""
from pathlib import Path
import collections,datetime,hashlib,html,json,shutil,statistics,sys
from openpyxl import Workbook,load_workbook
from openpyxl.styles import Font,PatternFill,Alignment
ROOT=Path(__file__).resolve().parent
read=lambda p:json.loads(Path(p).read_text(encoding='utf-8'))
def save(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
FIELDS=['classification_macro_f1','localization_precision_iou50','localization_recall_iou50','localization_f1_iou50','negative_false_box_rate']
CORE=['B11','U0','U3','U6']
def fmt(r,k):return f"{r[k+'_mean']*100:.2f} ± {r[k+'_sample_sd']*100:.2f}"
def main():
    out=Path(read(ROOT/'latest_run.json')['run']);scope=read(out/'evaluation_scope.json');summ=read(out/'configuration_summary.json');filtered=read(out/'filtered_configuration_summary.json');full=read(out/'all_model_metrics.json');filt=read(out/'filtered_model_metrics.json');data=read(out/'data/review_data.json');captions=read(out/'figure_captions.json')
    tabledir=out/'tables';tabledir.mkdir(exist_ok=True)
    sortedsummary=sorted(summ,key=lambda r:-r['localization_f1_iou50_mean']);look={r['configuration']:r for r in summ};fl={r['configuration']:r for r in filtered}
    limits=[f"354张由150张人工确认正例和204张用户确认负例组成；每张正例只评价一个人工确认的主要目标框。",f"150个框中{150-scope['manually_adjusted_positive_boxes']}个直接保留了所选模型候选坐标，{scope['manually_adjusted_positive_boxes']}个经过人工修改或绘制。这是候选辅助标注的一致性评价，不是独立盲测。",f"120张存在已知训练/验证帧名重叠：原100张中24张、新50张中21张、负类204张中75张。排除后为234张（105正例、129负例）；帧名排除不保证事件或日期独立。",'分类以原始logit≥0为正类，主指标为两类宏平均F1；另附逐类precision/recall/F1/support、加权和微平均。CLASS0的分类头未训练，只作诊断。','定位保持原objectness≥0.3、first-valid单框解码、IoU≥0.5；不以图像分类概率过滤框。正例错位框计FP+FN，正例空输出计FN，负例每个预测框计FP。','每种配置的3个种子都保留，报告均值±样本标准差（ddof=1）；这不是置信区间，也未进行显著性检验。','全部使用原固定final预测；不挑权重、不调阈值、无新增训练或推理。旧B11与U0执行方式不同，不能将二者全部差异归因于解冻。','此次只合并原100张、新50张、负类204张的既有输出；新Event/黄河站运行中的BF16历史数值差异不混入本354张结果。']
    md=['# 354张真实图像：105模型定位与分类评估','',f"生成时间：{datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()}。35种配置×3种子；37,170条逐图记录。",'', '## 核心结果（%，均值±样本标准差；n=3）','','|配置|分类宏F1|定位Precision|定位Recall|定位F1@0.5|负类出框率|','|---|---:|---:|---:|---:|---:|']
    for k in CORE:md.append('|'+k+'|'+'|'.join(fmt(look[k],f) for f in FIELDS)+'|')
    md+=['','## 排除已知帧重叠后的234张','','|配置|分类宏F1|定位Precision|定位Recall|定位F1@0.5|负类出框率|','|---|---:|---:|---:|---:|---:|']
    for k in CORE:md.append('|'+k+'|'+'|'.join(fmt(fl[k],f) for f in FIELDS)+'|')
    md+=['','## 对本批数据的描述','','- U6在本批人工确认标注上的分类宏F1和定位F1均值最高；三种子均完整展示，未选择最漂亮的单次结果。','- 原96次消融用于检查PSAM、回放、定位损失等模块；当前数据与候选来源有关，不能由本表单独证明PSAM的独特增益或论文创新成立。','- 完整配置排名可在网页按分类或定位排序；表格排序不会改变固定权重、阈值或标注。','','## 全部35种配置','','|配置|分类宏F1|定位Precision|定位Recall|定位F1@0.5|负类出框率|','|---|---:|---:|---:|---:|---:|']
    for r in sortedsummary:md.append('|'+r['configuration']+('（分类头未训练）' if not r['classifier_trained'] else '')+'|'+'|'.join(fmt(r,f) for f in FIELDS)+'|')
    md+=['','## 统计口径与限制','']+['- '+s for s in limits]
    md+=['','## 图表与下载','','- figures/zh、figures/en：5类图，中英各一套，每张PDF/SVG/300dpi PNG及灰度预览。','- tables/全部结果.xlsx：354图、234图的三种子和逐模型指标、逐类指标与样本来源。','- tables/table_*：中英文CSV、LaTeX三线表及Markdown表。','- 全部37170条逐图评估.csv：逐图原始logit、预测框、人工框、IoU与计数。','- gallery.html：全部354张可按模型、种子、正负类、错误类型筛选，绿色为人工确认主框、橙色为预测框；只读不修改标注。','- annotation_snapshot、input_sha256.json、metrics_receipt.json：本次标注快照、输入指纹与计算校验。','- 原100张现位于classification/000/1；按原SHA逐图确认后引用，不因路径移动更换图片。']
    (out/'354张评估报告.md').write_text('\n'.join(md)+'\n',encoding='utf-8')
    for lang in ['zh','en']:
        headers=['配置','分类宏F1 (%)','定位Precision (%)','定位Recall (%)','定位F1@0.5 (%)','负类出框率 (%)'] if lang=='zh' else ['Configuration','Classification macro F1 (%)','Localization precision (%)','Localization recall (%)','Localization F1@0.5 (%)','Negative box rate (%)']
        import csv
        for name,rows in [('all35',sortedsummary),('core354',[look[k] for k in CORE]),('core234',[fl[k] for k in CORE])]:
            content=[[r['configuration']+(' *' if not r['classifier_trained'] else '')]+[fmt(r,f) for f in FIELDS] for r in rows]
            with (tabledir/f'table_{name}_{lang}.csv').open('w',encoding='utf-8-sig',newline='') as f:w=csv.writer(f);w.writerow(headers);w.writerows(content)
            note='均值±样本标准差，n=3；候选辅助人工标注，非独立盲测。* 分类头未训练。' if lang=='zh' else 'Mean±sample SD over3 seeds. Candidate-assisted annotations; not an independent blind benchmark. * Untrained classifier.'
            (tabledir/f'table_{name}_{lang}.md').write_text('| '+' | '.join(headers)+' |\n|'+'---|'*len(headers)+'\n'+'\n'.join('| '+' | '.join(row)+' |' for row in content)+'\n\n'+note+'\n',encoding='utf-8')
            short=['配置','分类宏F1','定位P','定位R','定位F1','负类出框率'] if lang=='zh' else ['Configuration','Macro F1','Loc. P','Loc. R','Loc. F1','Neg. box rate']
            tex=['% Percent values. '+note,'\\begin{tabular}{lrrrrr}','\\toprule',' & '.join(short)+' \\\\','\\midrule']
            tex+=[' & '.join([row[0].replace('_','\\_')]+[x.replace(' ± ',' $\\pm$ ') for x in row[1:]])+' \\\\' for row in content]
            tex+=['\\bottomrule','\\end{tabular}'];(tabledir/f'table_{name}_{lang}.tex').write_text('\n'.join(tex)+'\n',encoding='utf-8')
        (tabledir/f'captions_{lang}.md').write_text('\n\n'.join('### '+r['id']+' — '+r['title']+'\n\n'+r['caption'] for r in captions if r['language']==lang),encoding='utf-8')
    wb=Workbook();wb.remove(wb.active)
    for title,rows in [('Summary354',summ),('Summary234',filtered),('Models354',full),('Models234',filt),('PerClass',read(out/'per_class_metrics.json')),('Samples',read(out/'sample_manifest.json'))]:
        ws=wb.create_sheet(title);keys=list(rows[0]);ws.append(keys)
        for r in rows:ws.append([json.dumps(r[k],ensure_ascii=False) if isinstance(r[k],(list,dict)) else r[k] for k in keys])
        ws.freeze_panes='B2';ws.auto_filter.ref=ws.dimensions
        for cell in ws[1]:cell.fill=PatternFill('solid',fgColor='203A54');cell.font=Font(name='Arial',bold=True,color='FFFFFF');cell.alignment=Alignment(wrap_text=True)
        ws.row_dimensions[1].height=44
        for i,key in enumerate(keys,1):
            from openpyxl.utils import get_column_letter
            ws.column_dimensions[get_column_letter(i)].width=min(42,max(15,len(key)*.72))
    wb.save(tabledir/'全部结果.xlsx');check=load_workbook(tabledir/'全部结果.xlsx',read_only=True,data_only=True)
    assert check['Summary354'].max_row==36 and check['Models354'].max_row==106 and check['Samples'].max_row==355 and check['PerClass'].max_row==421
    check.close()
    payload=dict(full=summ,filtered=filtered,models=full,filtered_models=filt,scope=scope,limits=limits)
    template=(ROOT/'report_template.html').read_text(encoding='utf-8')
    (out/'index.html').write_text(template.replace('__PAYLOAD__',json.dumps(payload,ensure_ascii=False,separators=(',',':')).replace('</','<\\/')),encoding='utf-8')
    shutil.copyfile(ROOT/'gallery.html',out/'gallery.html')
    for lang in ['zh','en']:
        (out/f'figures_{lang}.html').write_text('<!doctype html><meta charset="utf-8"><title>354图图表</title><style>body{font:16px Arial;max-width:1100px;margin:24px auto;padding:16px}img{max-width:100%;display:block;border:1px solid #ddd}p{line-height:1.6}</style><a href="index.html">返回分析页</a>'+''.join('<h2>'+html.escape(r['title'])+'</h2><p><a href="figures/'+lang+'/'+r['id']+'.pdf">PDF</a> · <a href="figures/'+lang+'/'+r['id']+'.svg">SVG</a> · <a href="figures/'+lang+'/'+r['id']+'.png">PNG</a></p><img src="figures/'+lang+'/'+r['id']+'.png"><p>'+html.escape(r['caption'])+'</p>' for r in captions if r['language']==lang),encoding='utf-8')
    print(json.dumps(dict(status='REPORT_AND_TABLES_READY',out=str(out)),ensure_ascii=False),flush=True)
if __name__=='__main__':main()
