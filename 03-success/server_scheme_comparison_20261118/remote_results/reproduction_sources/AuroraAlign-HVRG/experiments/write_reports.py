"""Generate reports from this run's observed artifacts; preserve explicit pending states."""
import sys,json
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from hvrg_utils.common import P,ensure_dirs,md_table

def main():
 p=ensure_dirs();out=p['out_reports'];result=p['out_results']
 def report(name,title,body):
  (out/name).write_text('# '+title+'\n\n'+body+'\n',encoding='utf-8')
 def table(path):
  return pd.read_csv(path).to_string(index=False) if path.exists() else '未执行：没有修正协议产物。'
 # Actual generated text is displayed with provenance; no visual accuracy is inferred.
 for cond,name,title in [('G','global_caption_analysis.md','整图描述'),('L','local_caption_analysis.md','局部描述'),('C','context_caption_analysis.md','上下文描述'),('H','hierarchical_caption_analysis.md','全局条件局部描述')]:
  file=p['out_global']/'global_captions.csv' if cond=='G' else p['out_patch']/'patch_captions.csv'
  if not file.exists():report(name,title,'已实现未运行；没有新生成描述。');continue
  data=pd.read_csv(file);data=data if cond=='G' else data[data.condition==cond]
  field='global_description' if cond=='G' else 'local_description'
  schema=data.schema_success.astype(str).str.lower().eq('true')
  body=f'实际记录数：{len(data)}；schema合格：{int(schema.sum())}。这不是专家正确率。\n\n'
  body+='\n\n'.join(str(r.image_id)+': '+str(r.get(field,'')) for _,r in data.head(3).iterrows())
  report(name,title,body)
 costs=[]
 for kind,directory in [('global',p['out_global']),('patch',p['out_patch'])]:
  raw=directory/(kind+'_captions.jsonl')
  if raw.exists():
   rows=[json.loads(s) for s in raw.read_text(encoding='utf-8').splitlines() if s.strip()]
   costs.append([kind,len(rows),sum(r.get('seconds',0) for r in rows),sum(r.get('input_tokens',0) for r in rows),sum(r.get('output_tokens',0) for r in rows),max([r.get('peak_memory_gb',0) for r in rows]+[0])])
 report('inference_cost_analysis.md','推理成本',md_table(costs,['阶段','实际调用（含失败重试）','秒数','输入Token','输出Token','峰值GB']) if costs else '未执行新4B生成；不能复用旧短输出吞吐量。')
 report('ablation_results.md','修正协议消融',table(result/'phase6/reranking_summary.csv')+'\n\n折均值与图像微平均不可混用，微平均另见reranking_micro.csv。')
 report('statistical_analysis.md','配对统计',table(result/'phase6/reranking_paired.csv')+'\n\n分组为现有date_group；缺日期组的独立事件属性未核实。不能把候选或Caption当独立样本，不能单凭该诊断声称因果或正式显著性。')
 gate=result/'phase7/summary.json'
 report('reliability_fusion_results.md','可靠性门控',json.dumps(json.loads(gate.read_text()),ensure_ascii=False,indent=2) if gate.exists() else '已实现未运行；必须先通过仅内层验证的冻结融合准入。')
 report('failure_case_analysis.md','失败案例分析','逐图候选ID、框、分数和定位IoU见修正协议phase6/reranking_per_image.csv。' if (result/'phase6/reranking_per_image.csv').exists() else '未执行新重排序，尚无新修复/退化案例；不沿用旧案例作修复证明。')
 lines=['# 修正协议研究状态','', '旧报告和旧结果保留在项目原目录，不能作为修正协议的验证结果。','']
 for name,file in [('候选选择','phase1/selection.json'),('冻结重排序','phase6/gate_admission.json'),('可靠性门控','phase7/summary.json'),('正式CV检查','phase8/full_cv_check.json')]:
  path=result/file;lines+=['## '+name,'',json.dumps(json.loads(path.read_text()),ensure_ascii=False,indent=2) if path.exists() else '未执行','']
 lines+=['## 结论边界','','未完成有效生成、同预算冻结对照及独立评价时，不能判断层次化语义是否有效。没有专家复核，不能将JSON有效或相似度解释为形态正确性。实际重排序结果以同目录CSV为准，不硬编码正/负结论。']
 report('FINAL_RESEARCH_CONCLUSIONS_中文.md','修正协议研究状态','\n'.join(lines[2:]))
 for name in ['caption_quality_audit.md','embedding_alignment_analysis.md','frozen_reranking_results.md','full_cv_results.md']:
  if not (out/name).exists():report(name,name,'已实现未运行；没有修正协议结果。')
 print('REPORTS_V2_WRITTEN')
if __name__=='__main__':main()
