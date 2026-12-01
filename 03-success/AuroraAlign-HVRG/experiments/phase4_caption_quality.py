"""Format/keyword audit; no unsupported claim of visual accuracy or GT equivalence."""
import sys
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from hvrg_utils.common import P,ensure_dirs,save_csv,save_json
from hvrg_utils.protocol import PROTOCOL

def main():
 p=ensure_dirs();out=p['out_results']/'phase4';rows=[]
 for directory,field,global_ in [(p['out_global'],'global_description',True),(p['out_patch'],'local_description',False)]:
  frame=pd.read_csv(directory/('global_captions.csv' if global_ else 'patch_captions.csv'))
  for _,r in frame.iterrows():
   text=str(r.get(field,''));low=text.lower()
   rows.append(dict(image_id=r.image_id,condition='G' if global_ else r.condition,parse_success=str(r.parse_success).lower()=='true',schema_success=str(r.schema_success).lower()=='true',words=len(text.split()),spiral_word_mention=int('spiral' in low or 'vortex' in low),motion_word_mention=int(any(x in low for x in ['rotation','moving','rotating','over time'])),n_missing=r.n_missing))
 Q=pd.DataFrame(rows);save_csv(out/'caption_quality_rows.csv',Q)
 S=Q.groupby('condition',as_index=False).agg(n=('image_id','size'),json_rate=('parse_success','mean'),schema_rate=('schema_success','mean'),mean_words=('words','mean'),spiral_mention=('spiral_word_mention','mean'),motion_mention=('motion_word_mention','mean'))
 save_csv(out/'caption_quality_summary.csv',S);save_json(out/'summary.json',dict(protocol=PROTOCOL,quality=S.to_dict('records'),expert_accuracy=None,stability='not_executed',weak_label_agreement='not_computed: candidate crops differ from original annotated ROIs'))
 (p['out_reports']/'caption_quality_audit.md').write_text('# 描述格式审计\n\n'+S.to_string(index=False)+'\n\n关键词只表示提及，包括否定语句；不是幻觉率、无依据旋转率或专家准确率。不把原人工框的Codex标签套给同图的任意候选。重复生成稳定性和专家复核尚未执行。',encoding='utf-8')
if __name__=='__main__':main()
