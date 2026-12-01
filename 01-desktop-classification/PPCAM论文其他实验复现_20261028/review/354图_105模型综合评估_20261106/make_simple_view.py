"""Plain-language count charts; display a fixed seed, never a selected best run."""
from pathlib import Path
import hashlib,json,shutil,sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'tool_deps'))
sys.path.insert(0,'C:/Users/DeepLearningGroup/.codex/skills/math-modeling/tools/figure/scripts')
from visual_qa import audit_layout
from check_figure import check_figure
read=lambda p:json.loads(Path(p).read_text(encoding='utf-8'))
def main():
    out=Path(read(ROOT/'latest_run.json')['run']);folder=out/'figures/easy';folder.mkdir(parents=True,exist_ok=True)
    full=read(out/'all_model_metrics.json');filtered=read(out/'filtered_model_metrics.json');scope=read(out/'evaluation_scope.json');summary=read(out/'configuration_summary.json');fs=read(out/'filtered_configuration_summary.json')
    ids=['B11','U0','U3','U6'];data={r['configuration']:r for r in full if r['seed']==26}
    captions=[];audits=[]
    for lang in ['zh','en']:
        zh=lang=='zh';tr=lambda a,b:a if zh else b
        plt.rcParams.update({'figure.constrained_layout.use':False,'figure.autolayout':False,'font.family':['Arial','Microsoft YaHei'] if zh else ['Arial','DejaVu Sans'],'font.size':10,'axes.titlesize':11,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','axes.unicode_minus':False})
        fig,axs=plt.subplots(3,1,figsize=(7.2,6.6));fig.subplots_adjust(left=.24,right=.98,top=.84,bottom=.10,hspace=.75)
        names=[tr('原B方案 B11','Original B (B11)'),tr('冻结Qwen U0','Frozen Qwen (U0)'),tr('解冻后4层 U3','Last4 layers (U3)'),tr('解冻视觉层 U6','Visual unfreezing (U6)')]
        settings=[('localization_tp',150,'#009E73',tr('① 150张涡旋照片，框准了多少张？','1  Of150 vortex images, how many were localized?'),tr('绿色越长越好','Longer is better')),
                  ('negative_false_boxes',204,'#D58B00',tr('② 204张负类照片，误框了多少张？','2  Of204 negative images, how many got false boxes?'),tr('橙色越短越好','Shorter is better')),
                  ('correct',354,'#0072B2',tr('③ 全部354张，类别判断对了多少张？','3  Of354 images, how many were classified correctly?'),tr('蓝色越长越好','Longer is better'))]
        for ax,(key,total,color,title,direction) in zip(axs,settings):
            values=[data[k]['classification_tp']+data[k]['classification_tn'] if key=='correct' else data[k][key] for k in ids]
            ax.barh(range(4),[total]*4,height=.50,color='#e8edf2',zorder=1)
            ax.barh(range(4),values,height=.50,color=color,zorder=2)
            for i,v in enumerate(values):ax.text(total*1.025,i,f'{v} / {total}',va='center',fontsize=10,fontweight='bold',color='#24384b')
            ax.set(yticks=range(4),yticklabels=names,ylim=(3.55,-.65),xlim=(0,total*1.30),xticks=[])
            ax.tick_params(axis='y',length=0,pad=8,labelsize=9)
            ax.set_title(title+'  '+direction,loc='left',pad=10,fontsize=10,fontweight='bold')
        fig.suptitle(tr('354张照片：直接看“张数”','354 images: read the counts directly'),fontsize=15,fontweight='bold',y=.975,color='#203a54')
        fig.text(.5,.916,tr('固定第1次训练（seed26），没有挑最高分的一次。','Fixed first run (seed26), without selecting the best run.'),ha='center',fontsize=9,color='#60748a')
        fig.text(.5,.027,tr('“框准”=与人工主框匹配（IoU≥0.5）；灰色=其余照片。\n标注参考过模型候选；这是本批数据的对照，不是独立盲测。','Localized = matched to the reviewed primary box at IoU≥0.5. Gray = remaining images.\nCandidate-assisted annotations; a comparison on this cohort, not a blind benchmark.'),ha='center',fontsize=7.5,color='#60748a')
        issues=audit_layout(fig);assert not any(x[0]=='FAIL' for x in issues)
        for ext in ['pdf','svg','png']:fig.savefig(folder/f'counts_{lang}.{ext}',dpi=300,facecolor='white')
        with Image.open(folder/f'counts_{lang}.png') as im:im.convert('L').save(folder/f'counts_{lang}_gray.png',dpi=(300,300))
        checks=[]
        for ext in ['pdf','svg','png']:
            iss,info=check_figure(str(folder/f'counts_{lang}.{ext}'),min_dpi=300,target_inches=(7.2,6.6));assert not any(x[0]=='FAIL' for x in iss);checks.append(dict(format=ext,issues=iss,info=info))
        audits.append(dict(language=lang,layout=issues,checks=checks));plt.close(fig)
    if not (out/'technical.html').exists():shutil.copyfile(out/'index.html',out/'technical.html')
    payload=dict(full=full,filtered=filtered,scope=scope,summary=summary,filtered_summary=fs)
    page=(ROOT/'simple_report.html').read_text(encoding='utf-8').replace('__DATA__',json.dumps(payload,ensure_ascii=False,separators=(',',':')).replace('</','<\\/'))
    (out/'index.html').write_text(page,encoding='utf-8')
    (out/'easy_figure_audit.json').write_text(json.dumps(audits,ensure_ascii=False,indent=2),encoding='utf-8')
    (out/'easy_view_contract.json').write_text(json.dumps(dict(default_seed=26,no_best_seed_selection=True,display_options=[26,27,28,'three-seed mean with all underlying counts'],questions=['localized positives /150','false-box negatives /204','correct classification /354'],known_overlap_filtered_cohort=234,full_technical_view='technical.html',new_training=0,new_inference=0),ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(dict(status='SIMPLE_VIEW_READY',out=str(out)),ensure_ascii=False))
if __name__=='__main__':main()
