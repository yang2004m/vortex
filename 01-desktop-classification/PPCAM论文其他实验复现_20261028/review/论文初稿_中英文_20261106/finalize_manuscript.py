from pathlib import Path
import datetime,hashlib,json,zipfile
R=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8')
def main():
    audit=json.loads((R/'document_audit.json').read_text(encoding='utf-8'));assert audit['status']=='PASS'
    seen={'zh':[1,3,5,9,11,13,16],'en':[1,3,6,10,13,16,18]}
    save(R/'technical_visual_acceptance.json',dict(status='PASS',scope='Actual rendered-page spot checks; not an independent scientific peer review',pages_viewed=seen,checks=['Title and abstract','Architecture and loss-flow arrows','Attention and box/loss equations','Core full/filtered results','Seed-paired ablation figure','Longtable continuation','References and page boundaries'],all_pages_rendered_or_viewed=False,no_new_model_inference=True,rendered_files={p.name:sha(p) for p in (R/'qa').glob('*.png')}))
    references={
    'qwen':'https://arxiv.org/abs/2511.21631','cam':'https://arxiv.org/abs/1512.04150','vit':'https://arxiv.org/abs/2010.11929','resnet':'https://arxiv.org/abs/1512.03385','centernet':'https://arxiv.org/abs/1904.07850','giou':'https://openaccess.thecvf.com/content_CVPR_2019/html/Rezatofighi_Generalized_Intersection_Over_Union_A_Metric_and_a_Loss_for_CVPR_2019_paper.html','domainrandom':'https://arxiv.org/abs/1703.06907','d2df2wod':'https://arxiv.org/abs/2212.01376','adamw':'https://arxiv.org/abs/1711.05101','auross':'https://doi.org/10.1029/2023JA031778'}
    supplied=R.parents[2]/'code_stable/Patch_Pattern_Coupled_Attention_Map_for_Weakly_Supervised_Localization_of_Aurora_Vortex_Structures__1_.pdf'
    assert supplied.exists()
    save(R/'reference_sources.json',dict(checked_date='2026-11-06',primary_sources=references,supplied_ppcam_preprint=dict(path=str(supplied),sha256=sha(supplied),date_in_pdf='2026-08-04',publication_status='not independently established'),paper_source_copied_into_delivery=False))
    m=json.loads((R/'manuscript_manifest.json').read_text(encoding='utf-8'));m.update(status='DELIVERED',compiled=True,documents={k:{x:v for x,v in r.items() if x in ['pages','source_sha256','pdf_sha256','figures','tables','citations']} for k,r in audit['documents'].items()})
    save(R/'manuscript_manifest.json',m)
    names=['paper_zh.tex','paper_en.tex','paper_zh.pdf','paper_en.pdf','content_zh.tex','content_en.tex','build_manuscript.py','collect_evidence.py','audit_manuscript.py','compile_all.ps1','README_先读.md','evidence_snapshot.json','manuscript_manifest.json','document_audit.json','technical_visual_acceptance.json','reference_sources.json']
    names+=[p.relative_to(R).as_posix() for p in (R/'figures').glob('*') if p.is_file()]
    receipt=dict(status='PASS',completed_china=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),documents=m['documents'],new_optimizer_updates=0,new_encoder_forwards=0,new_task_forwards=0,original_data_and_results_unchanged=True,source_bound=True,compilation='MiKTeX XeLaTeX, three passes per language, no shell escape, package auto-installer disabled',known_environment_warnings=audit['environment_note'],files_sha256={n:sha(R/n) for n in names})
    save(R/'completion_receipt.json',receipt);names.append('completion_receipt.json')
    bundle=R/'中英文论文_LaTeX与PDF.zip';assert not bundle.exists()
    with zipfile.ZipFile(bundle,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for n in names:z.write(R/n,n)
    save(R/'delivery_archive_receipt.json',dict(file=bundle.name,sha256=sha(bundle),bytes=bundle.stat().st_size,files=len(names)))
    print(json.dumps(dict(status='DELIVERED',zh_pages=m['documents']['zh']['pages'],en_pages=m['documents']['en']['pages'],bundle_bytes=bundle.stat().st_size),ensure_ascii=False))
if __name__=='__main__':main()
