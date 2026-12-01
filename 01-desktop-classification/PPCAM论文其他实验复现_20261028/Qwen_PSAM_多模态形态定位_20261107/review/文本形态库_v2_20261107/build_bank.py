"""Original bilingual operational prompts; papers support concepts, not image labels."""
from pathlib import Path
import json,csv,hashlib,html
R=Path(__file__).resolve().parent
sources=[
 ('H24','On the Formation of Auroral Spirals','2024','10.1029/2024JA032413','https://agupubs.onlinelibrary.wiley.com/doi/full/10.1029/2024JA032413','full text','Sections 4–5; Figures 5–6','Hook/ear-like arms and dark gaps; single-event morphology, not a universal required shape.'),
 ('N23','Auroral Morphological Changes to the Formation of Auroral Spiral During the Late Substorm Recovery Phase: Polar UVI and Ground All-Sky Camera Observations','2023','10.1029/2023JA031400','https://agupubs.onlinelibrary.wiley.com/doi/full/10.1029/2023JA031400','full text','Section 3; Table 1; discussion','Core plus arms and viewpoint-dependent appearance; bright spots alone do not resolve spiral geometry.'),
 ('I05','Multispectral observations of auroral rays and curls','2005','10.1029/2005GL022650','https://agupubs.onlinelibrary.wiley.com/doi/full/10.1029/2005GL022650','full text','Paragraphs 14–16; Figures 1–3','Observed folds/curls versus patch and rayed-arc structures.'),
 ('K11','Turbulent microstructures and formation of folds in auroral breakup arc','2011','10.1029/2010JA016334','https://agupubs.onlinelibrary.wiley.com/doi/full/10.1029/2010JA016334','full text','Figure 2 and Results','Curls and folds occur at different visible scales; a single frame does not establish temporal evolution.'),
 ('P01S','Statistical study of auroral spirals','2001','10.1029/2000JA900172','https://agupubs.onlinelibrary.wiley.com/doi/abs/10.1029/2000JA900172','abstract and author-hosted search excerpt','Abstract; author-hosted paper introduction','Statistical auroral spiral observations; arc-associated and multiple spiral structures.'),
 ('P01W',"On the winding of auroral spirals: Interhemispheric observations and Hallinan’s theory revisited",'2001','10.1029/2001JA900093','https://agupubs.onlinelibrary.wiley.com/doi/abs/10.1029/2001JA900093','publisher abstract/search record','Abstract','Viewing direction and magnetic-field direction matter for handedness; do not impose image-clockwise labels.'),
 ('P14','Solar cycle and diurnal dependence of auroral structures','2014','10.1002/2013JA019631','https://agupubs.onlinelibrary.wiley.com/doi/full/10.1002/2013JA019631','full text','Auroral classification and arciness method','Arcs, patches, omega-like and complex forms motivate context comparisons; not binary vortex truth.'),
 ('G23','Morphological evolution and spatial profile changes of poleward moving auroral forms','2023','10.5194/angeo-41-115-2023','https://angeo.copernicus.org/articles/41/115/2023/','full text','Abstract and methodology','Arc-like and later complex appearances; static prompts omit motion and evolution claims.')]
groups=[
 ('local_fold','局部回折','supported_target',['K11','I05'],[
 ('A continuous auroral ribbon turns back beside its incoming segment, forming an open local fold.','连续极光带折返到来向带段旁，形成局部开放回折。'),
 ('A narrow luminous band has a localized return bend with two neighboring portions of the same ribbon.','窄亮带局部折返，同一带的两段相互靠近。'),
 ('The auroral band makes a tight local turn while its adjoining elongated sections remain traceable.','极光带局部急转，邻接延伸段仍可追踪。'),
 ('A returning bend is embedded within a longer auroral arc, concentrating curvature in a small region.','较长极光弧中嵌入回折，高曲率集中在局部。'),
 ('An open fold joins the incoming and returning sections of a continuous auroral ribbon.','开放回折连接同一连续极光带的来向段和折返段。')]),
 ('s_bend','S形／反S形','project_candidate',['USER'],[
 ('A continuous auroral ribbon forms two connected bends of opposite curvature, making an S-like outline.','连续极光带有两个相连且弯向相反的弯曲，呈S形轮廓。'),
 ('Two opposing curved lobes are joined by a narrow continuous auroral neck.','两个反向弯曲的叶状带段由连续窄颈连接。'),
 ('An elongated auroral band changes its bending direction across a visible inflection region.','延伸极光带在可见拐转区两侧改变弯曲方向。'),
 ('The same luminous ribbon can be followed through both lobes of a rotated S-shaped bend.','同一亮带可连续贯穿旋转S形的两个弯曲部分。'),
 ('A reverse-S auroral shape has a returning middle section joining its outer curved arms.','反S形极光的中间折返段连接两侧弯曲臂。')]),
 ('open_spiral','开放螺旋','project_candidate',['P01S','P01W'],[
 ('An auroral ribbon bends around a local center and continues outward as a curved arm.','极光带围绕局部中心弯曲，并向外延续为弯曲臂。'),
 ('A luminous arc has an inward-curving end nested within a broader curved outer section.','发光弧的内卷端嵌在较宽的外侧弯曲段之内。'),
 ('The visible auroral band curls toward its own interior, leaving an open spiral outline.','可见极光带向自身内侧卷曲，形成开放螺旋轮廓。'),
 ('A curved inner tip and a longer outer arm belong to one connected coiled auroral structure.','弯曲内端与较长外臂属于同一连通卷曲极光结构。'),
 ('An auroral arc partly wraps around a center with an open exit into an elongated band.','极光弧部分环绕一个中心，并通过开放出口连向延伸带。')]),
 ('hook_ear','钩状／耳状臂','context_candidate',['H24'],[
 ('A hooked auroral arm has a returning tip that curves toward its adjoining band.','钩状极光臂的折返端朝邻接带段弯回。'),
 ('An ear-like luminous contour has an outer curved edge and an inward-facing open end.','耳状发光轮廓有外侧弯缘和朝内的开放端。'),
 ('A local auroral hook forms a bent arm with a traceable connection to the parent arc.','局部极光钩形成弯曲臂，并可追踪至母弧。'),
 ('A hooked section protrudes from a longer auroral ribbon and curves back toward it.','一段钩状结构从长极光带伸出，再朝带体回弯。'),
 ('A curved auroral arm surrounds part of a dark interior while remaining open at one side.','弯曲极光臂部分围住暗内部，并在一侧保持开放。')]),
 ('compact_curl','紧凑卷曲','context_candidate',['I05'],[
 ('A small curved tip curls locally along an otherwise elongated auroral ribbon.','较长极光带上，一个小型弯曲端局部内卷。'),
 ('A compact auroral curl has a hooked inner end and a short outer extension.','紧凑极光卷曲有钩状内端和较短外延。'),
 ('A localized curl interrupts the smooth outline of a narrow auroral arc.','局部卷曲改变窄极光弧的平滑外轮廓。'),
 ('A thin luminous strip bends into a compact loop-like curl attached to a longer band.','细亮条弯成紧凑类环卷曲，并连向长带。'),
 ('A short auroral segment turns inward beside another part of the same continuous strip.','短极光段在同一连续亮条的邻段旁向内折转。')]),
 ('dark_gap','卷曲臂与暗间隔','evidence_candidate',['N23','H24'],[
 ('Curved luminous arms are separated by a visible dark gap inside the local auroral structure.','局部极光结构内部，弯曲亮臂之间有可见暗间隔。'),
 ('A dark interior separates the inner curved segment from the outer auroral arm.','暗内部将内侧弯曲段与外侧极光臂分隔。'),
 ('The geometry includes both a curved emission band and the adjacent dark space it partly encloses.','几何结构同时包括弯曲发光带及其部分围住的邻近暗区。'),
 ('Two connected curved portions remain visually distinct across an intervening low-intensity gap.','两个连通弯曲部分通过中间低亮度间隔保持可区分。'),
 ('A narrow inner bend sits next to an outer curved ribbon with a dark channel between them.','窄内弯邻近外侧弯带，两者之间有暗通道。')]),
 ('smooth_bridge','平滑桥接','supported_control',['GENERATOR'],[
 ('A smooth auroral ribbon connects the two sides of a local region through a gently curving bridge.','平滑极光带以缓弯桥接局部区域两侧。'),
 ('An elongated luminous strip traverses the region along a simple continuous path.','延伸亮条沿简单连续路径穿过该区域。'),
 ('A broad arc segment passes smoothly between the incoming and outgoing portions of an auroral band.','较宽弧段平滑连接极光带的进入段和离开段。'),
 ('The local auroral strip follows a gradual curve across the designated neighborhood.','局部极光条在指定邻域内沿渐缓曲线延伸。'),
 ('A smooth bridge preserves a single elongated band through the central local region.','平滑桥接使中心局部区域保持一条延伸带。')]),
 ('straight_arc','直线／近直线弧','control_candidate',['P14','G23'],[
 ('A long auroral strip has a nearly straight centerline and roughly parallel edges.','长极光条中心线近直，两侧边缘大致平行。'),
 ('A narrow bright band crosses the local region in one prevailing direction.','窄亮带沿一个主方向横过局部区域。'),
 ('An elongated auroral arc has small curvature over the visible local segment.','延伸极光弧在可见局部段的曲率较小。'),
 ('A straight luminous streak remains connected along its length through the inspected region.','直亮痕沿长度方向连续穿过所检查区域。'),
 ('A thin auroral band has a long central section with only mild bending.','细极光带有较长中心段，只有轻度弯曲。')]),
 ('single_bend','单弯／C形弧','control_candidate',['PROJECT_GEOMETRY'],[
 ('A single broad auroral bend forms a C-shaped open arc with one prevailing curvature.','一个宽极光单弯形成C形开放弧，只有一个主弯向。'),
 ('A luminous arc turns gradually in one direction across the local region.','亮弧在局部区域内沿同一方向渐弯。'),
 ('A U-like auroral segment joins two sides through one rounded bend.','类U形极光段通过一个圆弯连接两侧。'),
 ('A crescent-shaped band traces a simple open curve around a broad dark area.','新月状带围绕宽暗区形成简单开放曲线。'),
 ('An isolated bowed arc has a smooth outer rim and a single concave side.','孤立弓形弧外缘平滑，具有单个凹侧。')]),
 ('bright_spot','亮斑／内部结构未分辨','ambiguous_candidate',['N23','PROJECT_GEOMETRY'],[
 ('A compact intensity maximum has an unresolved interior and a rounded luminous boundary.','紧凑亮度峰内部结构未分辨，发光边界近圆。'),
 ('A bright filled patch has a broad luminous center rather than a resolved ribbon centerline.','明亮实心斑有较宽亮心，带状中心线尚未分辨。'),
 ('A small luminous spot concentrates brightness inside an approximately circular region.','小亮斑将亮度集中于近圆区域。'),
 ('A diffuse bright blob has an irregular outline and indistinct internal curved segments.','弥散亮团外形不规则，内部弯曲段不清晰。'),
 ('A compact auroral patch is visible while its possible internal arm structure remains unresolved.','可见紧凑极光斑，但其可能存在的内部臂结构未分辨。')]),
 ('parallel_crossing','平行带／投影交叉','ambiguous_candidate',['PROJECT_GEOMETRY'],[
 ('Two nearby auroral strips follow separate elongated paths across the local region.','两条邻近极光条沿分离的延伸路径穿过局部区域。'),
 ('Several approximately parallel bands remain distinct along their visible central sections.','几条近似平行带在可见中心段保持分离。'),
 ('An apparent intersection contains two crossing luminous traces with uncertain physical connectivity.','表观交点含两条交叉亮痕，实际连通性不确定。'),
 ('Neighboring arcs overlap in projection while their continuations follow different paths.','邻弧在投影上重叠，其延续部分沿不同路径伸展。'),
 ('Two curved strips create an S-like silhouette whose connecting segment is visually unresolved.','两条弯条组合出类S轮廓，但连接段未被视觉分辨。')]),
 ('diffuse_rays','弥散结构／射线','control_candidate',['I05','P14'],[
 ('A broad diffuse auroral patch has smooth intensity changes across its interior.','宽弥散极光斑内部亮度平滑变化。'),
 ('A set of thin auroral rays forms separated elongated streaks within the local field.','一组细极光射线在局部视场内形成分离长痕。'),
 ('A rayed auroral band contains many narrow filaments extending away from its main strip.','射线状极光带含从主带伸出的多条窄丝。'),
 ('An irregular luminous patch has a mottled texture and poorly defined band edges.','不规则亮斑纹理斑驳，带边界不清晰。'),
 ('Several bright elongated filaments occupy a broad auroral region with distinct individual traces.','多条明亮长丝分布于宽极光区，各条痕可区分。')])]
qualifiers=[('The structure is faint relative to a nearby brighter band.','该结构比邻近更亮的极光带暗。'),('The same local geometry is tilted within the image.','同一局部几何结构在图像中倾斜。'),('Other auroral bands lie around the inspected region.','所检查区域四周还有其他极光带。'),('The ribbon has uneven intensity along its visible length.','可见带的长度方向上亮度不均。'),('The local form occupies a small part of the full all-sky image.','该局部形态只占全天空图像的一小部分。')]
entries=[]
for gid,zh,role,refs,phrases in groups:
 for i,(en,cn) in enumerate(phrases+[(en+' '+qualifiers[i][0],cn+qualifiers[i][1]) for i,(en,cn) in enumerate(phrases)]):
  entries.append(dict(id=f'{gid}_{i+1:02d}',group=gid,group_zh=zh,role=role,text_en=en,text_zh=cn,concept_sources=refs,
    origin='Original project-authored operational wording; not a quotation',composition='base' if i<5 else 'base_plus_project_nuisance',
    supervised_mapping='local_fold' if gid=='local_fold' else 'smooth_bridge' if gid=='smooth_bridge' else None))
assert len(entries)==120 and len({x['text_en'] for x in entries})==120
instruction='Represent the visible local shape and connectivity of auroral emission for image-region matching. Use observable geometry; do not infer motion, physical cause, geographic orientation, or a class from brightness alone.'
bank=dict(schema='aurora_morphology_text_bank_v2',model_id='Qwen/Qwen3-Embedding-0.6B',instruction=instruction,
    role_note='Candidate roles are design hypotheses, not per-image truth. Hook/curl/S-shape are not universally equivalent to a physical auroral spiral. Ambiguous groups are never automatically negative.',
    creation_note='60 original base descriptions plus 60 explicit project nuisance compositions. Not 120 independent observed events.',
    groups=[dict(id=g[0],name_zh=g[1],role=g[2],prompts=10) for g in groups],entries=entries)
def write(name,obj): (R/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')
write('text_bank_v2.json',bank)
write('sources.json',[dict(id=a,title=b,year=c,doi=d,url=e,access=f,location=g,supported_concept=h) for a,b,c,d,e,f,g,h in sources])
compatible=dict(schema='qwen_morphology_prototypes_v1',model_id=bank['model_id'],instruction=instruction,
    scope='Only existing designated fold/bridge supervision; the other 10 groups require a separate multi-prototype experiment, never inferred image labels.',
    prototypes=[dict(id=gid,target=gid=='local_fold',description_zh=zh,templates=[x['text_en'] for x in entries if x['group']==gid],
      category_templates=[f'A local auroral {"target" if gid=="local_fold" else "control"} region.']) for gid,zh in [('local_fold','指定局部回折'),('smooth_bridge','指定平滑桥接')]])
write('prompts_compatible_v2.json',compatible)
with (R/'text_bank_v2.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.DictWriter(f,fieldnames=['id','group','group_zh','role','text_en','text_zh','concept_sources','composition','supervised_mapping']);w.writeheader()
 for x in entries:w.writerow({k:x[k] for k in w.fieldnames})
parts=[]
for g in bank['groups']:
 rows=[x for x in entries if x['group']==g['id']]
 parts.append(f'<h2>{html.escape(g["name_zh"])} <small>{g["role"]}</small></h2>'+''.join(f'<article><b>{x["id"]}</b><p>{html.escape(x["text_en"])}</p><p class="zh">{html.escape(x["text_zh"])}</p><small>概念来源：{", ".join(x["concept_sources"])}；{x["composition"]}</small></article>' for x in rows))
srcs=''.join(f'<li>[{a}] <a href="{e}">{html.escape(b)}</a> ({c})；{f}</li>' for a,b,c,d,e,f,g,h in sources)
page='''<!doctype html><html lang="zh"><meta charset="utf-8"><title>涡旋极光文本库v2</title><style>body{max-width:1100px;margin:35px auto;padding:0 22px;font:16px/1.65 system-ui;color:#203448}h1{font-size:30px}h2{border-top:2px solid #bed0dc;padding-top:18px}article{border:1px solid #d6dfe6;background:#f8fafc;padding:14px;margin:10px 0}p{margin:5px 0}.zh,small{color:#566b7c}.note{padding:18px;background:#fff1d8}a{color:#286693}</style>
<h1>涡旋极光形态文本库 v2：120条中英文描述</h1><p class="note">60条基础描述＋60条明确标记的亮度／方向／背景／尺度组合。文献支持形态概念，具体句子为本项目原创操作化表述；不是论文原句，也不代表逐图标注。S形来自用户任务定义。未将任何候选自动赋给真实图或合成图。旧M4权重和提示词未修改。</p>
<p>当前折返／桥接兼容输入为20条，仍会平均为2原型；全部120条将保留逐条向量与12组向量用于新版本设计，不能把旧M4直接改成12类就声称完成训练。亮斑、交叉等属于歧义候选，不直接判负类。</p>
<p><a href="text_bank_v2.json">完整JSON</a> · <a href="text_bank_v2.csv">中英文CSV</a> · <a href="prompts_compatible_v2.json">两原型兼容输入</a></p><h2>统一编码指令</h2><p>'''+html.escape(instruction)+'</p>'+''.join(parts)+'<h2>核查来源</h2><ul>'+srcs+'</ul></html>'
(R/'index.html').write_text(page,encoding='utf-8')
write('build_receipt.json',dict(status='PASS',entries=120,groups=12,base_entries=60,nuisance_compositions=60,compatible_entries=20,
    compatible_groups=2,new_optimization=0,image_labels_added=0,files_sha256={n:hashlib.sha256((R/n).read_bytes()).hexdigest() for n in ['text_bank_v2.json','sources.json','text_bank_v2.csv','prompts_compatible_v2.json','index.html']}))
print('PASS: 120 prompts, 12 groups; 20 compatible fold/bridge prompts; no per-image labels or training.')
