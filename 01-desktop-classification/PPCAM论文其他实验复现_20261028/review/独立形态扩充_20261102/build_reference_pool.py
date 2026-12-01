"""CPU curation of existing human boxes. No new labels, synthesis, inference or training."""
from pathlib import Path
from datetime import datetime,timezone
import collections,csv,hashlib,html,json,math,re,shutil,sqlite3
import numpy as np
from scipy.fft import dctn
from scipy.ndimage import sobel,gaussian_filter
from scipy.cluster.hierarchy import linkage,fcluster
from PIL import Image,ImageDraw,ImageFont

BASE=Path(__file__).resolve().parent
ROOT=BASE.parents[1]
SCOPE=ROOT/'review/automatic_annotation_321_20261101/scope_220'
OLD=ROOT/'Qwen与MobileNet_人工框形态对照_20261102/runs/20261102_124204_662985'
STATE=Path('D:/classification/双模型人工审核标注_20261024/state')

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def write(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')

def descriptor(image,box):
    crop=image.crop(tuple(box));a=np.asarray(crop.resize((64,64),Image.Resampling.BICUBIC),dtype=float)
    lo,hi=np.percentile(a,[10,99]);a=np.clip((a-lo)/max(hi-lo,1),0,1)
    gx=sobel(a,axis=1);gy=sobel(a,axis=0);mag=np.hypot(gx,gy);angle=np.mod(np.arctan2(gy,gx),np.pi)
    hist=[]
    for y in range(0,64,16):
        for x in range(0,64,16):
            bins=np.floor(angle[y:y+16,x:x+16]/np.pi*8).astype(int).clip(0,7)
            h=np.bincount(bins.ravel(),weights=mag[y:y+16,x:x+16].ravel(),minlength=8);hist.extend((h/max(np.linalg.norm(h),1e-8)).tolist())
    brightness=np.asarray(crop,dtype=float)
    spatial=np.asarray(Image.fromarray(np.uint8(a*255)).resize((8,8),Image.Resampling.BOX),dtype=float).ravel()/255
    stats={'box_width':box[2]-box[0],'box_height':box[3]-box[1],
           'aspect_ratio':(box[2]-box[0])/(box[3]-box[1]),'crop_p50':float(np.percentile(brightness,50)),
           'crop_p90':float(np.percentile(brightness,90)),'crop_contrast_p99_p10':float(hi-lo)}
    return np.r_[hist,spatial,np.log(stats['aspect_ratio'])],stats

def full_descriptor(image):
    a=np.asarray(image.resize((32,32),Image.Resampling.BICUBIC),dtype=float)
    coeff=dctn(a,norm='ortho')[:8,:8].ravel()[1:]
    bits=coeff>np.median(coeff)
    value=sum(int(b)<<i for i,b in enumerate(bits))
    a=(a-a.mean())/max(a.std(),1)
    return value,a.ravel()

def execute():
    started=datetime.now(timezone.utc).isoformat()
    out=BASE/datetime.now().strftime('pool_%Y%m%d_%H%M%S_%f');out.mkdir(parents=True,exist_ok=False)
    for name in ['source','train_previews','contact_sheets']: (out/name).mkdir()
    shutil.copy2(__file__,out/'source'/Path(__file__).name)
    source_binding={}
    manifest_path=SCOPE/'data/manifest.json';source_binding[str(manifest_path)]=sha(manifest_path)
    scope_rows=read(manifest_path)['records'];scope_map={r['id']:r for r in scope_rows}
    # Consistent read-only transaction includes committed WAL revisions without copying old files.
    con=sqlite3.connect((STATE/'annotations.sqlite3').as_uri()+'?mode=ro',uri=True)
    try:
        con.execute('BEGIN')
        legacy_raw=con.execute('select r.annotation_json from revisions r join current c on r.image_id=c.image_id and r.revision=c.revision order by r.image_id').fetchall()
        legacy=[json.loads(r[0]) for r in legacy_raw]
    finally:con.close()
    write(out/'source/legacy_human_snapshot.json',{'source':str(STATE/'annotations.sqlite3'),'read_only_transaction':True,'records':legacy})
    snapshot_sha=sha(out/'source/legacy_human_snapshot.json')
    reviews={};status_counts=collections.Counter()
    for r in scope_rows:
        files=sorted((SCOPE/'human_reviews'/r['id']).glob('revision_*.json'))
        if not files:status_counts['unreviewed']+=1;continue
        p=files[-1];v=read(p);source_binding[str(p)]=sha(p)
        assert v['review_origin']=='human' and v['source_sha256']==r['sha256']
        reviews[r['id']]=(v,p);status_counts[v['status']+':'+v['decision']]+=1
    evaluated=[]
    for p in [OLD/'real_preview/selection_manifest.json',OLD/'real_small_validation_20261102_144533/selection_manifest.json']:
        source_binding[str(p)]=sha(p);evaluated+=read(p)['records']
    eval_ids={r['id'] for r in evaluated};eval_dates={r['filename'][1:9] for r in evaluated}
    vp=ROOT/'review/流场涡旋合成_20261102/human_box_analysis_20261102_114816/view_selection.json'
    source_binding[str(vp)]=sha(vp);exposed={r['image_id'] for r in read(vp)}
    oldparents=read(OLD/'dataset/manifest.json')['parent_source_records'];old_parent_ids={r['image_id'] for r in oldparents};exposed|=old_parent_ids
    exposed|={'I1e46d724d28c76aa3034','Icefe37274e70e08382c3','I4d0108cedaf2554bdb9c','I110129396ff7146d44c8','I4b6a09cd6010c562bc9b','I424dd19594fc9fa2b3bb','I43feb11c52dec2feb7be','I841b12858dfd891f15a3'}
    inventory=[];images={};full={};all_boxes=[];features=[]
    for old in legacy:
        rid=old['image_id'];p=Path(old.get('clean_image_path',str(STATE/'originals'/f'{rid}.jpg')))
        assert sha(p)==old['image_sha256']
        im=Image.open(p).convert('L');assert im.size==(440,440)
        images[rid]=im;full[rid]=full_descriptor(im)
        latest=reviews.get(rid);tier=None;boxes=[];origin=None;review_sha=None
        if latest:
            v,rp=latest
            if v['status']=='approved_complete' and v['decision']=='target_present':
                tier='A_latest_clear';boxes=[(i,b['xyxy']) for i,b in enumerate(v['boxes']) if b['certainty']=='clear'];origin=str(rp);review_sha=sha(rp)
            else:tier='excluded_by_latest_review'
        elif old['status']=='accepted':
            tier='B_legacy_accepted_pending_standardization'
            boxes=[(i,[b['x1'],b['y1'],b['x2'],b['y2']]) for i,b in enumerate(old['boxes'])]
            origin='legacy_human_snapshot.json#'+rid;review_sha=hashlib.sha256(json.dumps(old,ensure_ascii=False,sort_keys=True).encode()).hexdigest()
        else:tier='legacy_no_target'
        dates=sorted(set(old.get('dates',[]))|set(scope_map.get(rid,{}).get('dates',[])))
        match=re.match(r'N(\d{8})',old['filename'])
        if match:dates=sorted(set(dates)|{match[1]})
        record={'id':rid,'filename':old['filename'],'image_path':str(p),'image_sha256':old['image_sha256'],'dates':dates,'tier':tier,
                'review_source':origin,'review_sha256':review_sha,'design_exposed':rid in exposed,'old_synthetic_parent':rid in old_parent_ids,
                'evaluated_image':rid in eval_ids,'evaluated_date_overlap':bool(set(dates)&eval_dates),'boxes':[b for _,b in boxes]}
        inventory.append(record)
        for index,box in boxes:
            box=list(map(float,box));assert 0<=box[0]<box[2]<=440 and 0<=box[1]<box[3]<=440
            feat,stats=descriptor(im,box)
            boxrec={**record,'box_index':index,'xyxy':box,'statistics':stats,'candidate_id':f'{rid}_b{index}',
                    'annotation_completeness':'user previously warned of missing targets; no negative background certification'}
            all_boxes.append(boxrec);features.append(feat)
    inv={r['id']:r for r in inventory}
    # Group before splitting: same source bytes, same date, or very high full-image similarity.
    parent={r['id']:r['id'] for r in inventory}
    def find(x):
        while parent[x]!=x:parent[x]=parent[parent[x]];x=parent[x]
        return x
    def union(a,b):
        a,b=find(a),find(b)
        if a!=b:parent[max(a,b)]=min(a,b)
    dates_to_ids=collections.defaultdict(list)
    for r in inventory:
        for d in r['dates']:dates_to_ids[d].append(r['id'])
    for ids in dates_to_ids.values():
        for rid in ids[1:]:union(ids[0],rid)
    near=[];ids=sorted(inv)
    for i,a in enumerate(ids):
        for b in ids[i+1:]:
            dist=(full[a][0]^full[b][0]).bit_count()
            if dist<=4:
                corr=float(np.dot(full[a][1],full[b][1])/len(full[a][1]))
                if corr>=.985:
                    union(a,b);near.append({'id1':a,'id2':b,'phash_hamming':dist,'normalized_full_image_correlation':corr})
    members=collections.defaultdict(list)
    for rid in ids:members[find(rid)].append(rid)
    reserved_groups={find(r['id']) for r in inventory if r['evaluated_image'] or r['evaluated_date_overlap']}
    exposed_groups={find(rid) for rid in exposed if rid in parent}
    matrix=np.stack(features);mean=matrix.mean(0);std=matrix.std(0);normalized=(matrix-mean)/np.maximum(std,.1)
    index_by_candidate={r['candidate_id']:i for i,r in enumerate(all_boxes)}
    eligible=[];eligible_by_group=collections.defaultdict(list)
    for r in all_boxes:
        g=find(r['id']);r['source_group']=g;r['group_members']=members[g]
        r['reserved_evaluation_group']=g in reserved_groups
        r['eligible_for_primary_pool']=r['tier']=='A_latest_clear' and g not in reserved_groups
        if r['eligible_for_primary_pool']:eligible.append(r);eligible_by_group[g].append(r)
    representatives=[]
    for group,rs in sorted(eligible_by_group.items()):
        ix=[index_by_candidate[r['candidate_id']] for r in rs];f=normalized[ix]
        # Medoid among confirmed boxes in this date/similarity group, independent of model scores.
        distances=np.linalg.norm(f[:,None]-f[None,:],axis=-1).sum(1)
        choice=min(range(len(rs)),key=lambda i:(float(distances[i]),rs[i]['candidate_id']))
        representatives.append(dict(rs[choice]))
    assert len(representatives)>=12,'Too few groups after conservative isolation; do not silently relax grouping'
    f=np.stack([normalized[index_by_candidate[r['candidate_id']]] for r in representatives])
    classes=fcluster(linkage(f,method='ward'),t=min(6,len(f)),criterion='maxclust')
    for r,cl in zip(representatives,classes):r['appearance_cluster']=int(cl);r['appearance_cluster_meaning']='automatic appearance grouping, not a verified S/spiral semantic class'
    # Freeze group roles before any training-parent thumbnails or synthetic descendants are produced.
    candidates=[i for i,r in enumerate(representatives) if r['source_group'] not in exposed_groups]
    rng=np.random.default_rng(26);strata=collections.defaultdict(list)
    for i in candidates:strata[representatives[i]['appearance_cluster']].append(i)
    for indices in strata.values():rng.shuffle(indices)
    order=[]
    while any(strata.values()):
        for cl in sorted(strata):
            if strata[cl]:order.append(strata[cl].pop())
    each=min(max(4,len(representatives)//5),len(order)//2)
    if each<4:raise RuntimeError('Insufficient unseen groups for two held-out source partitions')
    validation=set(order[:each*2:2]);test=set(order[1:each*2:2])
    for i,r in enumerate(representatives):
        r['proposed_split']='validation' if i in validation else 'test' if i in test else 'train'
        r['split_status']='frozen candidate source split; no synthesis or training started'
        r['event_independence']='date-and-similarity proxy only; independent physical event not established'
    parts={s:[r for r in representatives if r['proposed_split']==s] for s in ['train','validation','test']}
    group_sets={s:{r['source_group'] for r in rs} for s,rs in parts.items()}
    date_sets={s:set(d for r in rs for rid in r['group_members'] for d in inv[rid]['dates']) for s,rs in parts.items()}
    assert all(not group_sets[a]&group_sets[b] and not date_sets[a]&date_sets[b] for a,b in [('train','validation'),('train','test'),('validation','test')])
    assert not any(r['source_group'] in reserved_groups for r in representatives)
    assert all(r['source_group'] not in exposed_groups for s in ['validation','test'] for r in parts[s])
    font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',16);small=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',13)
    cards=[];tiles=[]
    for num,r in enumerate(parts['train'],1):
        im=images[r['id']].convert('RGB');d=ImageDraw.Draw(im);d.rectangle(r['xyxy'],outline='#00e5ff',width=3)
        crop=images[r['id']].crop(r['xyxy']).convert('RGB');crop.thumbnail((400,400))
        origrel=f'train_previews/{num:02d}_{r["id"]}_context.png';croprel=f'train_previews/{num:02d}_{r["id"]}_crop.png'
        im.save(out/origrel);crop.save(out/croprel)
        tile=Image.new('RGB',(440,275),(24,34,45));td=ImageDraw.Draw(tile)
        tile.paste(im.resize((210,210)),(5,40));thumb=crop.copy();thumb.thumbnail((210,210));tile.paste(thumb,(225+(210-thumb.width)//2,40+(210-thumb.height)//2))
        td.text((6,4),f'{num:02d} 外观组{r["appearance_cluster"]}  {r["filename"]}',font=small,fill='white')
        td.text((6,253),'整图人工框 / 框内放大；非新合成图',font=small,fill='white');tiles.append(tile)
        st=r['statistics']
        cards.append(f'<article><h2>{num:02d} · {html.escape(r["filename"])} · 外观相似组{r["appearance_cluster"]}</h2><p>人工框：{r["xyxy"]}；日期：{", ".join(r["dates"])}；宽高比{st["aspect_ratio"]:.2f}，框内P90亮度{st["crop_p90"]:.0f}。</p><div class="panels"><figure><img loading="lazy" src="{origrel}"><figcaption>原图＋最新人工确认框</figcaption></figure><figure><img loading="lazy" src="{croprel}"><figcaption>框内放大；未自动标为S形或螺旋</figcaption></figure></div></article>')
    for page in range(math.ceil(len(tiles)/12)):
        subset=tiles[page*12:(page+1)*12];sheet=Image.new('RGB',(1320,50+math.ceil(len(subset)/3)*275),(17,24,32));d=ImageDraw.Draw(sheet)
        d.text((12,12),f'扩充训练参考父图 {page+1}页：只展示训练组；验证/测试来源不展示用于生成器调参',font=font,fill='white')
        for i,tile in enumerate(subset):sheet.paste(tile,((i%3)*440,50+(i//3)*275))
        sheet.save(out/'contact_sheets'/f'train_{page+1:02d}.png')
    write(out/'all_human_inventory.json',inventory);write(out/'all_existing_box_candidates.json',all_boxes)
    write(out/'expanded_parent_manifest.json',{'schema':'date_similarity_grouped_human_reference_candidates_v1','seed':26,'records':representatives,
        'source_split_counts':{s:len(rs) for s,rs in parts.items()},'automatic_semantic_classification':False,'new_real_images':0,'synthetic_descendants_generated':0,
        'usage':'reference-only future procedural synthesis; do not silently use real pixels or real boxes as training data','missing_labels_possible':True,
        'all_descendants_must_inherit_parent_split':True,'independence':'source-group proxy, not confirmed physical events'})
    write(out/'near_duplicate_links.json',near)
    summary={'created_utc':started,'legacy_current_records':len(legacy),'legacy_status_counts':dict(collections.Counter(r['status'] for r in legacy)),
        'latest_review_status_counts':dict(status_counts),'latest_clear_images':sum(r['tier']=='A_latest_clear' and bool(r['boxes']) for r in inventory),
        'latest_clear_boxes':sum(r['tier']=='A_latest_clear' for r in all_boxes),'evaluated_images_reserved':len(eval_ids),'evaluated_dates_reserved':len(eval_dates),
        'primary_eligible_box_candidates':len(eligible),'primary_eligible_images':len({r['id'] for r in eligible}),
        'primary_date_similarity_source_groups':len(representatives),'proposed_split_counts':{s:len(rs) for s,rs in parts.items()},
        'new_groups_vs_old_five_parent_ids':sum(not r['old_synthetic_parent'] for r in representatives),
        'near_duplicate_links':len(near),'legacy_only_positive_images_pending_standardization':sum(r['tier'].startswith('B_') for r in inventory),
        'new_gpu_forwards':0,'new_optimization':0,'new_synthetic_images':0,'new_human_labels':0,
        'heldout_source_thumbnails_generated':False,'semantic_shapes':'S/spiral not inferred from boxes alone',
        'physical_event_independence_established':False}
    write(out/'summary.json',summary)
    with (out/'parent_split.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['candidate_id','filename','proposed_split','source_group','dates','appearance_cluster','box_xyxy','review_source'])
        for r in representatives:w.writerow([r['candidate_id'],r['filename'],r['proposed_split'],r['source_group'],';'.join(r['dates']),r['appearance_cluster'],json.dumps(r['xyxy']),r['review_source']])
    count=summary['proposed_split_counts']
    page='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>扩充形态参考父图库</title><style>body{background:#111820;color:#edf1f5;font:17px system-ui;max-width:1100px;margin:auto;padding:22px}p{line-height:1.7}article{padding:16px;background:#1d2a37;margin:22px 0}.panels{display:grid;grid-template-columns:1fr 1fr;gap:14px}figure{margin:0}img{width:100%;object-fit:contain;max-height:440px}a{color:#a5d9ff}figcaption{padding:8px}</style><h1>扩充形态参考父图库</h1><p>从现有最新人工清晰框中筛出 '+str(len(representatives))+' 个日期/相似度分组，每组暂选1个参考。拟定训练'+str(count['train'])+'、验证'+str(count['validation'])+'、测试'+str(count['test'])+'个来源组。此页只展示训练参考。</p><p>已隔离旧20＋30张真实开发评估图及其记录日期，并合并同日期及高度相似图。不同来源组不等于已确认的独立物理事件。“外观相似组”是自动描述子分组，不是已核实的S形/螺旋类别。</p><p>旧321张已接受标注与较新人工复核分层处理；最新否定/不确定记录优先，旧库独有框尚不直接进入主库。存在漏标提示，不能据此把框外当成纯背景。</p><p><b>没有重新标记、没有合成新图、没有训练或推理。</b>后续可用训练参考拟合更多几何形态；验证/测试参考及其后代不得用于生成器的人工调参。真实像素不应伪称为纯程序合成。</p><p><a href="expanded_parent_manifest.json">扩充来源清单</a> · <a href="parent_split.csv">划分表</a> · <a href="summary.json">核查统计</a></p>'+''.join(cards)+'</html>'
    (out/'训练参考预览.html').write_text(page,encoding='utf-8')
    note=['# 独立形态来源扩充候选库','',f'最新人工清晰目标121图/129框；隔离旧50张开发评估图及45个日期。按日期和高度相似关系合并后，主候选库{len(representatives)}个来源组。',
        f'拟定训练{count["train"]}、验证{count["validation"]}、测试{count["test"]}；每组暂选一个最新人工清晰框作为父参考。',
        '', '已经自动完成的是来源整理、图像SHA核对、人工修订优先级、相似图分组、候选父图选取和来源划分；不是已生成大规模新合成集。',
        '旧321库有307 accepted、14 negative_confirmed，其模型候选经人工选择的来源关系保留。较新复核会覆盖旧判断，旧库独有接受框单列等待统一局部框标准，不直接混入主库。',
        '外观描述子由框内方向直方图、亮度结构及宽高比组成；它们仅帮助覆盖外观变化，不能证明S/螺旋语义或拓扑独立。',
        '同日期及pHash汉明距离≤4且全图标准化相关≥0.985的图片先连通分组，再划分。日期不同不是独立事件证明，也不能保证所有相邻跨夜事件已发现。',
        '原设计曝光参考只可放训练组；原评估组及相似关联全部隔离。未生成验证/测试来源缩略图，不用它们反复调生成器。',
        '此前可能漏标的说明持续生效，不重新宣称图像已经完整标注。真实框若只用于设计合成几何，应声明参考来源；若直接用于真实图损失，监督方式须另行声明。',
        '', '后续应先从训练参考拟合/重建候选曲线并与框内结构对照，区分S折返、单钩、螺旋和模糊结构；框本身不提供中心线，自动脊线提取必须另审，不能把亮带骨架当人工真值。',
        '新增样本必须继承父图split；改变亮度、背景、旋转、尺度仍不增加独立来源计数。',
        '', '本步骤新增GPU前向0、优化0、合成图0、人工标注0。没有启动任何训练。']
    (out/'扩充说明.md').write_text('\n'.join(note)+'\n',encoding='utf-8')
    assert all(sha(p)==digest for p,digest in source_binding.items())
    write(out/'integrity_receipt.json',{'status':'PASS','source_binding':source_binding,'legacy_transaction_snapshot_sha256':snapshot_sha,
        'source_group_and_date_split_disjoint':True,'evaluation_groups_excluded':True,'exposed_design_groups_training_only':True,
        'all_source_images_sha_verified':len(inventory),'script_sha256':sha(__file__),'new_gpu_forwards':0,'new_optimization':0,
        'pending_semantic_shape_review':True,'output_sha256':{str(p.relative_to(out)):sha(p) for p in out.rglob('*') if p.is_file()}})
    write(BASE/'latest_pool.json',{'output':str(out),'summary':summary})
    print(json.dumps({'output':str(out),**summary},ensure_ascii=False))

if __name__=='__main__':execute()
