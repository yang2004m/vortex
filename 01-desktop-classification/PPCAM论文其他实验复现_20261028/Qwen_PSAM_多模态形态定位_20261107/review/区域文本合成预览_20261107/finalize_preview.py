from pathlib import Path
import json,hashlib,csv,shutil,zipfile,sys
import numpy as np,scipy,PIL
from PIL import Image
R=Path(__file__).resolve().parent;out=R/'dataset_v2'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
m=json.loads((out/'manifest.json').read_text(encoding='utf-8'));assert m['images']==48 and len(m['groups'])==12
assert m['provenance']['generator_sha256']==sha(R/'generate_pairs.py')
shutil.copyfile(R/'generate_pairs.py',out/'generator_snapshot.py')
shutil.copyfile(R.parent/'文本形态库_v2_20261107/text_bank_v2.json',out/'text_bank_snapshot.json')
for row in m['rows']:
 p=out/row['image'];im=Image.open(p);assert im.size==(440,440) and im.mode=='L' and sha(p)==row['image_sha256']
for g in m['groups']:
 ar=np.load(out/'geometry'/f'{g["id"]}.npz',allow_pickle=False)
 for field in ['target_centerline','control_centerline']:
  assert np.linalg.norm(ar[field]-219.5,axis=1).max()+ar['width_knots'].max()*.58<219,g['id']
with (out/'captions_and_boxes.csv').open('w',encoding='utf-8-sig',newline='') as f:
 columns=['id','pair_id','group_id','form_variant','brightness_variant','image','bbox_xyxy_original','curve_mask','text_en','text_zh','appearance_zh','semantic_acceptance']
 w=csv.DictWriter(f,fieldnames=columns);w.writeheader()
 for row in m['rows']:
  v={k:row[k] for k in columns if k in row};v.update({k:row['regions'][0][k] for k in columns if k in row['regions'][0]});w.writerow(v)
(out/'README.md').write_text('''# 本地极光区域—文本配对预览

本批48张，4种构型各3个几何变体，共12组；每组为目标暗、目标亮、平滑控制暗、平滑控制亮。每张440×440灰度图附中英文区域描述、设计框与曲线支持掩膜。

图像为ChatGPT辅助编写Python程序渲染的假图，沿用此前认可的灰度发光渲染器，未复制真实像素，不是独立真实观测或已验证物理模拟。四种构型为非对称回折、拉伸S形、开放回钩、非均匀开放卷曲。几何变体不等于独立真实事件。

打开index.html，切换原图、框与掩膜。manifest.json与regions.jsonl保留区域文字和坐标，captions_and_boxes.csv方便逐项检查。geometry中保存两种中心线；generator_snapshot.py对应本批源代码SHA，原渲染器快照在上一级source目录。

设计框包住指定曲线的支持掩膜，框坐标为原图连续xyxy，右/下边界采用排他约定；弥散光晕不作为硬边界。控制图仍有一个被描述的平滑区域，因此也保留区域框。它只表示指定形态被替换，不自动代表全图物理负类。

背景和噪声在同组保持相同。背景亮带与圆形亮点避开指定主带，但明暗与朝向会变化。两种亮度版本保持同一几何和掩膜。没有给真实数据添加标注，没有模型前向，没有启动训练。

这些是待人工审查的候选。完整性检查只证明尺寸、文件SHA、框—掩膜闭环和主曲线支持区没有被视场裁掉，不证明每张图都是你认可的涡旋极光。审查后再决定是否用于训练。

训练前按geometry_parent_id/background_parent_id划分数据；同组目标/控制与明暗版本不可跨训练、验证、测试集合。该预览已经可见，不能以后包装为盲测。

迭代历史保留：pilot为首16张；pilot_v2为带宽/光晕修正16张；dataset为较弱卷曲48张；dataset_v2为当前交付48张。中间稿共80张，当前交付48张，总渲染128张，均未用于训练。
''',encoding='utf-8')
receipt=dict(status='PASS',final_images=48,template_families=4,geometry_variants=12,rendered_images_including_history=128,
 image_size=[440,440],mode='L',bbox_mask_consistency='PASS in integrity_receipt.json',centerline_support_inside_fov=True,
 visual_inspection='Viewed all four first geometry families in dim/bright contact sheet, and extra S/fold/spiral target/control panels; not a full 48-image semantic approval.',
 user_semantic_acceptance='PENDING',training_started=False,model_forwards=0,optimizer_updates=0,
 versions=dict(python=sys.version,numpy=np.__version__,scipy=scipy.__version__,Pillow=PIL.__version__))
(out/'delivery_receipt.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8')
archive=R/'极光文本图像配对_48张待审.zip';assert not archive.exists()
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=4) as z:
 for p in sorted(out.rglob('*')):
  if p.is_file():z.write(p,'dataset/'+str(p.relative_to(out)))
 for p in sorted((R/'source').glob('*.py')):z.write(p,'source/'+p.name)
with zipfile.ZipFile(archive) as z:assert z.testzip() is None
(R/'archive_receipt.json').write_text(json.dumps(dict(status='PASS',sha256=sha(archive),bytes=archive.stat().st_size,path=str(archive)),ensure_ascii=False,indent=2),encoding='utf-8')
print('PASS: 48 image/text pairs; geometry, image SHA, masks, frame containment and ZIP integrity verified; no training.')
