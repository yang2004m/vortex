"""Two small training-QC sheets, not a resumed prediction gallery or paper figures."""
from study import *
from semantic_shapes import make_group
from photometry import transform
from PIL import Image,ImageDraw

def preview():
    selected=(1,2,5,6);files=[]
    for norm in (False,True):
        canvas=Image.new('RGB',(4*240,4*266+36),'#eeeeee');draw=ImageDraw.Draw(canvas)
        draw.text((8,8),'Training input QC: '+('local contrast normalization' if norm else 'raw histogram-matched pairs'),fill='black')
        for row,step in enumerate(selected):
            group=make_group(26,step);a=transform(group['image'],norm).numpy()
            for col in range(4):
                image=Image.fromarray(np.moveaxis(np.rint(a[col]*255).astype(np.uint8),0,-1))
                d=ImageDraw.Draw(image)
                for b in group['boxes'][col]:d.rectangle(tuple(b),outline=(0,255,0),width=1)
                x=col*240+8;y=row*266+56
                canvas.paste(image,(x,y))
                label=('spiral' if col%2==0 else group['metadata']['negative_family'])+(' dim' if col<2 else ' bright')
                draw.text((x,y-18),label,fill='black')
        path=ROOT/f'review/input_qc_{"lcn" if norm else "raw"}.png';canvas.save(path);files.append(entry(path))
    atomic_json(ROOT/'review/input_qc_manifest.json',dict(files=files,steps=list(selected),seed=26,selection_before_real_results=True,
        notes='Green boxes only denote program-known positive paths. No natural class labels or real GT alterations. These sheets are minimal input QC, not additional FP gallery generation.'))
    return files
if __name__=='__main__':print(json.dumps(preview()))
