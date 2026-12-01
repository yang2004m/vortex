"""Unmodified code_stable model and transforms. No historical map substitution."""
import importlib.util, sys
from common import ROOT

def training_module():
    folder=ROOT/'vendor/stable'
    if str(folder) not in sys.path: sys.path.insert(0,str(folder))
    if 'stable_training' not in sys.modules:
        spec=importlib.util.spec_from_file_location('stable_training', folder/'train.py')
        mod=importlib.util.module_from_spec(spec);sys.modules[spec.name]=mod;spec.loader.exec_module(mod)
    return sys.modules['stable_training']

def model():
    return training_module().deit_p2_base_patch16_224(pretrained=False,num_classes=2)

def transforms(training):
    mod=training_module(); a,b=mod.build_transforms(mod.CFG())
    return a if training else b

def classification_rows(rows):
    # Whitelist: neither real nor synthetic boxes/masks/features enter PPCAM datasets.
    return [{k:r[k] for k in ['id','image','image_sha256','label','split']} for r in rows]

def dataset(rows, training):
    import torch
    from PIL import Image
    clean=classification_rows(rows)
    class Dataset(torch.utils.data.Dataset):
        def __len__(self): return len(clean)
        def __getitem__(self,i):
            r=clean[i]
            with Image.open(r['image']) as im: x=self.transform(im.convert('RGB'))
            return x,int(r['label'])
    ds=Dataset(); ds.transform=transforms(training); return ds

def native_maps(m,x):
    # The returned map is ReLU(patch-to-patch coupled attention sum * class feature).
    # In particular, this is NOT the old adapter's CLS-row PSA x SAF map.
    out=m(x)
    if not isinstance(out,tuple) or len(out)!=2: raise RuntimeError('Unexpected stable eval API')
    logits,cams=out
    assert cams.shape[1:]==(2,20,20)
    return logits,cams[:,1]
