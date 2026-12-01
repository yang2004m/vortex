"""Protocol identity and fail-closed data checks for corrected experiments."""
import hashlib
import json
import math
import numpy as np

PROTOCOL = "hvrg_corrected_v2"


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    default=str).encode('utf-8')).hexdigest()


def verify_image(path, expected_sha):
    from pathlib import Path
    if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=expected_sha:
        raise ValueError('Source image changed: '+str(path))


def cache_key(*, image_id, proposal_id, box, rho, source_sha, model,
              prompt, generation, global_id='', global_description=''):
    return digest(dict(protocol=PROTOCOL, image_id=str(image_id), proposal_id=str(proposal_id),
                       box=list(box), rho=float(rho), source_sha=source_sha, model=model,
                       prompt=prompt, generation=generation, global_id=global_id,
                       global_description=global_description))


def checked_crop(img, box, rho=1.0):
    x0,y0,x1,y1 = map(float,box)
    if not all(math.isfinite(x) for x in [x0,y0,x1,y1,rho]) or x1<=x0 or y1<=y0 or rho<1:
        raise ValueError('Invalid xyxy box or context scale')
    cx,cy=(x0+x1)/2,(y0+y1)/2
    w,h=(x1-x0)*rho,(y1-y0)*rho
    raw=(math.floor(cx-w/2),math.floor(cy-h/2),math.ceil(cx+w/2),math.ceil(cy+h/2))
    bounds=(max(0,raw[0]),max(0,raw[1]),min(img.width,raw[2]),min(img.height,raw[3]))
    if bounds[2]<=bounds[0] or bounds[3]<=bounds[1]:raise ValueError('Box outside image')
    return img.crop(bounds),bounds,int(bounds!=raw)


def require_caption_table(frame, description):
    need={'protocol','schema_success','parse_success',description,'key'}
    if not need<=set(frame):raise ValueError('Legacy/incomplete caption cache; regenerate v2 captions')
    if not frame['protocol'].eq(PROTOCOL).all():raise ValueError('Caption protocol mismatch')
    valid=frame['schema_success'].astype(str).str.lower().eq('true') & frame['parse_success'].astype(str).str.lower().eq('true')
    valid &= frame[description].fillna('').str.strip().ne('')
    if not valid.all():raise ValueError(f'{int((~valid).sum())} invalid captions: repair generation before embedding/reranking')
    if not frame['key'].is_unique:raise ValueError('Duplicate caption keys')


def derangement(ids):
    ids=sorted(set(map(str,ids)))
    if len(ids)<2:raise ValueError('A shuffle needs at least two distinct images')
    return dict(zip(ids,ids[1:]+ids[:1]))


class Calibration:
    """A scalar transform fitted only on explicitly provided training values."""
    def fit(self, values):
        x=np.asarray(values,float)
        if not x.size or not np.isfinite(x).all():raise ValueError('Missing/nonfinite calibration values')
        self.mean=float(x.mean());self.scale=max(float(x.std()),1e-9)
        return self

    def transform(self, values):
        return (np.asarray(values,float)-self.mean)/self.scale


def uniform_proposals(frame):
    keys=['evaluation_fold','image_id','patch_id']
    if not set(keys+['budget','rank'])<=set(frame):raise ValueError('Need fold-specific v2 proposal table')
    if frame.duplicated(keys).any():raise ValueError('Duplicate candidate in evaluation pool')
    for _,g in frame.groupby(['evaluation_fold','image_id']):
        n=int(g['budget'].iloc[0])
        if len(g)!=n or set(g['rank'])!=set(range(1,n+1)):raise ValueError('Incomplete candidate budget')
    for _,g in frame.groupby('evaluation_fold'):
        if g['budget'].nunique()!=1:raise ValueError('Budget must be identical for every image in an outer fold')
    return frame
