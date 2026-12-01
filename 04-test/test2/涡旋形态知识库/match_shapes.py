"""Rank existing manual crops using image embeddings and morphology tags."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def rank(case_id,top=10,tag_weight=.15,same_class=False,direction_sensitive=False,include_same_observation=False):
    records=[json.loads(s) for s in (HERE/'retrieval_labels.jsonl').read_text(encoding='utf8').splitlines()]
    positions={r['case_id']:i for i,r in enumerate(records)}
    if case_id not in positions:raise ValueError('找不到图号：'+case_id)
    qi=positions[case_id];query=records[qi]
    with np.load(HERE/'embeddings.npz',allow_pickle=False) as cache:
        fingerprint=sha256(json.dumps([(r['case_id'],r['crop_sha256']) for r in records]).encode()).hexdigest()
        if str(cache['fingerprint'].item())!=fingerprint:raise ValueError('标签与图像向量输入不一致')
        vectors=cache['vectors'].copy()
    cosine=np.clip(vectors@vectors[qi],-1,1)
    def weighted_tags(row):
        result={}
        for tag in row['shape_tags']:
            weight={'主形态':3.,'形态家族':2.,'伸展程度':1.,'亮脊宽度':.6}.get(tag['group'],0.)
            if direction_sensitive and tag['group'] in ('主轴方向','开口方向估计'):weight=.5
            if weight:result[tag['code']]=weight
        return result
    qtags=weighted_tags(query)
    matches=[]
    for i,row in enumerate(records):
        if i==qi:continue
        if same_class and row['type_code']!=query['type_code']:continue
        if not include_same_observation and row['observation_key']==query['observation_key']:continue
        tags=weighted_tags(row)
        union=sum({**qtags,**tags}.values())
        shared=sum(weight for code,weight in tags.items() if code in qtags)
        jaccard=shared/max(union,1e-6)
        score=(1-tag_weight)*float(cosine[i])+tag_weight*jaccard
        matches.append(dict(case_id=row['case_id'],type_code=row['type_code'],type_name=row['type_name'],
            score=round(score,6),visual_cosine=round(float(cosine[i]),6),tag_jaccard=round(jaccard,6),
            crop=row['crop'],observation_key=row['observation_key'],needs_review=row['needs_review']))
    matches.sort(key=lambda r:r['score'],reverse=True)
    if not include_same_observation:
        chosen=[];seen=set()
        for row in matches:
            if row['observation_key'] not in seen:chosen.append(row);seen.add(row['observation_key'])
        matches=chosen
    return matches[:top]


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case-id',required=True)
    parser.add_argument('--top',type=int,default=10)
    parser.add_argument('--tag-weight',type=float,default=.15)
    parser.add_argument('--same-class',action='store_true')
    parser.add_argument('--direction-sensitive',action='store_true')
    parser.add_argument('--include-same-observation',action='store_true')
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    if not 0<=args.tag_weight<=1:parser.error('--tag-weight must be between 0 and 1')
    if args.top<1:parser.error('--top must be positive')
    matches=rank(args.case_id,args.top,args.tag_weight,args.same_class,args.direction_sensitive,args.include_same_observation)
    text=''.join(json.dumps(row,ensure_ascii=False)+'\n' for row in matches)
    if args.output:args.output.write_text(text,encoding='utf8')
    print(text,end='')
