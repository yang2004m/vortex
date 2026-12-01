from shared import *
import random

def main():
    checks=[]
    def ok(name,condition):
        assert condition,name
        checks.append(name)
    ok('strict IoU .5 is not a match',match([[0,0,2,1]],[[0,0,1,1]])['tp']==0)
    ok('duplicates penalized',match([[0,0,1,1]]*2,[[0,0,1,1]])['fp']==1)
    ok('empty false negative',match([],[[0,0,1,1]])['fn']==1)
    ok('remove true target loses recall',match([],[[0,0,1,1]])['tp']<match([[0,0,1,1]],[[0,0,1,1]])['tp'])
    ok('remove background reduces scoring FP',match([[0,0,1,1]],[[0,0,1,1]])['fp']<match([[0,0,1,1],[3,3,4,4]],[[0,0,1,1]])['fp'])
    ok('unknown retained primary',all(keep(x) for x in ['support','uncertain','invalid']))
    ok('reject only primary',not keep('reject'))
    ok('strict-support sensitivity not primary',not keep('uncertain','support_only_sensitivity'))
    ok('no semantic salvage',decision('Yes, this is a vortex')['decision']=='invalid')
    ok('no markdown salvage',decision('```json\n{"decision":"reject","evidence":"blob"}\n```')['decision']=='invalid')
    ok('unexpected key rejected',not decision('{"decision":"reject","evidence":"blob","score":1}')['valid'])
    ok('timeout retained invalid',keep(decision('{"decision":"reject","evidence":"blob"}',timeout=True)['decision']))
    ok('cap retained invalid',keep(decision('{"decision":"reject","evidence":"blob"}',cap=True)['decision']))
    ok('valid rejection parsed',decision('{"decision":"reject","evidence":"isolated bright patch"}')['decision']=='reject')
    ok('boolean coordinates rejected',not parse_boxes('[[true,0,10,20]]',440,440)['schema_ok'])
    ok('nonfinite coordinates rejected',not parse_boxes('[[0,0,NaN,20]]',440,440)['schema_ok'])
    ok('edge crop bounded',crop_bounds([0,0,10,20],440,440)==[0,0,13,25])
    ok('full-image crop no overflow',crop_bounds([0,0,440,440],440,440)==[0,0,440,440])
    ok('zero-truth F1 not invented',aggregate([match([],[])])['f1'] is None)
    # Independent matrix implementation checks production greedy matching on randomized cases.
    import numpy as np
    rng=random.Random(26)
    for _ in range(100):
        a=np.array([[rng.random()*10,rng.random()*10,rng.random()*4+11,rng.random()*4+11] for _ in range(4)])
        b=np.array([[rng.random()*10,rng.random()*10,rng.random()*4+11,rng.random()*4+11] for _ in range(3)])
        inter=np.maximum(0,np.minimum(a[:,None,2:],b[None,:,2:])-np.maximum(a[:,None,:2],b[None,:,:2])).prod(-1)
        area_a=(a[:,2:]-a[:,:2]).prod(-1);area_b=(b[:,2:]-b[:,:2]).prod(-1)
        mat=inter/(area_a[:,None]+area_b[None,:]-inter)
        edges=sorted([(-mat[i,j],i,j) for i in range(4) for j in range(3)])
        used_a,used_b=set(),set()
        for neg,i,j in edges:
            if -neg>.5 and i not in used_a and j not in used_b:used_a.add(i);used_b.add(j)
        assert match(a.tolist(),b.tolist())['tp']==len(used_a)
    checks.append('100 independent NumPy greedy-matching comparisons')
    put(ROOT/'review/contract_tests.json',{'state':'PASS','checks':checks,'model_forwards':0,'updates':0,'generations':0,'time':utc()})
    print(json.dumps({'state':'PASS','checks':len(checks)}),flush=True)

if __name__=='__main__':main()
