"""Small independent checks for exact origin aggregation and exhaustive objectives."""
import itertools
import numpy as np
from analyze_replay import compact_reachability
from core import greedy,evaluate,difference_bounds

rng=np.random.default_rng(20261212)
for _ in range(30):
    r=rng.integers(0,2,(100,6)).astype(bool);w=rng.random(100);w/=w.sum()
    patterns,grouped=compact_reachability(r,w);thermal=rng.uniform(0,4,(7,6))
    original=np.where(r[None,:,:],thermal[:,None,:],0)
    compact=np.where(patterns[None,:,:],thermal[:,None,:],0)
    for mode in ['joint','independent','mean','static']:
        a=(original>=2).astype(float) if mode=='independent' else original
        b=(compact>=2).astype(float) if mode=='independent' else compact
        s=greedy(a,3,mode,r,w);t=greedy(b,3,mode,patterns,grouped)
        assert s==t
        assert np.allclose(evaluate(a,s)@w,evaluate(b,t)@grouped)
    combos=np.array(list(itertools.combinations(range(6),3)))
    for j,subset in enumerate(combos):
        batched=compact[:,:,combos].max(axis=-1).mean(axis=0).T@grouped
        assert np.isclose(batched[j],(evaluate(compact,subset)@grouped).mean())
print('Passed: 30 random panels, four greedy modes; exact aggregation and batched subset objectives')
for states in itertools.product([-1,0,1],repeat=4):
    success=np.array(states)==1;unknown=np.array(states)==-1
    for a,b in [([0,1],[1,2]),([0,1],[0,1]),([],[0]),([0,1,2,3],[])]:
        low,high=difference_bounds(success,unknown,a,b);truth=[]
        for assignment in itertools.product([False,True],repeat=int(unknown.sum())):
            x=success.copy();x[unknown]=assignment
            truth.append(int(x[a].any())-int(x[b].any()))
        assert low==min(truth) and high==max(truth)
print('Passed: exact shared-unknown difference bounds for 81 states and four portfolio pairs')
