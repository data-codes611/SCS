"""Sharp finite-date bounds sharing every unknown park state across all origins."""
import itertools
import json
import time

import numpy as np
import pandas as pd
import psutil
from scipy.optimize import Bounds,LinearConstraint,milp
from scipy.sparse import coo_matrix

from research_core import ROOT,CITIES,load
from core import difference_bounds,greedy


def shared_bounds(status,reach,weights,a,b):
    """status -1 unknown,0 fail,1 pass. Solver assignments are endpoints, not data."""
    status=np.asarray(status);terms={};constant=0.
    for r,w in zip(reach,weights):
        for selected,sign in [(a,1),(b,-1)]:
            members=[j for j in selected if r[j]]
            if any(status[j]==1 for j in members):constant+=sign*w;continue
            unknown=tuple(sorted(j for j in members if status[j]==-1))
            if unknown:terms[unknown]=terms.get(unknown,0.)+sign*w
    terms={key:value for key,value in terms.items() if abs(value)>1e-12}
    if not terms:return {'lower':constant,'upper':constant,'attained_lower':constant,'attained_upper':constant,'optimal':True,'variables':0,'unknown_parks':int((status==-1).sum()),'min_assignment':'{}','max_assignment':'{}'}
    unknown=sorted(set(itertools.chain.from_iterable(terms)));index={j:i for i,j in enumerate(unknown)}
    nx=len(unknown);keys=list(terms);nv=nx+len(keys);cost=np.zeros(nv)
    rr=[];cc=[];vv=[];lower=[];upper=[]
    for k,key in enumerate(keys):
        z=nx+k;cost[z]=terms[key]
        row=len(lower);rr.append(row);cc.append(z);vv.append(1.)
        for j in key:rr.append(row);cc.append(index[j]);vv.append(-1.)
        lower.append(-np.inf);upper.append(0.)
        for j in key:
            row=len(lower);rr.extend([row,row]);cc.extend([index[j],z]);vv.extend([1.,-1.]);lower.append(-np.inf);upper.append(0.)
    matrix=coo_matrix((vv,(rr,cc)),shape=(len(lower),nv)).tocsr()
    constraint=LinearConstraint(matrix,lower,upper)
    answers=[]
    for sign in [1,-1]:
        result=milp(sign*cost,integrality=np.ones(nv),bounds=Bounds(np.zeros(nv),np.ones(nv)),constraints=constraint,options={'mip_rel_gap':0.,'time_limit':20.})
        if result.x is None or result.mip_dual_bound is None:raise RuntimeError(f'MILP failed without a valid bound: {result.message}')
        x=np.rint(result.x).astype(int);assignment={j:int(x[index[j]]) for j in unknown}
        completed=status.copy()
        for j,value in assignment.items():completed[j]=value
        # Parks absent from non-cancelling terms cannot change the difference.
        completed[completed==-1]=0
        score=lambda s:float(((completed[None,s]*reach[:,s]).any(axis=1))@weights)
        attained=score(a)-score(b)
        assert np.isclose(attained,constant+cost@x,atol=1e-8)
        answers.append((result,attained,assignment))
    lo,hi=answers
    return {'lower':float(constant+lo[0].mip_dual_bound),'upper':float(constant-hi[0].mip_dual_bound),
            'attained_lower':lo[1],'attained_upper':hi[1],'optimal':lo[0].status==hi[0].status==0,'variables':nv,'unknown_parks':int((status==-1).sum()),
            'min_assignment':json.dumps(lo[2]),'max_assignment':json.dumps(hi[2])}


def check():
    rng=np.random.default_rng(20261212)
    for _ in range(40):
        status=rng.integers(-1,2,5);r=rng.integers(0,2,(6,5)).astype(bool);w=rng.random(6);w/=w.sum()
        a=rng.choice(5,3,replace=False).tolist();b=rng.choice(5,3,replace=False).tolist()
        answer=shared_bounds(status,r,w,a,b);possible=[]
        for values in itertools.product([0,1],repeat=int((status==-1).sum())):
            x=status.copy();x[status==-1]=values
            possible.append(((x[None,a]*r[:,a]).any(axis=1)-(x[None,b]*r[:,b]).any(axis=1).astype(int))@w)
        assert answer['optimal']
        assert np.isclose(answer['lower'],min(possible)) and np.isclose(answer['upper'],max(possible))
    status=np.array([-1,1,1]);r=np.array([[1,1,0],[1,0,1]],bool);w=np.array([.5,.5]);a=[0,1];b=[0,2]
    result=shared_bounds(status,r,w,a,b)
    local_low,local_high=difference_bounds((status[None,:]==1)&r,(status[None,:]==-1)&r,a,b)
    assert np.isclose(local_low@w,-.5) and np.isclose(local_high@w,.5)
    assert abs(result['lower'])<1e-12 and abs(result['upper'])<1e-12
    print('Passed 40 exhaustive cases and a strict-tightening counterexample',flush=True)


def main():
    started=time.monotonic();check();rows=[];selections=[]
    for city in CITIES:
        data=load(city);x=data['matrix'];r=data['reach'];w=data['weights'];train=data['dates'].year<=2024
        for threshold in [.5,1,2]:
            known=(x>=threshold)[:,None,:]&r[None,:,:];unknown=(~np.isfinite(x))[:,None,:]&r[None,:,:]
            p=np.divide((x[train]>=threshold).sum(axis=0),np.isfinite(x[train]).sum(axis=0),out=np.zeros(20),where=np.isfinite(x[train]).sum(axis=0)>0)
            portfolios={'joint_known_lower':greedy(known[train].astype(float),5,'joint',r,w),
                        'independent_observed':greedy(p[None,None,:]*r[None,:,:],5,'independent',r,w),
                        'static':greedy(known[train].astype(float),5,'static',r,w)}
            selections.extend({'city':city['id'],'threshold_c':threshold,'method':m,'park_ids':json.dumps([int(data['ids'][j]) for j in s])} for m,s in portfolios.items())
            a=portfolios['joint_known_lower']
            for t,date in enumerate(data['dates']):
                if date.year not in [2025,2026]:continue
                status=np.where(np.isfinite(x[t]),(x[t]>=threshold).astype(int),-1)
                for baseline in ['independent_observed','static']:
                    b=portfolios[baseline];answer=shared_bounds(status,r,w,a,b)
                    lo,hi=difference_bounds(known[t],unknown[t],a,b)
                    naive_lo=float(lo@w);naive_hi=float(hi@w)
                    assert answer['lower']>=naive_lo-1e-8 and answer['upper']<=naive_hi+1e-8
                    rows.append({'city':city['id'],'date':date.strftime('%Y-%m-%d'),'year':date.year,'threshold_c':threshold,'baseline':baseline,
                                 'local_relaxation_lower':naive_lo,'local_relaxation_upper':naive_hi,**answer,
                                 'width_reduction':max(0,naive_hi-naive_lo-(answer['upper']-answer['lower']))})
        print('Shared-state bounds',city['id'],flush=True)
    pd.DataFrame(rows).to_csv(ROOT/'results/joint_missing_bounds.csv',index=False)
    pd.DataFrame(selections).to_csv(ROOT/'results/all_date_binary_selections.csv',index=False)
    (ROOT/'logs/shared_state_checks.json').write_text(json.dumps({'enumeration_tests':40,'strict_tightening_counterexamples':1,'passed':True,'solver_rows':len(rows),'all_solved_optimal':all(r['optimal'] for r in rows),
                'wall_seconds':time.monotonic()-started,'peak_working_set_bytes':psutil.Process().memory_info().peak_wset},indent=2))


if __name__=='__main__':main()
