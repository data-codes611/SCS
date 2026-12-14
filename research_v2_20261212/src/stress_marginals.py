"""Perturb empirical marginals; all support limits and iid assumptions stay explicit."""
import itertools,json
import numpy as np
import pandas as pd
from research_core import ROOT,CITIES,load,enumerate_objectives


def marginal_intervals(y,reach,weights,combos,epsilon,support_upper):
    assert 0<=epsilon<=1 and support_upper>=y.max()
    levels=np.unique(np.r_[0,y.ravel(),support_upper]);width=np.diff(levels)
    p=1-(y[None,:,:]<=levels[:-1,None,None]).mean(axis=1)
    masks=np.sum(np.left_shift(np.int64(1),combos),axis=1)
    lower=np.zeros(len(combos));upper=np.zeros(len(combos));cache={0:(0.,0.)}
    for r,w in zip(reach,weights):
        mask=int(np.sum(np.left_shift(np.int64(1),np.flatnonzero(r))))
        local,inverse=np.unique(masks&mask,return_inverse=True)
        for m in local:
            m=int(m)
            if m not in cache:
                s=[j for j in range(y.shape[1]) if m&(1<<j)]
                low=np.maximum(p[:,s]-epsilon,0).max(axis=1)
                high=np.minimum(1,np.minimum(p[:,s]+epsilon,1).sum(axis=1))
                cache[m]=(float(width@low),float(width@high))
        lower+=w*np.array([cache[int(m)][0] for m in local])[inverse]
        upper+=w*np.array([cache[int(m)][1] for m in local])[inverse]
    return lower,upper


def main():
    rng=np.random.default_rng(20261212)
    for _ in range(20):
        y=rng.random((4,5))*3;r=rng.integers(0,2,(4,5)).astype(bool);w=rng.random(4);w/=w.sum()
        combos,curves,obj,_,bounds=enumerate_objectives(y,r,w,k=2)
        low,high=marginal_intervals(y,r,w,combos,0,20)
        np.testing.assert_allclose(low,bounds['lower']);np.testing.assert_allclose(high,bounds['upper'])
        lo,hi=marginal_intervals(y,r,w,combos,.1,20)
        assert np.all(lo<=low+1e-10) and np.all(hi>=high-1e-10)
    rows=[]
    for city in CITIES:
        data=load(city);train=(data['dates'].year<=2024)&np.isfinite(data['matrix']).all(axis=1)
        if train.sum()<2:continue
        y=np.maximum(data['matrix'][train],0);combos,_,objectives,_,_=enumerate_objectives(y,data['reach'],data['weights'])
        index=int(np.flatnonzero(objectives['independent']>=objectives['independent'].max()-1e-10)[0]);other=np.arange(len(combos))!=index
        dkw=min(1.,np.sqrt(np.log(2*y.shape[1]/.05)/(2*len(y))))
        for epsilon,label in [(0,'empirical_exact'),(.05,'cdf_error_scenario'),(.1,'cdf_error_scenario'),(.2,'cdf_error_scenario'),(dkw,'hypothetical_iid_DKW20_95')]:
            for cap in [10.,20.]:
                support=max(cap,float(y.max()))
                low,high=marginal_intervals(y,data['reach'],data['weights'],combos,epsilon,support)
                regret=max(0.,float(high[other].max()-low[index]))
                rows.append({'city':city['id'],'train_dates':len(y),'epsilon':epsilon,'scenario':label,'assumed_support_upper_c':support,'nominal_support_c':cap,
                             'selected_lower_c':low[index],'selected_upper_c':high[index],'regret_upper_c':regret,'ranking_certified_under_scenario':regret<=1e-10,
                             'limitation':'support is an explicit sensitivity assumption; iid/DKW is not certified for cloud-selected time series'})
        print('Marginal stress',city['id'],flush=True)
    pd.DataFrame(rows).to_csv(ROOT/'results/marginal_uncertainty_stress.csv',index=False)
    (ROOT/'logs/marginal_stress_checks.json').write_text(json.dumps({'zero_radius_equivalence_cases':20,'interval_monotonicity_cases':20,'passed':True},indent=2))


if __name__=='__main__':main()
