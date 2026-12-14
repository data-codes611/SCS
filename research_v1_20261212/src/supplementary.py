"""Paired decisions, exact primary-budget checks, covariance attribution and null replays."""
import itertools
import json
import time
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
import psutil

from analyze_replay import CONFIG, ROOT, compact_reachability, load_city
from core import evaluate, greedy, difference_bounds

SEED=CONFIG['seeds'][0]


def paired_decisions(prefix=''):
    frame=pd.read_csv(ROOT/'results'/f'{prefix}portfolio_daily.csv')
    keys=['dataset','specification','access','radius','split','threshold_c','budget_fraction','budget_count']
    rows=[]
    for key,group in frame.groupby(keys):
        for outcome in ['coverage','best_cooling_c']:
            wide=group.pivot(index='date',columns='method',values=outcome)
            for baseline in ['static','mean','independent','joint_continuous']:
                if baseline not in wide or 'joint' not in wide:continue
                difference=(wide['joint']-wide[baseline]).to_numpy()
                rng=np.random.default_rng(SEED)
                draw=rng.integers(0,len(difference),(2000,len(difference)))
                low,high=np.quantile(difference[draw].mean(axis=1),[.025,.975]) if len(difference)>1 else (np.nan,np.nan)
                rows.append({**dict(zip(keys,key)),'outcome':outcome,'baseline':baseline,'dates':len(difference),'joint_minus_baseline':difference.mean(),
                             'conditional_boot_lo':low,'conditional_boot_hi':high,'positive_dates':int((difference>1e-12).sum()),'negative_dates':int((difference< -1e-12).sum())})
    pd.DataFrame(rows).to_csv(ROOT/'results'/f'{prefix}paired_decision_differences.csv',index=False)


def exact_primary(panel):
    raw=panel['raw']; dates=panel['dates']; w=panel['weights']; reach=panel['reachable']
    train=dates.year<=2024;test=dates.year==2026
    if train.sum()<2 or not test.any():return []
    active=(raw>=1)&reach[None,:,:];positive=np.maximum(raw,0)
    n=raw.shape[2];k=int(np.ceil(n*.25));combos=np.array(list(itertools.combinations(range(n),k)))
    p=active[train].mean(axis=0);mean=positive[train].mean(axis=0)
    objective={name:np.empty(len(combos)) for name in ['static','mean','independent','joint','joint_continuous','test_oracle']}
    for start in range(0,len(combos),256):
        part=combos[start:start+256];sl=slice(start,start+len(part))
        objective['static'][sl]=reach[:,part].any(axis=-1).T@w
        objective['mean'][sl]=mean[:,part].max(axis=-1).T@w
        objective['independent'][sl]=(1-np.prod(1-p[:,part],axis=-1)).T@w
        objective['joint'][sl]=active[train][:,:,part].any(axis=-1).mean(axis=0).T@w
        objective['joint_continuous'][sl]=positive[train][:,:,part].max(axis=-1).mean(axis=0).T@w
        objective['test_oracle'][sl]=active[test][:,:,part].any(axis=-1).mean(axis=0).T@w
    rows=[]
    for method,values in objective.items():
        best=int(np.argmax(values));chosen=combos[best]
        if method=='test_oracle':gap=np.nan
        else:
            util=positive if method in ['mean','joint_continuous'] else active.astype(float)
            chosen_g=greedy(util[train],k,'joint' if method=='joint_continuous' else method,reach,w)
            index=next(i for i,c in enumerate(combos) if set(c)==set(chosen_g))
            gap=values[best]-values[index]
            assert gap>=-1e-10
        coverage=evaluate(active[test],chosen)@w
        rows.append({'city':panel['name'],'access':panel['access'],'method':method,'combinations':len(combos),'train_dates':int(train.sum()),'test_dates':int(test.sum()),
                     'exact_objective':values[best],'greedy_training_gap':gap,'heldout_coverage':coverage.mean(),'heldout_q25':np.quantile(coverage,.25),
                     'heldout_best_cooling_c':(evaluate(positive[test],chosen)@w).mean(),'selected_park_ids':json.dumps([int(panel['park_ids'][j]) for j in chosen]),
                     'test_daily_coverage':json.dumps(coverage.tolist()),'dates':json.dumps(dates[test].strftime('%Y-%m-%d').tolist())})
    return rows


def null_permutations(panel):
    raw=panel['raw'];w=panel['weights'];reach=panel['reachable'];dates=panel['dates']
    # Recover date-by-park status from reachable patterns. Unreachable parks remain false.
    active=((raw>=1)&reach[None,:,:]).any(axis=1)
    actual=(active.astype(float)@reach.T>0)@w
    weather=json.loads((ROOT/'data/raw'/f'{panel["name"]}_weather_era5land.json').read_text())
    daily=pd.DataFrame(weather['daily']).set_index('time')
    temp=daily.loc[dates.strftime('%Y-%m-%d'),'temperature_2m_max'].to_numpy()
    tercile=np.searchsorted(np.quantile(temp,[1/3,2/3]),temp,side='right')
    groups={'unrestricted':[np.arange(len(dates))],
            'within_year':[np.flatnonzero(dates.year==year) for year in np.unique(dates.year)],
            'within_weather_tercile':[np.flatnonzero(tercile==q) for q in np.unique(tercile)]}
    rows=[];samples=[]
    for seed in CONFIG['seeds']:
        for mode,blocks in groups.items():
            rng=np.random.default_rng(seed);values=[]
            for start in range(0,999,25):
                count=min(25,999-start)
                perm=np.broadcast_to(active,(count,*active.shape)).copy()
                for b in range(count):
                    for j in range(active.shape[1]):
                        for block in blocks:perm[b,block,j]=active[rng.permutation(block),j]
                assert np.array_equal(perm.sum(axis=1),np.broadcast_to(active.sum(axis=0),(count,active.shape[1])))
                score=((perm.astype(float)@reach.T)>0)@w
                values.extend(score.mean(axis=1))
            a=np.asarray(values);low,high=np.quantile(a,[.025,.975])
            rows.append({'city':panel['name'],'mode':mode,'seed':seed,'dates':len(dates),'actual_coverage':actual.mean(),'null_mean_coverage':a.mean(),
                         'null_low':low,'null_high':high,'null_minus_actual':a.mean()-actual.mean(),'conditional_one_sided_rank':(1+(a<=actual.mean()+1e-12).sum())/1000,
                         'movable_date_fraction':sum(len(b) for b in blocks if len(b)>1)/len(dates),'interpretation':'conditional randomisation diagnostic; exchangeability not assumed proved'})
            samples.extend({'city':panel['name'],'mode':mode,'seed':seed,'replicate':j,'coverage':float(v)} for j,v in enumerate(a))
    return rows,samples


def covariance_and_missingness(city,panels):
    frames=[pd.read_csv(p) for p in sorted((ROOT/'data/derived/zonal_v2').glob(f'{city["id"]}_*.csv'))]
    frame=pd.concat(frames,ignore_index=True)
    parks=gpd.read_file(ROOT/'data/derived'/f'{city["id"]}_parks.geojson').sort_values('park_id')
    ids=parks.park_id.to_numpy();utm=32600+int((city['lon']+180)//6)+1
    projected=parks.to_crs(utm);allparks=gpd.read_parquet(ROOT/'data/derived'/f'{city["id"]}_all_parks.parquet').to_crs(utm)
    union=shapely.union_all(allparks.geometry.to_numpy())
    rings=[p.buffer(500).difference(union) for p in projected.geometry]
    weather=json.loads((ROOT/'data/raw'/f'{city["id"]}_weather_era5land.json').read_text())
    daily=pd.DataFrame(weather['daily']).set_index('time');daily.index=pd.to_datetime(daily.index)
    daily['rain7']=daily.precipitation_sum.rolling(7,min_periods=7).sum().shift(1)
    dates=pd.DatetimeIndex(sorted(frame.date.unique()))
    features=daily.reindex(dates)[['temperature_2m_max','rain7']].to_numpy()
    # Descriptive residualisation only; no causal attribution or prediction claim.
    features=(features-features.mean(axis=0))/np.maximum(features.std(axis=0),1e-9)
    design=np.column_stack([np.ones(len(dates)),features])
    pivots={name:frame.pivot(index='date',columns='park_id',values=name).reindex(index=dates.strftime('%Y-%m-%d'),columns=ids).to_numpy() for name in ['pci_500_q0','park_lst_q0','ref_lst_500_q0']}
    cooling=pivots['pci_500_q0'];residual=np.full_like(cooling,np.nan)
    for j in range(len(ids)):
        valid=np.isfinite(cooling[:,j]);x=design[valid];y=cooling[valid,j]
        if len(y)>=6:
            beta=np.linalg.solve(x.T@x+np.diag([0,1,1]),x.T@y)
            residual[valid,j]=y-x@beta
    rows=[]
    for a,b in itertools.combinations(range(len(ids)),2):
        valid=np.isfinite(cooling[:,a])&np.isfinite(cooling[:,b]);n=int(valid.sum())
        if n<8:continue
        p=pivots['park_lst_q0'][valid][:,[a,b]];r=pivots['ref_lst_500_q0'][valid][:,[a,b]];c=cooling[valid][:,[a,b]]
        cov=lambda x,y:float(np.cov(x,y,ddof=1)[0,1])
        rr=cov(r[:,0],r[:,1]);pp=cov(p[:,0],p[:,1]);rp=cov(r[:,0],p[:,1]);pr=cov(p[:,0],r[:,1]);cc=cov(c[:,0],c[:,1])
        assert np.isclose(cc,rr+pp-rp-pr,atol=1e-9)
        overlap=rings[a].intersection(rings[b]).area/max(1e-9,min(rings[a].area,rings[b].area))
        resc=residual[valid][:,[a,b]]
        rows.append({'city':city['id'],'park_a':int(ids[a]),'park_b':int(ids[b]),'joint_dates':n,'centroid_distance_m':projected.geometry.iloc[a].centroid.distance(projected.geometry.iloc[b].centroid),
                     'reference_overlap_fraction':overlap,'pci_correlation':np.corrcoef(c.T)[0,1],'weather_residual_correlation':np.corrcoef(resc.T)[0,1] if np.isfinite(resc).all() else np.nan,
                     'pci_covariance':cc,'ref_ref_covariance':rr,'park_park_covariance':pp,'ref_park_covariance':rp,'park_ref_covariance':pr})
    qa=[]
    for field in ['pci_500_q0','pci_300_q0','pci_700_q0','pci_500_q2','pci_500_q3','pci_500_q4','pci_land_500_q0','pci_core_500_q0','pci_farcloud_500_q0']:
        valid=frame[field].notna()
        qa.append({'city':city['id'],'field':field,'valid_park_dates':int(valid.sum()),'total_park_dates':len(frame),'mean_pci':frame.loc[valid,field].mean(),
                   'park_stqa_mean_k':frame.loc[valid,'park_stqa_mean_k'].mean(),'ref_stqa_mean_k':frame.loc[valid,'ref_stqa_mean_500_k'].mean()})
    coverage=[]
    audit=pd.read_csv(ROOT/'results'/f'{city["id"]}_observation_audit.csv')
    for hot in [False,True]:
        part=audit[audit.hot35==hot]
        coverage.append({'city':city['id'],'hot35':hot,'catalogue_dates':len(part),'core_complete_dates':int(part.core_complete.sum()),
                         'complete_fraction':part.core_complete.mean() if len(part) else np.nan})
    return rows,qa,coverage


def matched_measurement(city):
    frame=pd.concat([pd.read_csv(p) for p in sorted((ROOT/'data/derived/zonal_v2').glob(f'{city["id"]}_*.csv'))])
    ids=pd.read_csv(ROOT/'results'/f'{city["id"]}_training_quality_selection.csv').park_id.to_list()
    dist=np.load(ROOT/'data/derived'/f'{city["id"]}_geometry_distance.npz')
    assert list(dist['park_ids'])==ids
    weights=dist['population_estimate']/dist['population_estimate'].sum();reach,weights=compact_reachability(dist['distance_m']<=1250,weights)
    primary=frame.pivot(index='date',columns='park_id',values='pci_500_q0').reindex(columns=ids)
    rows=[]
    for field in ['pci_300_q0','pci_700_q0','pci_500_q2','pci_500_q3','pci_500_q4','pci_land_500_q0','pci_core_500_q0','pci_farcloud_500_q0']:
        alt=frame.pivot(index='date',columns='park_id',values=field).reindex(index=primary.index,columns=ids)
        valid=primary.notna().all(axis=1)&alt.notna().all(axis=1)
        if not valid.any():
            rows.append({'city':city['id'],'alternative':field,'matched_dates':0});continue
        for label,data in [('primary',primary.loc[valid].to_numpy()),('alternative',alt.loc[valid].to_numpy())]:
            active=data>=1;p=active.mean(axis=0)[None,:]*reach
            actual=((active.astype(float)@reach.T)>0)@weights
            independence=(1-np.prod(1-p,axis=1))@weights
            rows.append({'city':city['id'],'alternative':field,'version':label,'matched_dates':int(valid.sum()),'observed_available':actual.mean(),
                         'independent_available':independence,'optimism':independence-actual.mean(),'mean_pci_c':data.mean()})
    return rows


def missing_portfolio_bounds(city,prefix=''):
    """All 2026 catalogue dates: no temperature imputation; shared portfolios cancel."""
    name=city['id'];chosen=pd.read_csv(ROOT/'results'/f'{prefix}selected_portfolios.csv')
    chosen=chosen[(chosen.dataset==name)&(chosen.specification=='pci_500_q0')&(chosen.access=='geometry_population')&(chosen.radius==1250)&
                  (chosen.split=='fixed_test_2026')&(chosen.threshold_c==1)&(chosen.budget_fraction==.25)]
    if chosen.empty:return [],[]
    dist=np.load(ROOT/'data/derived'/f'{name}_geometry_distance.npz');ids=list(dist['park_ids'])
    reach=dist['distance_m']<=1250;weights=dist['population_estimate']/dist['population_estimate'].sum()
    frame=pd.concat([pd.read_csv(p) for p in sorted((ROOT/'data/derived/zonal_v2').glob(f'{name}_*.csv'))])
    cat=json.loads((ROOT/'data/raw'/f'{name}_landsat_catalog.json').read_text())
    dates=[f['properties']['datetime'][:10] for f in cat['features'] if f['properties']['datetime'].startswith('2026')]
    matrix=frame.pivot(index='date',columns='park_id',values='pci_500_q0').reindex(index=dates,columns=ids).to_numpy()
    success=(matrix>=1)[:,None,:]&reach[None,:,:];unknown=(~np.isfinite(matrix))[:,None,:]&reach[None,:,:]
    selections={m:[ids.index(j) for j in g.park_id] for m,g in chosen.groupby('method')}
    rows=[];paired=[]
    for method,selection in selections.items():
        lower=success[:,:,selection].any(axis=2);upper=lower|unknown[:,:,selection].any(axis=2)
        for d,date in enumerate(dates):rows.append({'city':name,'date':date,'method':method,'lower_coverage':lower[d]@weights,'upper_coverage':upper[d]@weights})
    a=selections['joint']
    for method,b in selections.items():
        if method=='joint':continue
        low,high=difference_bounds(success,unknown,a,b)
        if set(a)==set(b):assert not low.any() and not high.any()
        for d,date in enumerate(dates):paired.append({'city':name,'date':date,'baseline':method,'lower_joint_minus_baseline':low[d]@weights,'upper_joint_minus_baseline':high[d]@weights})
    return rows,paired


def main():
    started=time.monotonic()
    paired_decisions();exact=[];null=[];samples=[];pairs=[];quality=[];missing=[];matched=[];policy_bounds=[];paired_bounds=[]
    for city in CONFIG['cities']:
        panels,_=load_city(city)
        primary=[p for p in panels if p['specification']=='pci_500_q0' and p['radius']==1250 and p['access']=='geometry_population']
        if primary:
            exact.extend(exact_primary(primary[0]));nn,ss=null_permutations(primary[0]);null.extend(nn);samples.extend(ss)
        pair,qa,cover=covariance_and_missingness(city,panels);pairs.extend(pair);quality.extend(qa);missing.extend(cover)
        matched.extend(matched_measurement(city))
        bb,dd=missing_portfolio_bounds(city);policy_bounds.extend(bb);paired_bounds.extend(dd)
        print('Supplementary completed',city['id'],len(pair),'pairs',flush=True)
    for filename,records in [('exact_primary',exact),('null_permutation_summary',null),('null_permutation_samples',samples),('pair_covariance_decomposition',pairs),('qa_sensitivity_audit',quality),('heat_observation_audit',missing),('matched_measurement_sensitivity',matched),('missing_portfolio_bounds',policy_bounds),('missing_paired_bounds',paired_bounds)]:
        pd.DataFrame(records).to_csv(ROOT/'results'/f'{filename}.csv',index=False)
    (ROOT/'logs/supplementary_resources.json').write_text(json.dumps({'wall_seconds':time.monotonic()-started,'peak_working_set_bytes':psutil.Process().memory_info().peak_wset},indent=2))


if __name__=='__main__':main()
