"""All-date planning bounds: do not require every candidate to be simultaneously observed."""
import json
import math
import sys
import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from analyze_replay import CONFIG,ROOT,population_origins,compact_reachability
from core import greedy,evaluate,difference_bounds

cities=[json.loads((ROOT/'protocol/dense_frame_city.json').read_text())] if '--dense' in sys.argv else CONFIG['cities']
records=[];differences=[];daily=[]
for city in cities:
    name=city['id'];parks=gpd.read_file(ROOT/'data/derived'/f'{name}_parks.geojson').sort_values('park_id')
    frame=pd.concat([pd.read_csv(p) for p in sorted((ROOT/'data/derived/zonal_v2').glob(f'{name}_*.csv'))])
    cat=json.loads((ROOT/'data/raw'/f'{name}_landsat_catalog.json').read_text());dates=pd.DatetimeIndex([f['properties']['datetime'][:10] for f in cat['features']])
    allvalues=frame.pivot(index='date',columns='park_id',values='pci_500_q0').reindex(index=dates.strftime('%Y-%m-%d'),columns=parks.park_id)
    train=dates.year<=2024;test=dates.year==2026
    ordered=allvalues.iloc[train].notna().mean(axis=0).sort_values(ascending=False,kind='stable').index.to_numpy()
    utm=32600+int((city['lon']+180)//6)+1;origins=population_origins(city,utm)
    w=origins.population_estimate.to_numpy(copy=True);w/=w.sum()
    for count in [20,40]:
        ids=ordered[:count];values=allvalues.loc[:,ids].to_numpy()
        projected=parks.set_index('park_id').loc[ids].to_crs(utm)
        dist=shapely.distance(origins.geometry.to_numpy()[:,None],projected.geometry.to_numpy()[None,:])
        r,weights=compact_reachability(dist<=1250,w)
        success=(values>=1)[:,None,:]&r[None,:,:]
        unknown=(~np.isfinite(values))[:,None,:]&r[None,:,:]
        possible=success|unknown;k=math.ceil(count*.25)
        # Conditional marginals are a baseline assumption, not identification under arbitrary missingness.
        observed_p=np.divide((values[train]>=1).sum(axis=0),np.isfinite(values[train]).sum(axis=0),out=np.zeros(count),where=np.isfinite(values[train]).sum(axis=0)>0)
        selection={
            'static':greedy(success[train].astype(float),k,'static',r,weights),
            'independent_known_lower':greedy(success[train].astype(float),k,'independent',r,weights),
            'independent_conditional_observed':greedy((observed_p[None,None,:]*r[None,:,:]),k,'independent',r,weights),
            'joint_known_lower':greedy(success[train].astype(float),k,'joint',r,weights),
            'joint_possible_upper':greedy(possible[train].astype(float),k,'joint',r,weights)}
        for method,s in selection.items():
            lower=evaluate(success[test],s)@weights;upper=evaluate(possible[test],s)@weights
            assert np.all(lower<=upper+1e-12)
            records.append({'city':name,'core_count':count,'method':method,'budget_count':k,'train_catalogue_dates':int(train.sum()),'test_catalogue_dates':int(test.sum()),
                            'test_coverage_lower':lower.mean(),'test_coverage_upper':upper.mean(),'selected_ids':json.dumps([int(ids[j]) for j in s]),
                            'interpretation':'arbitrary missing states; lower/upper bounds, no estimated ground-truth success rate'})
            daily.extend({'city':name,'core_count':count,'method':method,'date':str(d.date()),'lower_coverage':lo,'upper_coverage':hi} for d,lo,hi in zip(dates[test],lower,upper))
        for baseline in ['static','independent_known_lower','independent_conditional_observed','joint_possible_upper']:
            low,high=difference_bounds(success[test],unknown[test],selection['joint_known_lower'],selection[baseline])
            differences.append({'city':name,'core_count':count,'joint':'joint_known_lower','baseline':baseline,'test_catalogue_dates':int(test.sum()),
                                'difference_lower':float((low@weights).mean()),'difference_upper':float((high@weights).mean()),
                                'same_selected_set':set(selection['joint_known_lower'])==set(selection[baseline])})
    print('All-date partial observations completed',name,flush=True)
prefix='dense_' if '--dense' in sys.argv else ''
for name,rows in [('partial_portfolio_bounds',records),('partial_paired_bounds',differences),('partial_portfolio_daily',daily)]:
    pd.DataFrame(rows).to_csv(ROOT/'results'/f'{prefix}{name}.csv',index=False)
