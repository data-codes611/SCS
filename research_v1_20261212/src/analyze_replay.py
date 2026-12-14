"""Independent reference reproduction and fixed-split portfolio exploration."""
import itertools
import json
import math
import sys
import time
import zipfile
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import shapely
import psutil
from rasterio.windows import from_bounds

from core import evaluate, greedy

ROOT = Path(__file__).resolve().parents[1]
(ROOT / 'logs').mkdir(parents=True, exist_ok=True)
(ROOT / 'work').mkdir(parents=True, exist_ok=True)

CONFIG = json.loads((ROOT/'protocol/protocol_v1.json').read_text())
SEED = CONFIG['seeds'][0]


def reproduce_reference():
    root = ROOT/'data/raw/land2026_package/Land_OSF_Code_and_Cleaned_Data'
    inputs = root/'outputs/ag_review/inputs'
    clean = pd.read_csv(inputs/'clean.csv')
    with zipfile.ZipFile(inputs/'od.zip') as archive:
        parks = pd.read_csv(archive.open('Destination_77_records_area_cleaned.csv')).sort_values('destination_record_id')
        od = pd.read_csv(archive.open('OD_4851_cleaned_full.csv'))
    ids = parks.destination_record_id.to_numpy()
    origins = np.sort(od.origin_id.unique())
    dates = np.sort(clean.image_date.unique())
    time = od.pivot(index='origin_id',columns='destination_record_id',values='walk_time_min').reindex(index=origins,columns=ids).to_numpy()
    thermal = clean.pivot(index='image_date',columns='destination_record_id',values='PCI_clean_500_C').reindex(index=dates,columns=ids).to_numpy()
    assert thermal.shape==(14,77) and time.shape==(63,77) and np.isfinite(thermal).all()
    rows = []
    for threshold in [10,15,20]:
        ca = (time<=threshold) @ (np.maximum(thermal,0)*parks.area_ha_clean.to_numpy()).T
        mean = ca.mean(axis=1); lower = np.quantile(ca,.25,axis=1); gap = mean-lower
        for i,origin in enumerate(origins):
            rows.append({'sample':77,'origin_id':origin,'threshold':threshold,'MeanCA':mean[i],'QCA':lower[i],'AG':gap[i],'TAG':gap[i]/mean[i] if mean[i]>0 else np.nan})
    independent = pd.DataFrame(rows)
    reference = pd.read_csv(root/'reference_results/outputs/ag_review/results/street_metrics.csv').query('sample==77')
    joined = independent.merge(reference,on=['sample','origin_id','threshold'],suffixes=('_new','_ref'),validate='one_to_one')
    audit = []
    for metric in ['MeanCA','QCA','AG','TAG']:
        x,y=joined[f'{metric}_new'],joined[f'{metric}_ref']
        assert np.array_equal(x.isna(),y.isna()) and np.allclose(x,y,equal_nan=True,atol=1e-8,rtol=1e-7)
        audit.append({'metric':metric,'comparisons':len(joined),'max_abs_difference':float((x-y).abs().max()),'passed':True})
    pd.DataFrame(audit).to_csv(ROOT/'results/reference_reproduction.csv',index=False)
    independent.to_csv(ROOT/'results/reference_recomputed_metrics.csv',index=False)
    sites=np.sort(parks.park_site_id.unique())
    sitecol={site:j for j,site in enumerate(sites)}
    panels=[]
    for minutes in [10,15,20]:
        reachable=np.zeros((63,len(sites)),bool)
        raw=np.full((14,63,len(sites)),-np.inf)
        for d,row in enumerate(parks.itertuples()):
            j=sitecol[row.park_site_id]; reach=time[:,d]<=minutes
            reachable[:,j] |= reach
            raw[:,:,j]=np.maximum(raw[:,:,j],np.where(reach[None,:],thermal[:,d,None],-np.inf))
        panels.append({'name':'published_tianjin','radius':minutes,'unit':'archived walking minutes','raw':raw,'reachable':reachable,'dates':pd.DatetimeIndex(dates),'weights':np.ones(63)/63,'source':'published cleaned numerical tables; not an independent thermal reconstruction','park_ids':sites.tolist()})
    print('Reference reproduction passed',audit,flush=True)
    return panels


def population_origins(city,crs):
    path=ROOT/'data/raw/worldpop_chn_2025_1km.tif'
    if not path.exists():
        raise FileNotFoundError('Population raster is required; do not silently label equal weights population weights')
    with rasterio.open(path) as dataset:
        window=from_bounds(*city['bbox'],dataset.transform).round_offsets().round_lengths()
        data=dataset.read(1,window=window)
        transform=dataset.window_transform(window)
        row,col=np.where(np.isfinite(data)&(data>0))
        x,y=rasterio.transform.xy(transform,row,col,offset='center')
    origins=gpd.GeoDataFrame({'population_estimate':data[row,col].astype(float),'origin_id':np.arange(len(row))},geometry=gpd.points_from_xy(x,y),crs=4326)
    return origins.to_crs(crs)


def compact_reachability(reachable,weights):
    """Exact aggregation: identical destination sets have identical scenario utility."""
    patterns,inverse=np.unique(reachable,axis=0,return_inverse=True)
    grouped=np.bincount(inverse,weights=weights,minlength=len(patterns))
    assert np.isclose(grouped.sum(),np.sum(weights))
    return patterns,grouped


def load_city(city):
    files=sorted((ROOT/'data/derived/zonal_v2').glob(f'{city["id"]}_*.csv'))
    if not files:
        return [],{'city':city['id'],'status':'no extracted observations'}
    frame=pd.concat([pd.read_csv(p) for p in files],ignore_index=True)
    assert not frame.duplicated(['date','park_id']).any()
    cat=json.loads((ROOT/'data/raw'/f'{city["id"]}_landsat_catalog.json').read_text())
    dates=pd.DatetimeIndex([f['properties']['datetime'][:10] for f in cat['features']])
    parks=gpd.read_file(ROOT/'data/derived'/f'{city["id"]}_parks.geojson').sort_values('park_id')
    primary=frame.pivot(index='date',columns='park_id',values='pci_500_q0').reindex(index=dates.strftime('%Y-%m-%d'),columns=parks.park_id)
    train=dates.year<=2024
    availability=primary.iloc[train].notna().mean(axis=0)
    keep=availability.sort_values(ascending=False,kind='stable').index[:min(20,len(parks))].to_numpy()
    chosen_parks=parks.set_index('park_id').loc[keep].reset_index()
    utm=32600+int((city['lon']+180)//6)+1
    projected=chosen_parks.to_crs(utm)
    origins=population_origins(city,utm)
    distance=shapely.distance(origins.geometry.to_numpy()[:,None],projected.geometry.to_numpy()[None,:])
    origins.to_crs(4326).to_parquet(ROOT/'data/derived'/f'{city["id"]}_origins.parquet')
    np.savez_compressed(ROOT/'data/derived'/f'{city["id"]}_geometry_distance.npz',distance_m=distance,park_ids=keep,population_estimate=origins.population_estimate.to_numpy())
    selection=pd.DataFrame({'park_id':keep,'training_valid_fraction':availability.loc[keep].to_numpy()})
    selection.to_csv(ROOT/'results'/f'{city["id"]}_training_quality_selection.csv',index=False)
    weather=json.loads((ROOT/'data/raw'/f'{city["id"]}_weather_era5land.json').read_text())
    daily=pd.DataFrame(weather['daily']).set_index('time')
    hot=np.array([daily.loc[d.strftime('%Y-%m-%d'),'temperature_2m_max']>=35 for d in dates])
    weights=origins.population_estimate.to_numpy(copy=True); weights/=weights.sum()
    audit={'city':city['id'],'catalogue_dates':len(dates),'extracted_dates':frame.date.nunique(),'candidate_parks':len(parks),'core_parks':len(keep),'origins':len(origins),
           'population_estimate':float(origins.population_estimate.sum()),'observed_fraction_all':float(primary.notna().to_numpy().mean()),'hot_catalogue_dates':int(hot.sum())}
    complete=primary.loc[:,keep].notna().all(axis=1).to_numpy()
    audit.update({'complete_primary_dates':int(complete.sum()),'complete_train_dates':int((complete&train).sum()),'complete_validation_dates':int((complete&(dates.year==2025)).sum()),'complete_test_dates':int((complete&(dates.year==2026)).sum()),'complete_hot_dates':int((complete&hot).sum())})
    space=[]
    mapped=gpd.read_parquet(ROOT/'data/derived'/f'{city["id"]}_all_parks.parquet')
    for label,geometry in [('core20',chosen_parks),('selected40',parks),('all_mapped_5to500ha_access_unverified',mapped[mapped.area_ha.between(5,500)])]:
        d=shapely.distance(origins.geometry.to_numpy()[:,None],geometry.to_crs(utm).geometry.to_numpy()[None,:])
        for radius in [833,1250,1667]:
            count=(d<=radius).sum(axis=1)
            space.append({'city':city['id'],'inventory':label,'parks':len(geometry),'radius_m':radius,'any_reachable_population_weight':float((count>=1)@weights),
                          'multiple_reachable_population_weight':float((count>=2)@weights)})
    pd.DataFrame(space).to_csv(ROOT/'results'/f'{city["id"]}_spatial_selection_audit.csv',index=False)
    pd.DataFrame({'date':dates,'year':dates.year,'all_parks_valid':primary.notna().sum(axis=1).to_numpy(),'core_complete':complete,'hot35':hot}).to_csv(ROOT/'results'/f'{city["id"]}_observation_audit.csv',index=False)
    # Missing binary status yields bounds without filling the thermal observations.
    missing=[]
    values=primary.loc[:,keep].to_numpy()
    for radius in [833,1250,1667]:
        reachable=distance<=radius
        known_success=((values>=1)[:,None,:]&reachable[None,:,:]).any(axis=2)
        possibly_success=known_success | ((~np.isfinite(values))[:,None,:]&reachable[None,:,:]).any(axis=2)
        for d,date in enumerate(dates):
            missing.append({'city':city['id'],'date':date,'radius_m':radius,'lower_available':float(known_success[d]@weights),'upper_available':float(possibly_success[d]@weights)})
    pd.DataFrame(missing).to_csv(ROOT/'results'/f'{city["id"]}_missingness_bounds.csv',index=False)
    panels=[]
    access=[('geometry_population',distance,weights)]
    if city['id']=='beijing':
        network=np.load(ROOT/'data/derived/beijing_network_distance.npz')
        assert np.allclose(network['population_estimate'],origins.population_estimate)
        columns=[list(network['park_ids']).index(j) for j in keep]
        access.append(('network_population',network['distance_m'][:,columns],weights))
    access.append(('geometry_equal_origins',distance,np.ones(len(origins))/len(origins)))
    for field in ['pci_500_q0','pci_300_q0','pci_700_q0','pci_500_q2','pci_500_q3','pci_500_q4','pci_land_500_q0','pci_core_500_q0','pci_farcloud_500_q0']:
        matrix=frame.pivot(index='date',columns='park_id',values=field).reindex(index=dates.strftime('%Y-%m-%d'),columns=keep).to_numpy()
        valid=np.isfinite(matrix).all(axis=1)
        if not valid.any():
            continue
        for access_name,dist,origin_weights in access if field=='pci_500_q0' else access[:1]:
            for radius in [833,1250,1667] if field=='pci_500_q0' and access_name!='geometry_equal_origins' else [1250]:
                reachable,grouped=compact_reachability(dist<=radius,origin_weights)
                raw=np.where(reachable[None,:,:],matrix[valid,None,:],-np.inf)
                panels.append({'name':city['id'],'radius':radius,'unit':'modelled network metres' if access_name.startswith('network') else 'straight-line metres to park boundary',
                               'raw':raw,'reachable':reachable,'dates':dates[valid],'weights':grouped,'source':'independently reconstructed public COG windows',
                               'specification':field,'access':access_name,'original_origins':len(origins),'park_ids':keep.tolist(),'hot':hot[valid]})
    # Keep common physical contrasts for attribution and figure diagnostics.
    primary.loc[:,keep].to_csv(ROOT/'data/derived'/f'{city["id"]}_thermal_panel.csv')
    for count in [10,30,40]:
        extra_ids=availability.sort_values(ascending=False,kind='stable').index[:count].to_numpy()
        matrix=primary.loc[:,extra_ids].to_numpy();valid=np.isfinite(matrix).all(axis=1)
        if not valid.any():continue
        extra_parks=parks.set_index('park_id').loc[extra_ids].to_crs(utm)
        dist=shapely.distance(origins.geometry.to_numpy()[:,None],extra_parks.geometry.to_numpy()[None,:])
        reachable,grouped=compact_reachability(dist<=1250,weights)
        panels.append({'name':city['id'],'radius':1250,'unit':'straight-line metres to park boundary','raw':np.where(reachable[None,:,:],matrix[valid,None,:],-np.inf),
                       'reachable':reachable,'dates':dates[valid],'weights':grouped,'source':'independently reconstructed public COG windows',
                       'specification':f'pci_500_q0_core{count}','access':'geometry_population','original_origins':len(origins),'park_ids':extra_ids.tolist(),'hot':hot[valid]})
    return panels,audit


def diagnostic(panel):
    raw=panel['raw']; reachable=panel['reachable']; dates=panel['dates']; weights=panel['weights']
    count=reachable.sum(axis=1)
    rows=[]
    for threshold in [0,.5,1,2]:
        active=(raw>=threshold)&reachable[None,:,:]
        p=active.mean(axis=0)
        actual=active.any(axis=2).mean(axis=0)
        independence=1-np.prod(1-p,axis=1)
        low=p.max(axis=1)
        high=np.minimum(1,p.sum(axis=1))
        bound=np.maximum(independence-low,high-independence)
        assert abs((independence-actual)@weights)<=bound@weights+1e-10
        redundancy=count>=2
        row={'dataset':panel['name'],'specification':panel.get('specification','published_500m'),'access':panel.get('access','published_walking'),'radius':panel['radius'],'threshold_c':threshold,'dates':len(dates),
             'parks':raw.shape[2],'origins':panel.get('original_origins',raw.shape[1]),'reachability_patterns':raw.shape[1],'redundant_origin_fraction':float(redundancy@weights),
             'observed_available':float(actual@weights),'independent_prediction':float(independence@weights),'optimism':float((independence-actual)@weights),
             'marginal_identification_lower':float(low@weights),'marginal_identification_upper':float(high@weights),'dependence_impact_bound':float(bound@weights),
             'mean_best_cooling_c':float((np.maximum(raw,0).max(axis=2)@weights).mean())}
        curve=active.any(axis=2)@weights
        mass=float(redundancy@weights)
        row['optimism_conditional_on_multiple_reachable']=float(((independence-actual)*redundancy)@weights/mass) if mass>0 else np.nan
        rng=np.random.default_rng(SEED)
        draw=rng.integers(0,len(dates),(2000,len(dates)))
        # Conditional date bootstrap: not a climate return-period confidence interval.
        delta=[]
        for start in range(0,len(draw),100):
            part=draw[start:start+100]
            frequency=np.stack([np.bincount(index,minlength=len(dates))/len(dates) for index in part])
            prob=np.tensordot(frequency,active.astype(float),axes=(1,0))
            predicted=(1-np.prod(1-prob,axis=2))@weights
            delta.extend(predicted-frequency@curve)
        row['conditional_boot_lo'],row['conditional_boot_hi']=np.quantile(delta,[.025,.975])
        if panel.get('hot') is not None and panel['hot'].any():
            row['hot_dates']=int(panel['hot'].sum());row['hot_observed_available']=float(curve[panel['hot']].mean())
        rows.append(row)
    return rows


def portfolio_replays(panel,full_grid=False):
    raw=panel['raw']; dates=panel['dates']; weights=panel['weights']; reachable=panel['reachable']
    n=raw.shape[2]
    if panel['name']=='published_tianjin':
        splits=[('published_forward_2025',dates.year<=2024,dates.year==2025)]
    else:
        splits=[('fixed_test_2026',dates.year<=2024,dates.year==2026),('validation_2025',dates.year<=2024,dates.year==2025)]
    splits.extend((f'exploratory_leave_{year}',dates.year!=year,dates.year==year) for year in np.unique(dates.year))
    rows=[];daily=[];selected=[]
    fractions=[.1,.25,.5] if full_grid else [.25]
    thresholds=[.5,1,2] if full_grid else [1]
    positive=np.maximum(raw,0)
    for split,train,test in splits:
        if train.sum()<2 or test.sum()==0:
            continue
        for threshold in thresholds:
            active=((raw>=threshold)&reachable[None,:,:]).astype(float)
            for fraction in fractions:
                k=max(1,math.ceil(n*fraction))
                for method in ['static','mean','independent','joint','joint_continuous']:
                    utility=positive if method in ['mean','joint_continuous'] else active
                    mode='joint' if method=='joint_continuous' else method
                    chosen=greedy(utility[train],k,mode,reachable,weights)
                    coverage=evaluate(active[test],chosen)@weights
                    continuous=evaluate(positive[test],chosen)@weights
                    train_coverage=evaluate(active[train],chosen)@weights
                    rng=np.random.default_rng(SEED)
                    draw=rng.integers(0,test.sum(),(2000,test.sum()))
                    lo,hi=np.quantile(coverage[draw].mean(axis=1),[.025,.975]) if test.sum()>1 else (np.nan,np.nan)
                    common={'dataset':panel['name'],'specification':panel.get('specification','published_500m'),'access':panel.get('access','published_walking'),'radius':panel['radius'],'split':split,'threshold_c':threshold,'budget_fraction':fraction,'budget_count':k,'method':method,'train_dates':int(train.sum()),'test_dates':int(test.sum())}
                    rows.append({**common,'train_coverage':float(train_coverage.mean()),'test_coverage':float(coverage.mean()),'test_coverage_q25':float(np.quantile(coverage,.25)),
                                 'test_best_cooling_c':float(continuous.mean()),'conditional_boot_lo':float(lo),'conditional_boot_hi':float(hi)})
                    selected.extend({**common,'park_id':panel['park_ids'][j],'rank':r+1} for r,j in enumerate(chosen))
                    daily.extend({**common,'date':str(date.date()),'coverage':float(a),'best_cooling_c':float(b)} for date,a,b in zip(dates[test],coverage,continuous))
    return rows,daily,selected


def main():
    started=time.monotonic()
    reference_only='--reference-only' in sys.argv
    panels=reproduce_reference()
    audits=[]
    if not reference_only:
        for city in CONFIG['cities']:
            try:
                pp,audit=load_city(city);panels.extend(pp);audits.append(audit)
            except Exception as exc:
                audits.append({'city':city['id'],'status':'error','error':str(exc)})
        pd.DataFrame(audits).to_csv(ROOT/'results/thermal_sample_audit.csv',index=False)
    diagnostic_rows=[];replays=[];daily=[];selected=[]
    for i,panel in enumerate(panels):
        diagnostic_rows.extend(diagnostic(panel))
        full_grid=panel['radius'] in [15,1250] and panel.get('specification','pci_500_q0')=='pci_500_q0' and panel.get('access','geometry_population')=='geometry_population'
        rows,dd,ss=portfolio_replays(panel,full_grid)
        replays.extend(rows);daily.extend(dd);selected.extend(ss)
        print('Analyzed',i+1,'/',len(panels),panel['name'],panel.get('specification','published'),panel['radius'],'dates',len(panel['dates']),flush=True)
    prefix='reference_' if reference_only else ''
    for name,records in [('joint_diagnostics',diagnostic_rows),('portfolio_replays',replays),('portfolio_daily',daily),('selected_portfolios',selected)]:
        pd.DataFrame(records).to_csv(ROOT/'results'/f'{prefix}{name}.csv',index=False)
    print('Saved',len(replays),'portfolio comparisons;',len(diagnostic_rows),'diagnostics',flush=True)
    (ROOT/'logs'/f'{prefix}analysis_resources.json').write_text(json.dumps({'wall_seconds':time.monotonic()-started,'peak_working_set_bytes':psutil.Process().memory_info().peak_wset,
        'portfolio_rows':len(replays),'diagnostic_rows':len(diagnostic_rows),'python':sys.version,'numpy':np.__version__,'pandas':pd.__version__},indent=2))


if __name__=='__main__':
    main()
