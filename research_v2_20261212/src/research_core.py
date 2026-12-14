"""Exact finite-sample objectives; surface-temperature contrasts are planning proxies."""
import itertools
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
(ROOT / 'logs').mkdir(parents=True, exist_ok=True)
(ROOT / 'work').mkdir(parents=True, exist_ok=True)
(ROOT / 'figures').mkdir(parents=True, exist_ok=True)

for key in ['TMP','TEMP','CPL_TMPDIR']:os.environ[key]=str(ROOT/'work')
V1=ROOT.parent/'research_v1_20261212'
sys.path.insert(0,str(V1/'src'))
from analyze_replay import compact_reachability

CONFIG=json.loads((V1/'protocol/protocol_v1.json').read_text())
CITIES=CONFIG['cities']+[json.loads((V1/'protocol/dense_frame_city.json').read_text())]


def load(city):
    name=city['id'];files=sorted((V1/'data/derived/zonal_v2').glob(f'{name}_*.csv'))
    frame=pd.concat([pd.read_csv(p) for p in files],ignore_index=True)
    cat=json.loads((V1/'data/raw'/f'{name}_landsat_catalog.json').read_text())
    dates=pd.DatetimeIndex([f['properties']['datetime'][:10] for f in cat['features']])
    distance=np.load(V1/'data/derived'/f'{name}_geometry_distance.npz')
    ids=distance['park_ids'];population=distance['population_estimate'];weights=population/population.sum()
    reach,weights=compact_reachability(distance['distance_m']<=1250,weights)
    fields=['pci_500_q0','pci_300_q0','pci_700_q0','pci_500_q3','pci_land_500_q0','pci_core_500_q0','pci_farcloud_500_q0']
    matrices={field:frame.pivot(index='date',columns='park_id',values=field).reindex(index=dates.strftime('%Y-%m-%d'),columns=ids).to_numpy() for field in fields}
    weather=json.loads((V1/'data/raw'/f'{name}_weather_era5land.json').read_text())
    daily=pd.DataFrame(weather['daily']).set_index('time')
    hot=daily.loc[dates.strftime('%Y-%m-%d'),'temperature_2m_max'].to_numpy()>=35
    assert np.isclose(weights.sum(),1) and len(ids)==20
    return {'city':city,'dates':dates,'ids':ids,'reach':reach,'weights':weights,'matrix':matrices['pci_500_q0'],'fields':matrices,'hot':hot}


def lower_tail(values,q=.25):
    """Mean of the lowest q mass, including the fractional boundary observation."""
    a=np.sort(np.asarray(values),axis=0);n=len(a);mass=n*q;k=int(np.floor(mass));fraction=mass-k
    assert n>0 and 0<q<=1
    total=a[:k].sum(axis=0)
    if fraction>1e-12:total=total+fraction*a[k]
    return total/mass


def independent_expected_max(y,reach,weights):
    y=np.asarray(y,dtype=float)
    assert y.ndim==2 and y.shape[1]==reach.shape[1] and np.isfinite(y).all() and (y>=0).all()
    levels=np.unique(np.r_[0,y.ravel()]);width=np.diff(levels)
    if len(width)==0:return 0.
    cdf=(y[None,:,:]<=levels[:-1,None,None]).mean(axis=1)
    distribution=np.prod(np.where(reach[None,:,:],cdf[:,None,:],1),axis=2)
    return float(width@(1-distribution)@weights)


def joint_curves(y,reach,weights,combos):
    """Date-by-combination service; identical reachable subsets are evaluated once."""
    y=np.asarray(y,dtype=float);n=y.shape[1]
    combo_masks=np.sum(np.left_shift(np.int64(1),combos),axis=1)
    curves=np.zeros((len(y),len(combos)));cache={0:np.zeros(len(y))}
    for r,w in zip(reach,weights):
        mask=int(np.sum(np.left_shift(np.int64(1),np.flatnonzero(r))))
        local,inverse=np.unique(combo_masks&mask,return_inverse=True)
        for m in local:
            if int(m) not in cache:
                subset=[j for j in range(n) if int(m)&(1<<j)]
                cache[int(m)]=y[:,subset].max(axis=1)
        curves+=w*np.column_stack([cache[int(m)] for m in local])[:,inverse]
    return curves


def enumerate_objectives(y,reach,weights,k=5):
    y=np.asarray(y,dtype=float);n=y.shape[1]
    assert np.isfinite(y).all() and (y>=0).all()
    combos=np.array(list(itertools.combinations(range(n),k)))
    combo_masks=np.sum(np.left_shift(np.int64(1),combos),axis=1)
    levels=np.unique(np.r_[0,y.ravel()]);width=np.diff(levels)
    cdf=(y[None,:,:]<=levels[:-1,None,None]).mean(axis=1)
    means=y.mean(axis=0)
    curves=np.zeros((len(y),len(combos)));independent=np.zeros(len(combos));mean=np.zeros(len(combos));static=np.zeros(len(combos))
    bounds={key:np.zeros(len(combos)) for key in ['lower','upper','impact_envelope']}
    cache={0:(np.zeros(len(y)),0.,0.,0.,0.,0.)}
    for r,w in zip(reach,weights):
        mask=int(np.sum(np.left_shift(np.int64(1),np.flatnonzero(r))))
        local,inverse=np.unique(combo_masks&mask,return_inverse=True)
        for m in local:
            m=int(m)
            if m not in cache:
                subset=[j for j in range(n) if m&(1<<j)]
                p=1-cdf[:,subset];a=1-cdf[:,subset].prod(axis=1);low=p.max(axis=1);high=np.minimum(1,p.sum(axis=1))
                cache[m]=(y[:,subset].max(axis=1),float(width@a),float(means[subset].max()),float(width@low),float(width@high),float(width@np.maximum(a-low,high-a)))
        curves+=w*np.column_stack([cache[int(m)][0] for m in local])[:,inverse]
        independent+=w*np.array([cache[int(m)][1] for m in local])[inverse]
        mean+=w*np.array([cache[int(m)][2] for m in local])[inverse]
        static+=w*(local!=0)[inverse]
        for j,key in enumerate(bounds):bounds[key]+=w*np.array([cache[int(m)][3+j] for m in local])[inverse]
    return combos,curves,{'joint':curves.mean(axis=0),'independent':independent,'mean':mean,'static':static,'joint_lower_tail':lower_tail(curves)},len(cache),bounds


def complete_calibration(y,reach,weights):
    observed=(np.where(reach[None,:,:],y[:,None,:],0).max(axis=2)@weights).mean()
    levels=np.unique(np.r_[0,y.ravel()]);width=np.diff(levels)
    cdf=(y[None,:,:]<=levels[:-1,None,None]).mean(axis=1)
    p=(1-cdf)[:,None,:]*reach[None,:,:];a=1-np.prod(1-p,axis=2);low=p.max(axis=2);high=np.minimum(1,p.sum(axis=2))
    independent=float(width@a@weights)
    fixed=(np.where(reach,y.mean(axis=0)[None,:],0).max(axis=1)@weights)
    return {'joint_expected_best_c':float(observed),'independent_expected_best_c':independent,'best_mean_destination_c':float(fixed),
            'independent_minus_joint_c':independent-observed,'adaptive_choice_premium_c':observed-fixed,
            'marginal_lower_c':float(width@low@weights),'marginal_upper_c':float(width@high@weights),'continuous_impact_bound_c':float(width@np.maximum(a-low,high-a)@weights)}
