"""Post-primary geometry-only sampling diagnostic; original six-city frame is preserved."""
import concurrent.futures
import json
import shutil
import time

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
import psutil

from analyze_replay import CONFIG,ROOT,population_origins
from extract_thermal import extract_scene,session


def prepare():
    city={**CONFIG['cities'][0],'id':'beijingdense','name':'Beijing geometry diagnostic'}
    parks=gpd.read_parquet(ROOT/'data/derived/beijing_eligible_parks.parquet').sort_values(['area_ha','id'],ascending=[False,True]).reset_index(drop=True)
    # Same duplicate rule as original geometry frame, before inspecting any new thermal outcome.
    keep=[]
    for j,p in enumerate(parks.geometry):
        if not any(p.intersection(parks.geometry.iloc[k]).area/min(p.area,parks.geometry.iloc[k].area)>.8 for k in keep):keep.append(j)
    parks=parks.iloc[keep].reset_index(drop=True)
    origins=population_origins(city,32650);w=origins.population_estimate.to_numpy(copy=True);w/=w.sum()
    reach=shapely.distance(origins.geometry.to_numpy()[:,None],parks.to_crs(32650).geometry.to_numpy()[None,:])<=1250
    count=np.zeros(len(origins),int);chosen=[]
    for _ in range(40):
        gains=(np.minimum(2,count[:,None]+reach)-np.minimum(2,count)[:,None]).T@w
        gains[chosen]=-np.inf;j=int(np.argmax(gains));chosen.append(j);count+=reach[:,j]
    selected=parks.iloc[chosen].copy().reset_index(drop=True);selected['park_id']=np.arange(40)
    selected.to_file(ROOT/'data/derived/beijingdense_parks.geojson',driver='GeoJSON')
    for suffix in ['all_parks.parquet']:
        shutil.copyfile(ROOT/'data/derived'/f'beijing_{suffix}',ROOT/'data/derived'/f'beijingdense_{suffix}')
    for suffix in ['landsat_catalog.json','weather_era5land.json']:
        shutil.copyfile(ROOT/'data/raw'/f'beijing_{suffix}',ROOT/'data/raw'/f'beijingdense_{suffix}')
    original=gpd.read_file(ROOT/'data/derived/beijing_parks.geojson')
    audit={'status':'post-primary exploratory design diagnostic; not a replacement or independent confirmatory test',
           'rule':'40 geometry-only greedy choices maximise population-weighted min(2, reachable_count) at1250m; no thermal values used',
           'eligible_after_duplicate_rule':len(parks),'selected_count':len(selected),'shared_source_ids_with_original40':len(set(selected.id)&set(original.id)),
           'population_any_reachable':float((count>=1)@w),'population_multiple_reachable':float((count>=2)@w),
           'geometry_source':'same Overture2026-11-18 open access-tag filter as primary','same_wrs_catalogue_as_original':True}
    (ROOT/'logs/dense_frame_design.json').write_text(json.dumps(audit,indent=2))
    (ROOT/'protocol/dense_frame_city.json').write_text(json.dumps(city,indent=2))
    return city,selected,audit


def main():
    started=time.monotonic();city,parks,audit=prepare();print(json.dumps(audit,indent=2),flush=True)
    allparks=gpd.read_parquet(ROOT/'data/derived/beijing_all_parks.parquet')
    catalog=json.loads((ROOT/'data/raw/beijing_landsat_catalog.json').read_text())
    s=session();response=s.get('https://planetarycomputer.microsoft.com/api/sas/v1/token/landsateuwest/landsat-c2',timeout=30);response.raise_for_status();token=response.json()['token']
    def one(item):
        try:return extract_scene(city,item,parks,allparks,session(),token)
        except Exception as exc:return {'city':city['id'],'scene':item['id'],'status':'error','error':str(exc)}
    logs=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        for result in pool.map(one,catalog['features']):
            logs.append(result);print('DENSE',len(logs),result,flush=True)
            (ROOT/'logs/beijingdense_extraction.json').write_text(json.dumps(logs,indent=2))
    (ROOT/'logs/dense_extraction_resources.json').write_text(json.dumps({'wall_seconds':time.monotonic()-started,'peak_working_set_bytes':psutil.Process().memory_info().peak_wset},indent=2))


if __name__=='__main__':main()
