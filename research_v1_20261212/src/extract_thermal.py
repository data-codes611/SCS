"""Reconstruct park/reference LST contrasts from public Landsat COG windows."""
import concurrent.futures
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import requests
import shapely
from shapely.geometry import shape
from rasterio.features import rasterize
from rasterio.warp import transform_bounds
from rasterio.windows import Window, from_bounds, transform as window_transform
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT = Path(__file__).resolve().parents[1]
(ROOT / 'logs').mkdir(parents=True, exist_ok=True)
(ROOT / 'work').mkdir(parents=True, exist_ok=True)

CONFIG = json.loads((ROOT/'protocol/protocol_v1.json').read_text())
for key in ['TMP', 'TEMP', 'CPL_TMPDIR']:
    os.environ[key] = str(ROOT/'work')
os.environ['GDAL_DISABLE_READDIR_ON_OPEN'] = 'EMPTY_DIR'
os.environ['CPL_VSIL_CURL_ALLOWED_EXTENSIONS'] = '.tif'
os.environ['GDAL_HTTP_TIMEOUT'] = '35'
os.environ['GDAL_HTTP_MAX_RETRY'] = '2'
os.environ['GDAL_HTTP_RETRY_DELAY'] = '1'
(ROOT/'data/derived/zonal_v2').mkdir(exist_ok=True)


def session():
    s = requests.Session()
    s.mount('https://', HTTPAdapter(max_retries=Retry(total=3, backoff_factor=.5, status_forcelist=[429,500,502,503,504])))
    return s


def catalogue(city, parks, s):
    path = ROOT/'data/raw'/f'{city["id"]}_landsat_catalog.json'
    if path.exists():
        return json.loads(path.read_text())
    bounds = parks.total_bounds.tolist()
    query = {'collections': ['landsat-c2-l2'], 'bbox': bounds,
             'datetime': '2022-06-01T00:00:00Z/2026-08-31T23:59:59Z', 'limit': 1000,
             'query': {'platform': {'in': CONFIG['platforms']}, 'eo:cloud_cover': {'lte': CONFIG['scene_cloud_max']}}}
    response = s.post('https://planetarycomputer.microsoft.com/api/stac/v1/search', json=query, timeout=45)
    response.raise_for_status()
    result = response.json()
    features = result.get('features', [])
    while next((x for x in result.get('links', []) if x['rel'] == 'next'), None):
        link = next(x for x in result['links'] if x['rel'] == 'next')
        response = s.request(link.get('method','GET'), link['href'], json=link.get('body'), timeout=45)
        response.raise_for_status(); result = response.json(); features.extend(result['features'])
    features = [f for f in features if int(f['properties']['datetime'][5:7]) in CONFIG['months'] and f['properties'].get('landsat:correction') == 'L2SP']
    points = parks.geometry.representative_point()
    scores = {}
    for f in features:
        p = f['properties']; key = (p['landsat:wrs_path'],p['landsat:wrs_row'])
        covered = sum(shape(f['geometry']).covers(point) for point in points)
        scores.setdefault(key, []).append(covered)
    assert scores, 'No matching L2SP scenes in catalogue'
    primary = max(scores, key=lambda key: (np.median(scores[key]), len(scores[key]), key))
    selected = [f for f in features if (f['properties']['landsat:wrs_path'],f['properties']['landsat:wrs_row']) == primary]
    # Same-date duplicates can be processing versions; keep the most recent metadata update.
    dedup = {}
    for f in selected:
        date = f['properties']['datetime'][:10]
        if date not in dedup or f['properties'].get('updated','') > dedup[date]['properties'].get('updated',''):
            dedup[date] = f
    data = {'query': query, 'primary_wrs': list(primary), 'tile_scores': {str(k): {'median_park_coverage':float(np.median(v)), 'scenes':len(v)} for k,v in scores.items()},
            'features': sorted(dedup.values(), key=lambda f: f['properties']['datetime'])}
    path.write_text(json.dumps(data),encoding='utf-8')
    print(city['id'],'catalogue',len(data['features']),'primary',primary,'coverage',scores[primary][0],flush=True)
    return data


def grid_masks(parks, all_parks, crs, affine, shape):
    projected = parks.to_crs(crs)
    all_projected = all_parks.to_crs(crs)
    all_mask = rasterize([(g,1) for g in all_projected.geometry if not g.is_empty], out_shape=shape, transform=affine, fill=0, dtype='uint8').astype(bool)
    zones = []
    for row in projected.itertuples():
        park = rasterize([(row.geometry,1)], out_shape=shape, transform=affine, fill=0, dtype='uint8').astype(bool)
        core = row.geometry.buffer(-60)
        core_mask = rasterize([(core,1)], out_shape=shape, transform=affine, fill=0, dtype='uint8').astype(bool) if not core.is_empty else np.zeros(shape,bool)
        rings = {}
        for radius in CONFIG['thermal']['reference_distances_m']:
            ring = row.geometry.buffer(radius).difference(row.geometry)
            mask = rasterize([(ring,1)], out_shape=shape, transform=affine, fill=0, dtype='uint8').astype(bool) & ~all_mask
            rings[radius] = np.flatnonzero(mask)
        zones.append({'park_id': int(row.park_id), 'name': row.name, 'area_ha':row.area_ha, 'park':np.flatnonzero(park), 'core':np.flatnonzero(core_mask), 'rings':rings})
    return zones


def extract_scene(city, item, parks, all_parks, s, token):
    output = ROOT/'data/derived/zonal_v2'/f'{city["id"]}_{item["id"]}.csv'
    if output.exists():
        old = pd.read_csv(output)
        if len(old) == len(parks) and 'pci_500_q0' in old and old.park_id.nunique() == len(parks):
            return {'city':city['id'],'scene':item['id'],'status':'cached','valid_parks':int(old.pci_500_q0.notna().sum())}
    assets = item['assets']
    def href(key):
        return assets[key]['href']+'?'+token
    bbox = parks.total_bounds
    with rasterio.Env(GDAL_CACHEMAX=96):
        with rasterio.open(href('lwir11')) as dataset:
            crs = dataset.crs
            projected = parks.to_crs(crs)
            x0,y0,x1,y1 = projected.total_bounds
            full = from_bounds(x0-750,y0-750,x1+750,y1+750,dataset.transform).round_offsets().round_lengths()
            window = full.intersection(Window(0,0,dataset.width,dataset.height))
            affine = window_transform(window,dataset.transform)
            raw = dataset.read(1,window=window)
        if (raw>0).sum() < 9:
            return {'city':city['id'],'scene':item['id'],'status':'no_thermal_pixels','valid_parks':0}
        def read(key):
            with rasterio.Env(GDAL_CACHEMAX=64):
                with rasterio.open(href(key)) as dataset:
                    data = dataset.read(1,window=window)
                    assert data.shape == raw.shape and dataset.crs == crs
                    return key,data
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            bands = dict(pool.map(read,['qa_pixel','qa_radsat','qa','cdist']))
    qa = bands['qa_pixel'].ravel()
    common = (raw.ravel()>0) & ((qa & sum(1<<b for b in CONFIG['thermal']['qa_pixel_excluded_bits']))==0) & (bands['qa_radsat'].ravel()==0)
    temperature = raw.ravel().astype(float)*.00341802+149.-273.15
    uncertainty = bands['qa'].ravel().astype(float)*.01
    water = (qa & (1<<CONFIG['thermal']['water_bit'])) != 0
    far_cloud = bands['cdist'].ravel().astype(float)*.01 >= 1
    zones = grid_masks(parks,all_parks,crs,affine,raw.shape)
    records = []
    for zone in zones:
        row = {'city':city['id'],'scene':item['id'],'date':item['properties']['datetime'][:10], 'acquisition_utc':item['properties']['datetime'],
               'platform':item['properties']['platform'],'park_id':zone['park_id'],'park_name':zone['name'],'area_ha':zone['area_ha'], 'park_pixels':len(zone['park'])}
        for cutoff in [0,2,3,4]:
            valid = common if cutoff==0 else common & (uncertainty<=cutoff)
            index = zone['park']; good = index[valid[index]]
            fraction = len(good)/len(index) if len(index) else 0
            acceptable = fraction>=.8 and len(good)>=9
            park_t = float(np.mean(temperature[good])) if acceptable else np.nan
            row[f'park_valid_q{cutoff}'] = fraction
            row[f'park_lst_q{cutoff}'] = park_t
            if cutoff==0:
                row['park_stqa_mean_k']=float(uncertainty[good].mean()) if len(good) else np.nan
            for radius,index in zone['rings'].items():
                nonwater = index[~water[index]]
                good = nonwater[valid[nonwater]]
                fraction = len(good)/len(nonwater) if len(nonwater) else 0
                ref_t = float(np.mean(temperature[good])) if fraction>=.8 and len(good)>=9 else np.nan
                row[f'ref_valid_{radius}_q{cutoff}'] = fraction
                row[f'ref_lst_{radius}_q{cutoff}'] = ref_t
                row[f'pci_{radius}_q{cutoff}'] = ref_t-park_t
                if cutoff==0:
                    row[f'ref_stqa_mean_{radius}_k']=float(uncertainty[good].mean()) if len(good) else np.nan
                if cutoff in [0,3]:
                    suffix='_q0' if cutoff==0 else ''
                    inside = zone['park']; land = inside[valid[inside] & ~water[inside]]
                    row[f'pci_land_{radius}{suffix}'] = ref_t-float(temperature[land].mean()) if len(land)>=9 and len(land)>=.5*len(inside) else np.nan
                    core = zone['core']; inner = core[valid[core]]
                    row[f'pci_core_{radius}{suffix}'] = ref_t-float(temperature[inner].mean()) if len(core)>0 and len(inner)>=9 and len(inner)>=.8*len(core) else np.nan
                    park_far = inside[valid[inside] & far_cloud[inside]]
                    ref_far = nonwater[valid[nonwater] & far_cloud[nonwater]]
                    row[f'pci_farcloud_{radius}{suffix}'] = float(temperature[ref_far].mean()-temperature[park_far].mean()) if len(park_far)>=9 and len(ref_far)>=9 and len(park_far)>=.8*len(inside) and len(ref_far)>=.8*len(nonwater) else np.nan
        records.append(row)
    frame = pd.DataFrame(records)
    assert len(frame)==len(parks) and not frame.park_id.duplicated().any()
    original=ROOT/'data/derived/zonal'/f'{city["id"]}_{item["id"]}.csv'
    if original.exists():
        previous=pd.read_csv(original).sort_values('park_id')
        current=frame.sort_values('park_id')
        for column in ['pci_300_q3','pci_500_q3','pci_700_q3','park_valid_q3']:
            assert np.allclose(previous[column],current[column],atol=1e-8,equal_nan=True), column
    frame.to_csv(output,index=False)
    return {'city':city['id'],'scene':item['id'],'status':'processed','valid_parks':int(frame.pci_500_q0.notna().sum()),'v1_q3_valid_parks':int(frame.pci_500_q3.notna().sum()),'window_pixels':int(raw.size)}


def process_city(city):
    s = session()
    parks = gpd.read_file(ROOT/'data/derived'/f'{city["id"]}_parks.geojson')
    all_parks = gpd.read_parquet(ROOT/'data/derived'/f'{city["id"]}_all_parks.parquet')
    index = catalogue(city,parks,s)
    weather_path = ROOT/'data/raw'/f'{city["id"]}_weather_era5land.json'
    if not weather_path.exists():
        params = {'latitude':city['lat'],'longitude':city['lon'],'start_date':'2022-01-01','end_date':'2026-11-30',
                  'daily':'temperature_2m_max,temperature_2m_min,precipitation_sum','models':'era5_land','timezone':'Asia/Shanghai'}
        response = s.get('https://archive-api.open-meteo.com/v1/archive',params=params,timeout=45)
        response.raise_for_status();data=response.json()
        assert 'daily' in data and not data.get('error')
        weather_path.write_text(json.dumps({'query':params,**data}))
    token_time, token = 0, ''
    logs = []
    for number,item in enumerate(index['features']):
        start = time.monotonic()
        try:
            if time.monotonic()-token_time>1800:
                response=s.get('https://planetarycomputer.microsoft.com/api/sas/v1/token/landsateuwest/landsat-c2',timeout=30)
                response.raise_for_status();token=response.json()['token'];token_time=time.monotonic()
            result=extract_scene(city,item,parks,all_parks,s,token)
        except Exception as exc:
            result={'city':city['id'],'scene':item['id'],'status':'error','error':str(exc)}
        result['seconds']=round(time.monotonic()-start,2)
        logs.append(result)
        print(f'{city["id"]} {number+1}/{len(index["features"])} '+json.dumps(result),flush=True)
        (ROOT/'logs'/f'{city["id"]}_extraction.json').write_text(json.dumps(logs,indent=2))
    return city['id'],len(logs)


if __name__=='__main__':
    wanted=set(sys.argv[1:])
    cities=[c for c in CONFIG['cities'] if not wanted or c['id'] in wanted]
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        for result in pool.map(process_city,cities):
            print('CITY FINISHED',result,flush=True)
