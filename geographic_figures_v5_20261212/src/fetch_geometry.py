"""Fetch only the official London LSOA polygons needed to display fixed results."""
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
(ROOT / 'logs').mkdir(parents=True, exist_ok=True)
(ROOT / 'work').mkdir(parents=True, exist_ok=True)

for key in ['TMP', 'TEMP']:
    os.environ[key] = str(ROOT / 'work')
import geopandas as gpd
import pandas as pd
import requests

raw = ROOT / 'data/raw'
people = pd.read_csv(ROOT.parent / 'research_v3_20261212/data/derived/lsoa2025_people.csv')
codes = sorted(people.code.unique())
item = json.loads((raw / 'lsoa_public_item.json').read_text(encoding='utf-8'))
assert item['owner'] == 'ONSGeography' and 'Open Government Licence 3.0' in item['licenseInfo']
url = item['url'] + '/2/query'


def fetch(start):
    path = raw / f'lsoa_bgc_batch_{start:04d}.geojson.gz'
    batch = codes[start:start+200]
    params = {'f': 'geojson', 'where': "CODE IN ("+','.join("'"+c+"'" for c in batch)+")",
              'outFields': 'CODE,NAME', 'outSR': 4326, 'returnGeometry': 'true'}
    if path.exists():
        content = gzip.decompress(path.read_bytes())
    else:
        response = requests.post(url, data=params, timeout=40)
        response.raise_for_status()
        content = response.content
        document = response.json()
        assert 'error' not in document, document
        path.write_bytes(gzip.compress(content, mtime=0))
    document = json.loads(content)
    assert not document.get('exceededTransferLimit')
    found = [f['properties']['CODE'] for f in document['features']]
    assert len(found) == len(batch) and set(found) == set(batch), (start, len(found))
    print(f'Boundary batch {start} verified {len(found)}', flush=True)
    return document['features'], dict(path=path.relative_to(ROOT).as_posix(), method='POST', query=params,
                                      bytes=path.stat().st_size, sha256=hashlib.sha256(path.read_bytes()).hexdigest())


with ThreadPoolExecutor(max_workers=4) as pool:
    records = list(pool.map(fetch, range(0, len(codes), 200)))
features = [f for group, record in records for f in group]
frame = gpd.GeoDataFrame.from_features(features, crs=4326).to_crs(27700)
assert len(frame) == len(codes) and frame.CODE.is_unique
assert frame.geometry.notna().all() and not frame.geometry.is_empty.any()
invalid = int((~frame.geometry.is_valid).sum())
if invalid:
    frame.geometry = frame.geometry.make_valid()
assert frame.geometry.is_valid.all() and (frame.area > 0).all()
frame = frame.rename(columns={'CODE': 'code', 'NAME': 'boundary_name'})
frame = frame.merge(people[['code', 'lad']], on='code', validate='one_to_one')
output = ROOT / 'data/derived/london_lsoa_bgc.gpkg'
if output.exists():
    output.unlink()
frame.to_file(output, driver='GPKG', index=False)
log = dict(source=url, item_id=item['id'], owner=item['owner'], license=item['licenseInfo'],
           boundary_reference_year=2021, item_release='2026-05-19', generalisation_m=20,
           use='Cartographic carrier only; no recomputation of original accessibility or population',
           features=len(frame), boroughs=frame.lad.nunique(), repaired_invalid_polygons=invalid,
           batches=[record for group, record in records])
(ROOT / 'logs/geometry_download.json').write_text(json.dumps(log, ensure_ascii=False, indent=2), encoding='utf-8')
print('Verified geometry', len(frame), 'LSOAs', frame.lad.nunique(), 'boroughs', flush=True)
