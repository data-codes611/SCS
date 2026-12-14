"""Read only relevant Overture GeoParquet row groups; keep source metadata."""
import io
import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import requests
import shapely
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT = Path(__file__).resolve().parents[1]
(ROOT / 'logs').mkdir(parents=True, exist_ok=True)

CONFIG = json.loads((ROOT / 'protocol/protocol_v1.json').read_text())
SESSION = requests.Session()
SESSION.mount('https://', HTTPAdapter(max_retries=Retry(total=3, backoff_factor=.5, status_forcelist=[429, 500, 502, 503, 504])))


class RangeFile(io.RawIOBase):
    """Seekable HTTP range interface for PyArrow; avoids broken proxy HEAD calls."""
    def __init__(self, url, size):
        self.url, self.size, self.pos, self.transferred = url, size, 0, 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = offset if whence == 0 else self.pos + offset if whence == 1 else self.size + offset
        if self.pos < 0:
            raise ValueError('Negative file offset')
        return self.pos

    def read(self, size=-1):
        stop = self.size if size < 0 else min(self.size, self.pos + size)
        if stop <= self.pos:
            return b''
        response = SESSION.get(self.url, headers={'Range': f'bytes={self.pos}-{stop-1}'}, timeout=45)
        response.raise_for_status()
        if response.status_code != 206 or len(response.content) != stop - self.pos:
            raise IOError('Server did not honor byte range; refusing full-file fallback')
        self.pos = stop
        self.transferred += len(response.content)
        return response.content


def intersects(a, b):
    return a[0] <= b[2] and a[2] >= b[0] and a[1] <= b[3] and a[3] >= b[1]


def main():
    collection = json.loads((ROOT / 'data/raw/overture_index.json').read_text())
    items = json.loads((ROOT / 'data/raw/overture_land_use_items.json').read_text())
    collected = {c['id']: [] for c in CONFIG['cities']}
    audit = []
    for item in items:
        needed = [c for c in CONFIG['cities'] if intersects(item['bbox'], c['bbox'])]
        if not needed:
            continue
        asset = item['assets']['azure']
        size = asset.get('file:size') or item['assets']['aws'].get('file:size')
        if not size:
            response = SESSION.get(asset['href'], headers={'Range': 'bytes=0-0'}, timeout=30)
            response.raise_for_status()
            size = int(response.headers['Content-Range'].split('/')[-1])
        remote = RangeFile(asset['href'], size)
        parquet = pq.ParquetFile(remote)
        paths = {parquet.schema.column(i).path: i for i in range(len(parquet.schema))}
        selected = []
        for r in range(parquet.num_row_groups):
            group = parquet.metadata.row_group(r)
            stats = {key: group.column(paths[f'bbox.{key}']).statistics for key in ['xmin', 'xmax', 'ymin', 'ymax']}
            bounds = [stats['xmin'].min, stats['ymin'].min, stats['xmax'].max, stats['ymax'].max]
            if any(intersects(bounds, c['bbox']) for c in needed):
                selected.append(r)
        print('Overture file', item['id'], 'row groups', selected, flush=True)
        for r in selected:
            table = parquet.read_row_group(r, columns=['id', 'geometry', 'names', 'subtype', 'class', 'source_tags', 'bbox'])
            data = table.to_pandas()
            park = data.subtype.eq('park') | data['class'].eq('park')
            data = data.loc[park].copy()
            if data.empty:
                continue
            data['geometry'] = shapely.from_wkb(data.geometry.to_numpy())
            data = gpd.GeoDataFrame(data, geometry='geometry', crs=4326)
            for city in needed:
                cut = data[data.intersects(shapely.box(*city['bbox']))].copy()
                if len(cut):
                    collected[city['id']].append(cut)
        audit.append({'item': item['id'], 'source': asset['href'], 'file_bytes': size, 'read_bytes': remote.transferred, 'row_groups': selected})
    summaries = []
    for city in CONFIG['cities']:
        parts = collected[city['id']]
        if not parts:
            summaries.append({'city': city['id'], 'status': 'no polygons retrieved'})
            continue
        frame = gpd.GeoDataFrame(pd.concat(parts, ignore_index=True).drop_duplicates('id'), geometry='geometry', crs=4326)
        frame.geometry = shapely.make_valid(frame.geometry.to_numpy())
        frame = frame[frame.geometry.geom_type.isin(['Polygon', 'MultiPolygon'])].copy()
        frame['name'] = frame.names.map(lambda value: value.get('primary', '') if isinstance(value, dict) else '')
        def tags(value):
            return dict(value) if isinstance(value, (list, np.ndarray)) else value if isinstance(value, dict) else {}
        tag_values = frame.source_tags.map(tags)
        public = tag_values.map(lambda x: x.get('access') not in ['no', 'private'] and x.get('fee') != 'yes')
        utm = 32600 + int((city['lon'] + 180) // 6) + 1
        area = frame.to_crs(utm).area / 10000
        frame['area_ha'] = area
        rules = CONFIG['parks']
        eligible = frame[public & area.between(rules['minimum_area_ha'], rules['maximum_area_ha'])].sort_values(['area_ha', 'id'], ascending=[False, True])
        eligible[['id','name','area_ha','geometry']].to_parquet(ROOT/'data/derived'/f'{city["id"]}_eligible_parks.parquet')
        chosen = []
        for idx, row in eligible.iterrows():
            if any(row.geometry.intersection(eligible.loc[j].geometry).area / min(row.geometry.area, eligible.loc[j].geometry.area) > .8 for j in chosen):
                continue
            chosen.append(idx)
            if len(chosen) >= rules['maximum_count_per_city']:
                break
        selected = frame.loc[chosen, ['id', 'name', 'area_ha', 'geometry']].reset_index(drop=True)
        selected['park_id'] = np.arange(len(selected))
        assert not selected.id.duplicated().any() and selected.geometry.is_valid.all()
        path = ROOT / 'data/derived' / f'{city["id"]}_parks.geojson'
        selected.to_file(path, driver='GeoJSON')
        frame[['id', 'name', 'area_ha', 'geometry']].to_parquet(ROOT / 'data/derived' / f'{city["id"]}_all_parks.parquet')
        summary = {'city': city['id'], 'mapped_parks': len(frame), 'eligible_parks': len(eligible), 'selected_parks': len(selected), 'utm': utm, 'area_ha': float(selected.area_ha.sum())}
        summaries.append(summary)
        print(summary, flush=True)
    (ROOT / 'logs/maps_fetch_audit.json').write_text(json.dumps({'collection_license': collection['license'], 'sources': audit, 'cities': summaries}, indent=2))
    pd.DataFrame(summaries).to_csv(ROOT / 'results/map_inventory.csv', index=False)


if __name__ == '__main__':
    main()
