"""Fetch only fixed, public sources; preserve bytes and request provenance."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import requests

ROOT = Path(__file__).resolve().parents[1]
(ROOT / 'logs').mkdir(parents=True, exist_ok=True)
(ROOT / 'work').mkdir(parents=True, exist_ok=True)

RAW = ROOT / 'data/raw'


def fetch(item):
    name, url, params = item
    out = RAW / name
    if out.exists():
        return {'file': name, 'cached': True, 'sha256': hashlib.sha256(out.read_bytes()).hexdigest()}
    r = requests.get(url, params=params, timeout=90)
    record = {'file': name, 'url': r.url, 'status': r.status_code, 'bytes': len(r.content),
              'time_utc': datetime.now(timezone.utc).isoformat()}
    if r.ok:
        out.write_bytes(r.content)
        record['sha256'] = hashlib.sha256(r.content).hexdigest()
    return record


if __name__ == '__main__':
    items = [
        ('london2025.csv', 'https://data.london.gov.uk/download/2z19p/78q/CoolSpaceSites_2025.csv', None),
        ('london2025.json', 'https://data.london.gov.uk/download/2z19p/blw/CoolSpaceSites_2025.json', None),
        ('london_terms.html', 'https://data.london.gov.uk/terms-and-conditions', None),
        ('boroughs_metadata.html', 'https://data.london.gov.uk/dataset/london-boroughs-e55pw', None),
        ('worldpop_gbr_2025_1km.tif', 'https://data.worldpop.org/GIS/Population/Global_2015_2030/R2025A/2025/GBR/v1/1km_ua/constrained/gbr_pop_2025_CN_1km_R2025A_UA_v1.tif', None),
        ('london_boroughs.gpkg', 'https://data.london.gov.uk/download/e55pw/9502cdec-5df0-46e3-8aa1-2b5c5233a31f/London_Boroughs.gpkg', None),
        ('heat_ready_london_annex_2026.pdf', 'https://www.london.gov.uk/media/114579/download', None),
        ('imd2025_v2.csv', 'https://assets.publishing.service.gov.uk/media/691ded56d140bbbaa59a2a7d/File_7_IoD2025_All_Ranks_Scores_Deciles_Population_Denominators.csv', None),
        ('ons_lsoa_2025_broad_age.xlsx', 'https://www.ons.gov.uk/file?uri=/peoplepopulationandcommunity/populationandmigration/populationestimates/datasets/lowersuperoutputareamidyearpopulationestimatesnationalstatistics/mid2025includingrevisedmid2022tomid2024dec2026/sapelsoabroadage202222025.xlsx', None),
        ('pwc_public_item.json', 'https://www.arcgis.com/sharing/rest/content/items/ce789f97d0194b39a284d48ef1293b11', {'f': 'pjson'}),
        ('pwc_public_layer.json', 'https://services-eu1.arcgis.com/6BsumkdKnml1ntNV/arcgis/rest/services/2021_LSOA_Population_Weighted_Centroid/FeatureServer/0', {'f': 'pjson'}),
    ]
    for year in [2024, 2025, 2026]:
        params = dict(latitude=51.5074, longitude=-.1278, start_date=f'{year}-06-01',
                      end_date=f'{year}-09-30', hourly='temperature_2m', models='era5_land', timezone='Europe/London')
        items.append((f'london_weather_{year}.json', 'https://archive-api.open-meteo.com/v1/archive', params))
    with ThreadPoolExecutor(max_workers=3) as pool:
        records = list(pool.map(fetch, items))
    (ROOT / 'logs/fetch_log.json').write_text(json.dumps(records, indent=2), encoding='utf-8')
    for record in records:
        print(record, flush=True)
    assert all(r.get('status', 200) == 200 for r in records), 'Inspect failed public sources; do not replace with invented data.'
