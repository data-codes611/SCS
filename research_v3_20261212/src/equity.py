"""Exploratory social distribution using official2025 residents and2026 public centroids."""
import hashlib
import json
import time
from pathlib import Path
import openpyxl
import geopandas as gpd
import numpy as np
import pandas as pd
import requests
from scipy.spatial.distance import cdist
from analyze import heat_weights, coverage, grouped_problem, value
from prepare import ROOT, RAW, DER, SLOTS

RES = ROOT / 'results'


def prepare_people():
    book = openpyxl.load_workbook(RAW / 'ons_lsoa_2025_broad_age.xlsx', read_only=True, data_only=True)
    rows = []
    for r in book['Mid-2025 LSOA 2021'].iter_rows(min_row=5, values_only=True):
        if isinstance(r[0], str) and r[0].startswith('E09'):
            assert sum(r[6:16]) == r[5]
            rows.append(dict(lad=r[0], borough=r[2], code=r[3], name=r[4], population=r[5], older65=r[10]+r[15]))
    people = pd.DataFrame(rows)
    assert len(people) == 4994 and people.code.is_unique, len(people)
    imd = pd.read_csv(RAW / 'imd2025_v2.csv')
    imd = imd.iloc[:, [0, 3, 6]].copy()
    imd.columns = ['code', 'imd_borough', 'imd_decile']
    people = people.merge(imd, on='code', how='left', validate='one_to_one')
    assert people.imd_decile.notna().all()
    people['deprived20'] = people.population * people.imd_decile.le(2)
    boundaries = gpd.read_file(RAW / 'london_boroughs.gpkg').to_crs(27700)
    west, south, east, north = boundaries.total_bounds
    url = 'https://services-eu1.arcgis.com/6BsumkdKnml1ntNV/arcgis/rest/services/2021_LSOA_Population_Weighted_Centroid/FeatureServer/0/query'
    envelope = json.dumps(dict(xmin=west-1000, ymin=south-1000, xmax=east+1000, ymax=north+1000,
                               spatialReference={'wkid': 27700}))
    points, logs = [], []
    for offset in range(0, 12000, 1000):
        path = RAW / f'pwc_london_envelope_{offset:04d}.json'
        if not path.exists():
            response = requests.get(url, params=dict(where='1=1', geometry=envelope, geometryType='esriGeometryEnvelope',
                inSR=27700, outSR=27700, spatialRel='esriSpatialRelIntersects', outFields='CODE', f='json',
                returnGeometry='true', orderByFields='OBJECTID', resultOffset=offset, resultRecordCount=1000), timeout=45)
            response.raise_for_status()
            body = response.json()
            assert 'error' not in body, body
            path.write_bytes(response.content)
            logs.append(dict(file=path.name, url=response.url, bytes=len(response.content),
                             sha256=hashlib.sha256(response.content).hexdigest()))
        body = json.loads(path.read_text())
        points.extend(dict(code=f['attributes']['CODE'], x=f['geometry']['x'], y=f['geometry']['y']) for f in body['features'])
        if not body.get('exceededTransferLimit', False):
            break
    else:
        raise AssertionError('Centroid query unexpectedly exceeded the fixed London envelope limit')
    points = pd.DataFrame(points)
    assert points.code.is_unique
    people = people.merge(points, on='code', how='left', validate='one_to_one')
    assert people.x.notna().all(), people.loc[people.x.isna(), 'code'].tolist()
    people.to_csv(DER / 'lsoa2025_people.csv', index=False)
    (ROOT / 'logs/equity_centroid_download_log.json').write_text(json.dumps(logs, indent=2))
    return people


def greedy(mask, weights, count):
    # Reuse the same standard set-cover choice, without labelling this extension exact-optimal.
    selected, covered = [], np.zeros(len(mask), bool)
    for _ in range(min(count, mask.shape[1])):
        scores = weights[~covered] @ mask[~covered] if (~covered).any() else np.zeros(mask.shape[1])
        scores[selected] = -np.inf
        j = int(np.argmax(scores))
        selected.append(j)
        covered |= mask[:, j]
    return np.array(selected, int)


def main():
    people = prepare_people()
    venues = pd.read_csv(DER / 'venues.csv')
    schedule = np.load(DER / 'schedules.npz')
    lo, hi, ext = schedule['lower'], schedule['upper'], schedule['extension']
    reach = cdist(people[['x', 'y']], venues[['x', 'y']]) <= 1000
    static = reach.any(axis=1)
    weather = pd.read_csv(DER / 'weather_hourly.csv')
    train, _ = heat_weights(weather, 28, [2024, 2025])
    training = np.tile(train.sum(axis=0), (7, 1))
    test, _ = heat_weights(weather, 28, [2026])
    baselo = np.stack([coverage(reach, lo[:, day]) for day in range(7)])
    basehi = np.stack([coverage(reach, hi[:, day]) for day in range(7)])
    group_weights = {label: people[col].to_numpy(dtype=float) for label, col in
                     [('all_residents', 'population'), ('older65', 'older65'), ('deprived20_areas', 'deprived20')]}
    audit, actions, replay = [], [], []
    for label, weight in group_weights.items():
        for within, select in [('all_london', np.ones(len(people), bool)), ('reachable', static),
                               ('listed_boroughs', people.borough.isin(venues.cs_borough.unique()).to_numpy())]:
            population = weight * select
            denom = population.sum() * test.sum()
            low = float(np.einsum('dns,n,ds->', baselo, population, test))
            high = float(np.einsum('dns,n,ds->', basehi, population, test))
            audit.append(dict(group=label, denominator=within, population=float(population.sum()),
                static_coverage_fraction=float(population[static].sum()/population.sum()), heat_hours=float(test.sum()),
                coverage_lower=low/denom, coverage_upper=high/denom))
    for target, weight in group_weights.items():
        for day in range(7):
            candidates = np.flatnonzero(ext[:, day].any(axis=1))
            mask, unit_weights = grouped_problem(reach[:, candidates], ext[candidates, day], basehi[day], weight, training[day])
            selected = candidates[greedy(mask, unit_weights, 20)]
            add = coverage(reach[:, selected], ext[selected, day])
            actions.append(dict(target=target, weekday=day, selected_count=len(selected),
                                selected_ids=','.join(venues.iloc[selected].objectid.astype(str))))
            for evaluated_group, population in group_weights.items():
                low = float(np.einsum('ns,n,s->', add & ~basehi[day], population, test[day]))
                high = float(np.einsum('ns,n,s->', add & ~baselo[day], population, test[day]))
                replay.append(dict(target=target, evaluated_group=evaluated_group, weekday=day,
                    gain_lower=low, gain_upper=high, group_population=float(population.sum()),
                    reachable_group_population=float(population[static].sum()), test_heat_hours=float(test[day].sum())))
    pd.DataFrame(audit).to_csv(RES / 'equity_availability.csv', index=False)
    pd.DataFrame(actions).to_csv(RES / 'equity_selected_sites.csv', index=False)
    day = pd.DataFrame(replay)
    day.to_csv(RES / 'equity_replay_weekdays.csv', index=False)
    total = day.groupby(['target', 'evaluated_group'], as_index=False).agg(gain_lower=('gain_lower', 'sum'),
        gain_upper=('gain_upper', 'sum'), group_population=('group_population', 'first'),
        reachable_group_population=('reachable_group_population', 'first'), test_heat_hours=('test_heat_hours', 'sum'))
    total['gain_lower_pp_all_group'] = 100*total.gain_lower/(total.group_population*total.test_heat_hours)
    total['gain_upper_pp_all_group'] = 100*total.gain_upper/(total.group_population*total.test_heat_hours)
    total.to_csv(RES / 'equity_policy_tradeoffs.csv', index=False)
    (RES / 'equity_matching.json').write_text(json.dumps(dict(lsoa=4994, population=int(people.population.sum()),
        population65=int(people.older65.sum()), imd_matched=int(people.imd_decile.notna().sum()),
        centroid_matched=int(people.x.notna().sum()), centroid_vintage='2021 Census population-weighted; ONS public layer released2026-05-19',
        population_release='2026-12-01; estimates mid2025', all_london_boroughs=int(people.lad.nunique()),
        no_causal_or_usage_inference=True), indent=2))
    print(pd.DataFrame(audit).to_string(index=False), flush=True)
    print(total.to_string(index=False), flush=True)


if __name__ == '__main__':
    m = np.array([[1, 1, 0], [0, 0, 1]], bool)
    assert value(m, np.array([10., 9.]), greedy(m, np.array([10., 9.]), 2)) == 19.
    main()
