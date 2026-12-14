"""Build auditable schedule bounds and small population/weather tables."""
import csv
import json
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.windows import from_bounds
from pyproj import Transformer
import shapely

ROOT = Path(__file__).resolve().parents[1]
(ROOT / 'logs').mkdir(parents=True, exist_ok=True)
(ROOT / 'figures').mkdir(parents=True, exist_ok=True)

RAW, DER = ROOT / 'data/raw', ROOT / 'data/derived'
SLOTS = np.arange(480, 1320, 15)


def minutes(s):
    assert len(s) == 4 and s.isdigit(), s
    h, m = int(s[:2]), int(s[2:])
    assert 0 <= h <= 25 and 0 <= m < 60, s
    return 60 * h + m


def day_bounds(text):
    lower = np.zeros(len(SLOTS), dtype=bool)
    upper = lower.copy()
    end = None
    exact = '?' not in text
    if text == '-':
        return lower, upper, end
    for interval in text.split('+'):
        uncertain = interval.startswith('?')
        interval = interval.lstrip('?')
        if not interval:
            upper[:] = True
            continue
        a, b = map(minutes, interval.split('-'))
        assert b > a, text
        upper |= (SLOTS < b) & (SLOTS + 15 > a)
        if not uncertain:
            lower |= (SLOTS >= a) & (SLOTS + 15 <= b)
        end = max(end or 0, b)
    return lower, upper, end if exact else None


def schedules():
    venues = pd.read_csv(RAW / 'london2025.csv').sort_values('objectid').reset_index(drop=True)
    parsed = {}
    # A single analyst transcribed the weekly schedule. A dash means closed, ? marks
    # uncertainty and + separates intervals. Missing weekdays remain uncertain.
    with (DER / 'schedule_transcription.csv').open(encoding='utf-8', newline='') as source:
        reader = csv.reader(source)
        next(reader)
        for cells in reader:
            assert len(cells) == 9, cells
            ident = int(cells[0])
            assert ident not in parsed, ident
            parsed[ident] = (cells[1:8], cells[8])
    assert set(parsed) == set(venues.objectid), ('Missing/extra rows', set(parsed) ^ set(venues.objectid))
    lo = np.zeros((len(venues), 7, len(SLOTS)), bool)
    hi = lo.copy()
    ext = lo.copy()
    audits = []
    for i, v in venues.iterrows():
        week, note = parsed[v.objectid]
        for day, text in enumerate(week):
            low, high, close = day_bounds(text)
            lo[i, day], hi[i, day] = low, high
            if close is not None and low.any() and 840 <= close <= 1140:
                ext[i, day] = (SLOTS >= close) & (SLOTS + 15 <= close + 120)
                assert ext[i, day].sum() == 8
                assert not (ext[i, day] & hi[i, day]).any()
            audits.append(dict(objectid=v.objectid, cs_name=v.cs_name, weekday=day, original=v.cs_opening_hours,
                               transcription=text, lower_hours=low.sum()/4, upper_hours=high.sum()/4,
                               extension_eligible=ext[i, day].any(), close_minute=close, note=note))
    assert np.all(lo <= hi)
    assert np.all(hi.sum(axis=(1, 2)) > 0)
    np.savez_compressed(DER / 'schedules.npz', lower=lo, upper=hi, extension=ext, slots=SLOTS)
    venues.to_csv(DER / 'venues.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(audits).to_csv(DER / 'schedule_audit.csv', index=False, encoding='utf-8-sig')
    print('Schedule rows', len(venues), 'unknown venue-days', (lo != hi).any(axis=2).sum(),
          'eligible per weekday', ext.any(axis=2).sum(axis=0).tolist())
    return venues


def population(venues):
    boroughs = gpd.read_file(RAW / 'london_boroughs.gpkg').to_crs(27700)
    assert len(boroughs) == 33, len(boroughs)
    bng_to_lon = Transformer.from_crs(27700, 4326, always_xy=True)
    lon_to_bng = Transformer.from_crs(4326, 27700, always_xy=True)
    bounds = (venues.x.min()-2000, venues.y.min()-2000, venues.x.max()+2000, venues.y.max()+2000)
    west, south = bng_to_lon.transform(bounds[0], bounds[1])
    east, north = bng_to_lon.transform(bounds[2], bounds[3])
    # Read a slightly larger geographic box, then apply the exact frozen BNG window.
    with rasterio.open(RAW / 'worldpop_gbr_2025_1km.tif') as src:
        window = from_bounds(west-.02, south-.02, east+.02, north+.02, src.transform).round_offsets().round_lengths()
        values = src.read(1, window=window, masked=True)
        rows, cols = np.indices(values.shape)
        lon, lat = rasterio.transform.xy(src.window_transform(window), rows.ravel(), cols.ravel())
        pop = values.filled(0).ravel()
        dx, dy = abs(src.transform.a), abs(src.transform.e)
    x, y = lon_to_bng.transform(np.asarray(lon), np.asarray(lat))
    keep = (pop > 0) & (x >= bounds[0]) & (x <= bounds[2]) & (y >= bounds[1]) & (y <= bounds[3])
    origin = pd.DataFrame(dict(lon=np.asarray(lon)[keep], lat=np.asarray(lat)[keep], x=x[keep], y=y[keep], population=pop[keep]))
    region = shapely.union_all(boroughs.geometry.values)
    origin['inside_london'] = shapely.contains_xy(region, origin.x.to_numpy(), origin.y.to_numpy())
    origin.to_csv(DER / 'population.csv', index=False)
    (DER / 'population_metadata.json').write_text(json.dumps(dict(bounds_bng=bounds, pixel_lon=dx, pixel_lat=dy,
        cells=len(origin), population=float(origin.population.sum()), inside_london_population=float(origin.loc[origin.inside_london, 'population'].sum())), indent=2))
    assert origin.population.gt(0).all() and origin.population.sum() > 0
    # Check CRS against the independently supplied GeoJSON representation of the same catalogue.
    geo = gpd.read_file(RAW / 'london2025.json').to_crs(27700)
    geo = geo.set_index('objectid').loc[venues.objectid]
    err = np.hypot(geo.geometry.x.to_numpy()-venues.x, geo.geometry.y.to_numpy()-venues.y)
    assert err.max() < 5, ('CSV/GeoJSON coordinate mismatch', err.max())
    print('Population cells', len(origin), 'window people', origin.population.sum(), 'max CRS delta m', err.max())


def weather():
    frames = []
    holidays = {2024: '2024-08-26', 2025: '2025-08-25', 2026: '2026-08-31'}
    for year in [2024, 2025, 2026]:
        obj = json.loads((RAW / f'london_weather_{year}.json').read_text())
        d = pd.DataFrame(obj['hourly'])
        d['time'] = pd.to_datetime(d['time'])
        assert len(d) == 122*24 and d.temperature_2m.notna().all()
        assert d.time.is_unique
        d['date'] = d.time.dt.strftime('%Y-%m-%d')
        d['year'] = year
        d['weekday'] = d.time.dt.dayofweek
        d['hour'] = d.time.dt.hour
        d['daily_max_c'] = d.groupby('date').temperature_2m.transform('max')
        d['bank_holiday'] = d.date.eq(holidays[year])
        frames.append(d)
    out = pd.concat(frames, ignore_index=True)
    out.to_csv(DER / 'weather_hourly.csv', index=False)
    print('Weather annual summaries', out.groupby('year').temperature_2m.agg(['min', 'max']).to_dict())


if __name__ == '__main__':
    assert day_bounds('0900-1300+1400-1700')[0].sum() == 28
    assert day_bounds('?0900-1700')[0].sum() == 0
    assert day_bounds('?0900-1700')[1].sum() == 32
    assert day_bounds('1000-2500')[0].sum() == 48
    assert day_bounds('0800-0820')[0].sum() == 1
    assert day_bounds('0800-0820')[1].sum() == 2
    population(schedules())
    weather()
