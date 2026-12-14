"""Independently trace plotted geography to archived official source features."""
import gzip
import hashlib
import json
import os
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
(ROOT / 'logs').mkdir(parents=True, exist_ok=True)
(ROOT / 'work').mkdir(parents=True, exist_ok=True)
(ROOT / 'figures').mkdir(parents=True, exist_ok=True)

PROJECT=ROOT.parent
os.environ['TEMP']=os.environ['TMP']=str(ROOT/'work')
import geopandas as gpd
import numpy as np
import pandas as pd
from pyproj import Transformer
import requests
import shapely

old=PROJECT/'geographic_figures_v5_20261212'
log=json.loads((old/'logs/geometry_download.json').read_text(encoding='utf-8'))
features=[]
for batch in log['batches']:
    path=old/batch['path']
    assert hashlib.sha256(path.read_bytes()).hexdigest()==batch['sha256']
    features.extend(json.loads(gzip.decompress(path.read_bytes()))['features'])
source=gpd.GeoDataFrame.from_features(features,crs=4326).to_crs(27700).set_index('CODE').sort_index()
mapped=gpd.read_file(old/'data/derived/london_lsoa_bgc.gpkg').set_index('code').sort_index()
assert len(source)==len(mapped)==4994 and list(source.index)==list(mapped.index)
# GeoPackage promotes single polygons to multipolygons; compare their actual point sets.
exact=shapely.equals(source.geometry.to_numpy(),mapped.geometry.to_numpy())
assert exact.all()
assert (shapely.hausdorff_distance(source.geometry.to_numpy(),mapped.geometry.to_numpy())==0).all()
assert (source.area.to_numpy()==mapped.area.to_numpy()).all()
boroughs=gpd.read_file(PROJECT/'research_v3_20261212/data/raw/london_boroughs.gpkg').to_crs(27700)
assert len(boroughs)==33
assert set(boroughs.to_crs(4326).total_bounds.round(0)).issubset({-1,0,1,51,52})
venues=pd.read_csv(PROJECT/'research_v3_20261212/data/derived/venues.csv').set_index('objectid').sort_index()
raw=json.loads((PROJECT/'research_v3_20261212/data/raw/london2025.json').read_text(encoding='utf-8-sig'))
sites=gpd.GeoDataFrame.from_features(raw['features'],crs=4326).to_crs(27700).set_index('objectid').sort_index()
assert len(sites)==len(venues)==250 and list(sites.index)==list(venues.index)
error=np.hypot(sites.geometry.x-venues.x,sites.geometry.y-venues.y)
original_csv=pd.read_csv(PROJECT/'research_v3_20261212/data/raw/london2025.csv').set_index('objectid').sort_index()
assert list(original_csv.index)==list(venues.index)
assert np.array_equal(original_csv[['x','y']].to_numpy(),venues[['x','y']].to_numpy())
assert error.max()<2,error.nlargest(3)
assert (sites['cs_name'].fillna('')==venues['cs_name'].fillna('')).all()
people=pd.read_csv(PROJECT/'research_v3_20261212/data/derived/lsoa2025_people.csv').set_index('code').sort_index()
assert list(mapped.index)==list(people.index)
points=shapely.points(people.x,people.y)
outside=~shapely.covers(mapped.geometry.to_numpy(),points)
distance=shapely.distance(mapped.geometry.to_numpy(),points)
assert outside.sum()==34 and distance.max()<20
assert int(people.population.sum())==9122909
live={}
try:
    item=requests.get('https://www.arcgis.com/sharing/rest/content/items/'+log['item_id'],params={'f':'json'},timeout=20).json()
    assert item['owner']=='ONSGeography'
    response=requests.get(log['source'],params=dict(f='geojson',where="CODE='E01000001'",outFields='CODE,NAME',outSR=4326,returnGeometry='true'),timeout=25)
    response.raise_for_status()
    document=response.json()
    assert len(document['features'])==1
    live_feature=gpd.GeoDataFrame.from_features(document['features'],crs=4326).to_crs(27700)
    assert live_feature.CODE.iloc[0]=='E01000001'
    difference=live_feature.geometry.iloc[0].hausdorff_distance(mapped.loc['E01000001'].geometry)
    assert difference<.02,difference
    live=dict(official_owner=item['owner'],sample_code='E01000001',sample_hausdorff_m=difference,verified=True)
    (ROOT/'data/raw/ons_live_sample.geojson').write_text(response.text,encoding='utf-8')
except Exception as exc:
    live=dict(verified=False,error=str(exc)[:400],archived_25_batches_independently_verified=True)
report=dict(region='Greater London, United Kingdom',crs='EPSG:27700',boroughs=33,lsoa=4994,
            official_boundary_reference_year=2021,boundary_generalisation_m=20,
            archived_official_polygons_exactly_matched=int(exact.sum()),venues=250,venue_archive_year=2025,
            original_BNG_venue_coordinates_exactly_preserved=True,
            maximum_reprojection_difference_from_WGS84_export_m=float(error.max()),all_venue_names_matched=True,
            population_weighted_centroids_outside_generalised_polygon=int(outside.sum()),
            maximum_centroid_boundary_gap_m=float(distance.max()),population=int(people.population.sum()),
            projected_bounds=boroughs.total_bounds.tolist(),lonlat_bounds=boroughs.to_crs(4326).total_bounds.tolist(),
            synthetic_coordinates=False,random_geography=False,geometry_warping=False,
            source_url=log['source'],live_official_check=live)
(ROOT/'logs/geographic_authenticity.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
pd.DataFrame(dict(objectid=venues.index,venue_name=venues.cs_name,coordinate_difference_m=error)).to_csv(ROOT/'data/venue_coordinate_checks.csv',index=False)
print(json.dumps(report,indent=2))
