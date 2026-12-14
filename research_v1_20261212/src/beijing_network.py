"""Open OSM walking-network approximation; destinations are park polygons, not verified entrances."""
import hashlib
import json
import os
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
import requests
import shapely
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree

from analyze_replay import population_origins

ROOT=Path(__file__).resolve().parents[1]
(ROOT / 'logs').mkdir(parents=True, exist_ok=True)
(ROOT / 'work').mkdir(parents=True, exist_ok=True)

os.environ['CPL_TMPDIR']=str(ROOT/'work')
os.environ['TMP']=str(ROOT/'work')
os.environ['TEMP']=str(ROOT/'work')
city=json.loads((ROOT/'protocol/protocol_v1.json').read_text())['cities'][0]
path=ROOT/'data/raw/Beijing.osm.pbf'
source='https://download.bbbike.org/osm/bbbike/Beijing/Beijing.osm.pbf'
if not path.exists():
    response=requests.get(source,timeout=60,stream=True);response.raise_for_status()
    assert int(response.headers.get('Content-Length',0))<100_000_000
    with path.open('wb') as target:
        for chunk in response.iter_content(1<<20):target.write(chunk)
print('OSM bytes',path.stat().st_size,flush=True)
parks=gpd.read_file(ROOT/'data/derived/beijing_parks.geojson').sort_values('park_id')
bounds=parks.total_bounds+np.array([-.025,-.02,.025,.02])
roads=pyogrio.read_dataframe(path,layer='lines',bbox=tuple(bounds),where='highway IS NOT NULL')
print('Raw roads',len(roads),flush=True)
badclass=roads.highway.isin(['motorway','motorway_link','trunk','trunk_link','proposed','construction','raceway'])
tag=roads.other_tags.fillna('')
prohibited=tag.str.contains('"(?:access|foot)"=>"(?:no|private)"',regex=True)
roads=roads[~badclass & ~prohibited].to_crs(32650)
coordinates=[];segments=[];lengths=[];node_lookup={}
for geometry in roads.geometry:
    lines=list(geometry.geoms) if geometry.geom_type=='MultiLineString' else [geometry]
    for line in lines:
        if line.geom_type!='LineString':continue
        xy=np.asarray(line.coords)[:,:2]
        ids=[]
        for coordinate in xy:
            key=tuple(np.round(coordinate,3))
            if key not in node_lookup:
                node_lookup[key]=len(coordinates);coordinates.append(coordinate)
            ids.append(node_lookup[key])
        for a,b,d in zip(ids[:-1],ids[1:],np.linalg.norm(np.diff(xy,axis=0),axis=1)):
            if a!=b and d>0:
                segments.extend([(a,b),(b,a)]);lengths.extend([float(d),float(d)])
coordinates=np.asarray(coordinates)
# Duplicate way representations use the shortest edge, not summed parallel lengths.
edge=pd.DataFrame(segments,columns=['a','b']);edge['distance']=lengths
edge=edge.groupby(['a','b'],as_index=False).distance.min()
graph=coo_matrix((edge.distance,(edge.a,edge.b)),shape=(len(coordinates),len(coordinates))).tocsr()
components,labels=connected_components(graph,directed=False)
origins=population_origins(city,32650)
snap,node=cKDTree(coordinates).query(np.column_stack([origins.geometry.x,origins.geometry.y]))
distance=np.full((len(origins),len(parks)),np.inf)
node_points=shapely.points(coordinates)
projected=parks.to_crs(32650)
destination_counts=[]
for j,polygon in enumerate(projected.geometry):
    sources=np.flatnonzero(shapely.intersects(node_points,polygon.buffer(20)))
    destination_counts.append(len(sources))
    if not len(sources):continue
    result=dijkstra(graph,directed=False,indices=sources,min_only=True)
    distance[:,j]=result[node]+snap
distance[snap>300,:]=np.inf
assert np.all(distance[np.isfinite(distance)]>=0)
np.savez_compressed(ROOT/'data/derived/beijing_network_distance.npz',distance_m=distance,park_ids=parks.park_id.to_numpy(),population_estimate=origins.population_estimate.to_numpy())
roads.to_parquet(ROOT/'data/derived/beijing_walk_roads.parquet')
audit={'source':source,'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'bytes':path.stat().st_size,'roads':len(roads),'nodes':len(coordinates),'directed_edges':len(edge),
       'components':int(components),'origins':len(origins),'origin_snap_gt300m':int((snap>300).sum()),'destination_node_counts':destination_counts,
       'caveats':['OSM snapshot 2026, not historical operation','Polyline vertex connectivity by millimetre coordinates; grade separation not independently audited',
                  'Sources are mapped road nodes inside/within20m of park polygon, not verified entrances','Road access tags applied where present; opening hours not verified','No assumed thermal effect of investment']}
(ROOT/'logs/beijing_network_audit.json').write_text(json.dumps(audit,indent=2))
print(json.dumps(audit,indent=2),flush=True)
