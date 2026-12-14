"""Download small, openly licensed context layers; never change analysis inputs."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import gzip
import hashlib
from io import BytesIO, RawIOBase
import json
import math
import os
from pathlib import Path
import shutil
import zipfile
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
(ROOT / 'logs').mkdir(parents=True, exist_ok=True)
(ROOT / 'work').mkdir(parents=True, exist_ok=True)

for key in ['TEMP', 'TMP']:
    os.environ[key] = str(ROOT/'work')
import numpy as np
from PIL import Image
import requests
import rasterio
from rasterio.transform import from_bounds
from rasterio.warp import calculate_default_transform, reproject, Resampling
from pyproj import Transformer

SESSION = requests.Session()
SESSION.headers['User-Agent'] = 'SCS-research-cartography/1.0 (small cached geographic extracts)'
RECORDS = []


def download(url, path, params=None):
    if not path.exists():
        response = SESSION.get(url, params=params, timeout=(12, 55))
        response.raise_for_status()
        path.write_bytes(response.content)
    content = path.read_bytes()
    RECORDS.append(dict(url=url, params=params, file=path.relative_to(ROOT).as_posix(),
                        bytes=len(content), sha256=hashlib.sha256(content).hexdigest()))
    return content


class RemoteZip(RawIOBase):
    """Read public archive ranges without downloading the national road dataset."""
    def __init__(self, url, size):
        self.url, self.length, self.position = url, size, 0
        self.cache_start, self.cache = 0, b''
    def seekable(self):return True
    def readable(self):return True
    def tell(self):return self.position
    def seek(self, offset, whence=0):
        self.position=offset if whence==0 else self.position+offset if whence==1 else self.length+offset
        return self.position
    def read(self, size=-1):
        size=self.length-self.position if size<0 else min(size,self.length-self.position)
        if size<=0:return b''
        if not (self.cache_start<=self.position and self.position+size<=self.cache_start+len(self.cache)):
            end=min(self.length,self.position+max(size,4*1024**2))
            with SESSION.get(self.url,headers={'Range':f'bytes={self.position}-{end-1}'},
                             stream=True,timeout=(12,60)) as response:
                assert response.status_code==206,response.status_code
                self.cache=response.content
            assert len(self.cache)==end-self.position
            self.cache_start=self.position
        start=self.position-self.cache_start
        content=self.cache[start:start+size]
        self.position+=size
        return content


def os_vectors():
    import geopandas as gpd
    import pandas as pd
    bounds=(499000,151000,567000,205000)
    catalogue=json.loads((ROOT/'data/raw/os_OpenRoads_catalogue.json').read_text(encoding='utf-8'))
    item=next(row for row in catalogue if row['format']=='GML')
    with zipfile.ZipFile(RemoteZip(item['url'],item['size'])) as archive:
        for tile in ['TQ','TL']:
            member=next(n for n in archive.namelist() if n.endswith(f'_{tile}.gml'))
            target=ROOT/f'data/raw/roads_{tile}.gml.gz'
            if not target.exists():
                partial=ROOT/f'work/roads_{tile}.gml.gz'
                with archive.open(member) as source,gzip.open(partial,'wb') as dest:
                    shutil.copyfileobj(source,dest)
                partial.replace(target)
            print('Archived road tile:',tile,target.stat().st_size,flush=True)
            RECORDS.append(dict(source='Ordnance Survey OS Open Roads',url=item['url'],member=member,
                                license='Open Government Licence 3.0',file=target.relative_to(ROOT).as_posix(),
                                bytes=target.stat().st_size,sha256=hashlib.sha256(target.read_bytes()).hexdigest()))
    roads=[]
    seen=set()
    for tile in ['TQ','TL']:
        path=ROOT/f'data/raw/roads_{tile}.gml.gz'
        # Stream the known GML schema locally instead of asking GDAL to fetch external XSDs.
        from shapely.geometry import LineString
        with gzip.open(path,'rb') as stream:
            parser=ET.iterparse(stream,events=['start','end'])
            _,document=next(parser)
            for event,element in parser:
                if event!='end' or not element.tag.endswith('}featureMember'):continue
                feature=next(iter(element))
                if feature.tag.endswith('}RoadLink'):
                    identifier=feature.attrib['{http://www.opengis.net/gml/3.2}id']
                    if identifier not in seen:
                        line=feature.find('.//{*}LineString')
                        assert '27700' in line.attrib['srsName']
                        coords=np.fromstring(line.find('.//{*}posList').text,sep=' ').reshape(-1,2)
                        if (coords[:,0].max()>=bounds[0] and coords[:,0].min()<=bounds[2] and
                            coords[:,1].max()>=bounds[1] and coords[:,1].min()<=bounds[3]):
                            road_class=feature.find('.//{*}roadClassification')
                            assert road_class is not None
                            roads.append(dict(id=identifier,roadClassification=road_class.text,
                                              geometry=LineString(coords)))
                            seen.add(identifier)
                document.clear()
        print('Clipped road records after',tile,':',len(roads),flush=True)
    roads=gpd.GeoDataFrame(roads,crs=27700)
    roads.to_file(ROOT/'data/derived/london_roads.gpkg',driver='GPKG',index=False)
    catalogue=json.loads((ROOT/'data/raw/os_OpenGreenspace_catalogue.json').read_text(encoding='utf-8'))
    greens=[]
    for tile in ['TQ','TL']:
        item=next(row for row in catalogue if row.get('area')==tile and row['format']=='ESRI® Shapefile')
        target=ROOT/f'data/raw/greenspace_{tile}.zip'
        download(item['url'],target)
        with zipfile.ZipFile(target) as archive:
            member=next(n for n in archive.namelist() if n.endswith('.shp') and ('greenspacesite' in n.lower() or '_site' in n.lower()))
        greens.append(gpd.read_file('/vsizip/'+target.as_posix()+'/'+member,bbox=bounds))
    greens=gpd.GeoDataFrame(pd.concat(greens,ignore_index=True),crs=27700)
    greens.to_file(ROOT/'data/derived/london_greenspace.gpkg',driver='GPKG',index=False)
    print('OS roads and greenspace:',len(roads),len(greens),flush=True)


def terrain():
    z = 10
    tile = lambda lon, lat: ((lon+180)/360*2**z,
                            (1-math.asinh(math.tan(math.radians(lat)))/math.pi)/2*2**z)
    x0,y1 = map(math.floor,tile(-0.59,51.26))
    x1,y0 = map(math.floor,tile(0.40,51.76))
    raster = np.zeros(((y1-y0+1)*256, (x1-x0+1)*256), dtype='float32')
    for x in range(x0,x1+1):
        for y in range(y0,y1+1):
            path=ROOT/f'data/raw/terrain_{z}_{x}_{y}.png'
            content=download(f'https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png',path)
            rgb=np.asarray(Image.open(BytesIO(content)).convert('RGB'),dtype='float32')
            assert rgb.shape==(256,256,3)
            raster[(y-y0)*256:(y-y0+1)*256,(x-x0)*256:(x-x0+1)*256]=rgb[:,:,0]*256+rgb[:,:,1]+rgb[:,:,2]/256-32768
    world=20037508.342789244
    res=2*world/2**z
    bounds=(-world+x0*res,world-(y1+1)*res,-world+(x1+1)*res,world-y0*res)
    transform=from_bounds(*bounds,raster.shape[1],raster.shape[0])
    dst_transform,w,h=calculate_default_transform(3857,27700,raster.shape[1],raster.shape[0],*bounds,resolution=100)
    target=ROOT/'data/derived/london_elevation_100m.tif'
    output=np.full((h,w),-9999,dtype='float32')
    reproject(raster,output,src_transform=transform,src_crs=3857,dst_transform=dst_transform,
              dst_crs=27700,resampling=Resampling.bilinear,dst_nodata=-9999)
    with rasterio.open(target,'w',driver='GTiff',height=h,width=w,count=1,dtype='float32',
                       crs=27700,transform=dst_transform,nodata=-9999,compress='deflate') as dst:
        dst.write(output,1)
    print('Terrain grid:',w,h,flush=True)


if __name__=='__main__':
    failures=[]
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs={name:pool.submit(fn) for name,fn in [('os_vectors',os_vectors),('terrain',terrain)]}
        for name,job in jobs.items():
            try:job.result()
            except Exception as exc:failures.append(dict(task=name,error=str(exc)))
    (ROOT/'logs/context_downloads.json').write_text(json.dumps(dict(downloaded_utc=datetime.now(timezone.utc).isoformat(),
        records=RECORDS,failures=failures),indent=2),encoding='utf-8')
    print(json.dumps(dict(records=len(RECORDS),failures=failures)),flush=True)
    assert not failures, failures
