"""Redraw the five approved maps with distinct, geographically real context layers."""
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
(ROOT / 'logs').mkdir(parents=True, exist_ok=True)
(ROOT / 'work').mkdir(parents=True, exist_ok=True)
(ROOT / 'figures').mkdir(parents=True, exist_ok=True)

PROJECT=ROOT.parent
for key in ['TEMP','TMP','MPLCONFIGDIR']:os.environ[key]=str(ROOT/'work')
sys.path.insert(0,str(PROJECT/'geographic_figures_v5_20261212/src'))
import draw_geography as g
import geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib.colors import LightSource, LinearSegmentedColormap
from matplotlib.patches import Rectangle
import numpy as np
import rasterio
import shapely

g.s.ROOT=ROOT
g.s.CATALOGUE=[]
g.s.SOURCES.add(Path(__file__).resolve())
roads=gpd.read_file(ROOT/'data/derived/london_roads.gpkg')
greens=gpd.read_file(ROOT/'data/derived/london_greenspace.gpkg')
assert roads.crs.to_epsg()==greens.crs.to_epsg()==27700
road_class=next(c for c in roads.columns if c.lower()=='roadclassification')
major=roads[roads[road_class].isin(['Motorway','A Road','B Road'])]
assert len(major)>500
with rasterio.open(ROOT/'data/derived/london_elevation_100m.tif') as src:
    elevation=src.read(1)
    terrain_extent=(src.bounds.left,src.bounds.right,src.bounds.bottom,src.bounds.top)
    assert src.crs.to_epsg()==27700
elevation=np.where(elevation>-9000,elevation,0)
shade=LightSource(azdeg=315,altdeg=45).hillshade(elevation,vert_exag=1,dx=100,dy=100)
terrain_cmap=LinearSegmentedColormap.from_list('quiet_terrain',['#b9b5a8','#e6e2d5','#faf8ef'])
city=gpd.GeoSeries([g.boroughs.geometry.union_all()],crs=27700)
halo=gpd.GeoSeries([city.iloc[0].buffer(180)],crs=27700)
ORIGINAL_FINISH=g.finish
STYLES={
    16:dict(name='Street context',canvas='#f1f2f0',green='#dbe5d3',road='#aeb9b9',water='#bed4dd'),
    17:dict(name='Shaded relief',canvas='#f5f1e6',green=None,road=None,water='#d9e4e5'),
    19:dict(name='Green infrastructure',canvas='#eaf0e5',green='#b6c7a5',road='#ced6c6',water='#c4dad9'),
    20:dict(name='Monochrome comparison',canvas='#ededed',green=None,road='#d0d0d0',water='#f9f9f9'),
    21:dict(name='Blue grey urban context',canvas='#e7eef4',green='#d5dfe3',road='#bdcbd3',water='#afc8d9')}
CURRENT=16


def window(frame,extent):
    box=shapely.box(extent[0],extent[2],extent[1],extent[3])
    return frame.iloc[frame.sindex.query(box,predicate='intersects')]


def linework(ax,frame,extent,color,width,zorder=1,alpha=1):
    part=window(frame,extent)
    if len(part):part.plot(ax=ax,color=color,linewidth=width,zorder=zorder,alpha=alpha,rasterized=True)


def base(ax,extent=g.EXTENT,neighbourhoods=False):
    style=STYLES[CURRENT]
    xmin,xmax,ymin,ymax=extent
    ax.add_patch(Rectangle((xmin,ymin),xmax-xmin,ymax-ymin,facecolor=style['canvas'],edgecolor='none',zorder=-10))
    if CURRENT==17:
        ax.imshow(shade,cmap=terrain_cmap,vmin=0,vmax=1,extent=terrain_extent,origin='upper',
                  interpolation='bilinear',zorder=-8)
        xs=np.linspace(terrain_extent[0],terrain_extent[1],elevation.shape[1],endpoint=False)+50
        ys=np.linspace(terrain_extent[3],terrain_extent[2],elevation.shape[0],endpoint=False)-50
        ax.contour(xs,ys,elevation,levels=np.arange(25,301,25),colors='#b1aa99',linewidths=.24,alpha=.38,zorder=-7)
    if style['green']:
        part=window(greens,extent)
        if len(part):part.plot(ax=ax,color=style['green'],edgecolor='none',zorder=-5,rasterized=True)
    if style['road']:
        if CURRENT==16:
            linework(ax,roads if extent!=g.EXTENT else major,extent,'white',.64,zorder=-3)
            linework(ax,roads if extent!=g.EXTENT else major,extent,style['road'],.23,zorder=-2)
        else:
            linework(ax,major,extent,style['road'],.28,zorder=-2)
    if neighbourhoods:g.lsoa.boundary.plot(ax=ax,color='white',linewidth=.14,zorder=1,alpha=.65)
    ax.set(xlim=extent[:2],ylim=extent[2:],aspect='equal')
    ax.set_axis_off()


def finish(ax,extent=g.EXTENT,scale=10000,north=True,water=True):
    if water:
        g.river.plot(ax=ax,color=STYLES[CURRENT]['water'],edgecolor=g.BLUE,linewidth=.28,zorder=8)
    ORIGINAL_FINISH(ax,extent,scale,north,water=False)
    city.boundary.plot(ax=ax,color='black',linewidth=.55,zorder=10,alpha=.7)
    ax.set(xlim=extent[:2],ylim=extent[2:],aspect='equal')


def polygon_values(ax,values,cmap=g.COOL,norm=None,extent=g.EXTENT,scale=10000):
    base(ax,extent)
    halo.plot(ax=ax,color='white',edgecolor='none',zorder=1)
    # Preserve the analytical colours and their normalisation exactly, without alpha blending.
    g.lsoa.plot(ax=ax,color=cmap(norm(np.asarray(values))),edgecolor='white',linewidth=.075,zorder=2)
    if CURRENT==19:
        part=window(greens,extent)
        if len(part):part.boundary.plot(ax=ax,color='#718768',linewidth=.16,alpha=.24,zorder=4,rasterized=True)
    if CURRENT==21:linework(ax,major,extent,'white',.20,zorder=4,alpha=.6)
    finish(ax,extent,scale)


g.base,g.finish,g.polygon_values=base,finish,polygon_values
OLD_SAVE=g.save


def save(fig,ident,slug,title,kind,panels,caption):
    credit='OS data © Crown copyright 2026'
    if ident==17:credit='Terrain © Environment Agency 2015'
    # Licence credits are small, outside the mapped field, with full source details in the accompanying report.
    fig.text(.99,.002,credit,ha='right',va='bottom',fontsize=6,color='black')
    OLD_SAVE(fig,ident,slug,title,kind,panels,caption)
    g.s.CATALOGUE[-1]['background_style']=STYLES[ident]['name']


g.save=save
if __name__=='__main__':
    for CURRENT,draw in [(16,g.service_landscape),(17,g.reliability_bounds),(19,g.policy_geography),
                         (20,g.redistribution),(21,g.daily_retreat)]:
        draw()
    for name in ['17_lsoa_reliability_bounds','20_neighbourhood_redistribution','21_wednesday_retreat_states']:
        assert (ROOT/'data'/f'{name}.csv').read_bytes()==(PROJECT/'geographic_figures_v5_20261212/data'/f'{name}.csv').read_bytes(),name
    (ROOT/'logs/figure_catalogue.json').write_text(json.dumps(g.s.CATALOGUE,ensure_ascii=False,indent=2),encoding='utf-8')
    inputs=set(g.s.SOURCES)|{ROOT/'data/derived/london_roads.gpkg',ROOT/'data/derived/london_greenspace.gpkg',ROOT/'data/derived/london_elevation_100m.tif'}
    records=[dict(file=p.relative_to(PROJECT).as_posix(),bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in sorted(inputs)]
    (ROOT/'logs/source_manifest.json').write_text(json.dumps(records,indent=2),encoding='utf-8')
    print('Five geographic figures redrawn; original values and categories preserved.',flush=True)
