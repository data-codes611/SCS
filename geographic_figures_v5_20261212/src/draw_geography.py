"""Eight cartographic views of frozen park and Cool Spaces results."""
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
(ROOT / 'logs').mkdir(parents=True, exist_ok=True)
(ROOT / 'work').mkdir(parents=True, exist_ok=True)
(ROOT / 'figures').mkdir(parents=True, exist_ok=True)

PROJECT = ROOT.parent
for key in ['TEMP', 'TMP', 'MPLCONFIGDIR']:
    os.environ[key] = str(ROOT / 'work')
sys.path.insert(0, str(PROJECT / 'figure_redesign_v4_20261212/src'))
import draw as s
s.ROOT = ROOT
s.SOURCES = {PROJECT/'figure_redesign_v4_20261212/src/draw.py',
             PROJECT/'figure_redesign_v4_20261212/inputs/palette.json'}
s.CATALOGUE = []
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, ListedColormap, LogNorm, Normalize, SymLogNorm, to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
import geopandas as gpd
import numpy as np
import pandas as pd
from pyproj import Transformer
from scipy.spatial.distance import cdist
import shapely
import rasterio
from rasterio.windows import from_bounds

V1, V3 = s.V1, s.V3
read, geo, data, save, panel = s.read, s.geo, s.data, s.save, s.panel
RED, ORANGE, OCHRE, GOLD, YELLOW, PURPLE, BLUE, TEAL, GREEN, LIME = s.PALETTE
COOL = LinearSegmentedColormap.from_list('geo_cool', ['#f5f5f5', TEAL, BLUE, PURPLE])
DIVERGE = LinearSegmentedColormap.from_list('geo_difference', [PURPLE, BLUE, '#ffffff', GOLD, ORANGE])
EXTENT = (501500, 564000, 153500, 203000)
CENTRAL = (520000, 545000, 170000, 190000)
TARGETS = ['all_residents', 'older65', 'deprived20_areas']
TARGET_LABELS = ['Population priority', 'Age priority', 'Deprivation priority']
CREDITS = (' 固定GLA2025归档250个室内避暑点与公布时段；2026只作天气回放，非已核实2026营业。'
           'GLA按London Datastore条款复用，不保证质量/准确性，不暗示官方背书。'
           'ONS人口mid2025、IMD2025v2和2021人口加权点；ONS/OS/MHCLG数据OGLv3。'
           '新增ONS BGC2021边界20m概化，仅作制图承载；填色指原人口加权点属性，非面内逐户可达。'
           'EA Thames Middle水体为局部地理参照，©Environment Agency与OS/Crown，OGL。'
           '潜在服务不等于实际使用、容量、室温、健康或成本收益。')

p = read(PROJECT / 'figure_redesign_v4_20261212/data/london_fixed_policy_neighbourhoods.csv')
lsoa = geo(ROOT / 'data/derived/london_lsoa_bgc.gpkg').drop(columns='lad').merge(p, on='code', validate='one_to_one')
assert len(lsoa) == 4994 and lsoa.code.is_unique
boroughs = geo(V3 / 'data/raw/london_boroughs.gpkg').to_crs(27700)
river = geo(ROOT / 'data/raw/ea_thames_middle.geojson').to_crs(27700)
venues = read(V3 / 'data/derived/venues.csv')
venue_geo = gpd.GeoDataFrame(venues, geometry=gpd.points_from_xy(venues.x, venues.y), crs=27700)
schedule_path = V3 / 'data/derived/schedules.npz';s.SOURCES.add(schedule_path)
schedule = np.load(schedule_path)
reach = cdist(p[['x', 'y']], venues[['x', 'y']]) <= 1000
assert np.array_equal(reach.any(axis=1), p.static_reach.to_numpy())
weather = read(V3 / 'data/derived/weather_hourly.csv')
hot = weather[(weather.year == 2026) & ~weather.bank_holiday & weather.hour.between(8, 21) & (weather.temperature_2m >= 28)]
assert len(hot) == 126 and hot.date.nunique() == 18
weights = np.array([[hot[(hot.weekday == day) & (hot.hour == int(t//60))].shape[0]/4
                     for t in schedule['slots']] for day in range(7)])
lo = np.stack([reach @ schedule['lower'][:, day] for day in range(7)])
hi = np.stack([reach @ schedule['upper'][:, day] for day in range(7)])
assert np.allclose(np.einsum('dns,ds->n', lo, weights)/126, p.hot_lower)
assert np.allclose(np.einsum('dns,ds->n', hi, weights)/126, p.hot_upper)
selected = read(V3 / 'results/equity_selected_sites.csv')
actual = read(V3 / 'results/equity_policy_tradeoffs.csv')
for row in actual.itertuples():
    group_weights = {'all_residents': p.population, 'older65': p.older65, 'deprived20_areas': p.deprived20}
    recovered = (p['gain_minutes_'+row.target]*18/60) @ group_weights[row.evaluated_group]
    assert abs(recovered-row.gain_lower) < 1e-4


def base(ax, extent=EXTENT, neighbourhoods=False):
    boroughs.plot(ax=ax, color='#f5f5f5', edgecolor='none', zorder=0)
    if neighbourhoods:
        lsoa.boundary.plot(ax=ax, color='white', linewidth=.16, zorder=1)
    ax.set(xlim=extent[:2], ylim=extent[2:], aspect='equal')
    ax.set_axis_off()


def finish(ax, extent=EXTENT, scale=10000, north=True, water=True):
    if water:
        river.plot(ax=ax, color='#ffffff', edgecolor=BLUE, linewidth=.3, zorder=8)
    boroughs.boundary.plot(ax=ax, color='black', linewidth=.34, alpha=.6, zorder=9)
    ax.set(xlim=extent[:2], ylim=extent[2:], aspect='equal')
    ax.set_axis_off()
    xmin, xmax, ymin, ymax = extent
    width, height = xmax-xmin, ymax-ymin
    x, y = xmin+.055*width, ymin+.055*height
    # Scale is in British National Grid metres; no network travel interpretation.
    ax.add_patch(Rectangle((x-width*.008, y-height*.012), scale+width*.016, height*.075,
                           facecolor='white', edgecolor='none', alpha=.92, zorder=25))
    for i, color in enumerate(['black', 'white']):
        ax.add_patch(Rectangle((x+i*scale/2, y), scale/2, height*.006,
                               facecolor=color, edgecolor='black', lw=.55, zorder=26))
    ax.text(x+scale/2, y+height*.012, f'{scale//1000} km', ha='center', va='bottom', fontsize=9, color='black', zorder=27)
    if north:
        px, py = xmin+.93*width, ymin+.84*height
        lon, lat = Transformer.from_crs(27700, 4326, always_xy=True).transform(px, py)
        tx, ty = Transformer.from_crs(4326, 27700, always_xy=True).transform(lon, lat+.01)
        vec = np.array([tx-px, ty-py]);vec /= np.linalg.norm(vec)
        end = np.array([px, py])+vec*.075*height
        ax.annotate('', xy=end, xytext=(px, py), arrowprops={'arrowstyle': '-|>', 'lw': .8, 'color': 'black'}, zorder=27)
        ax.text(end[0], end[1]+.012*height, 'N', fontsize=10, ha='center', color='black', zorder=27)


def polygon_values(ax, values, cmap=COOL, norm=None, extent=EXTENT, scale=10000):
    lsoa.plot(ax=ax, color=cmap(norm(np.asarray(values))), edgecolor='white', linewidth=.075, zorder=2)
    finish(ax, extent, scale)


def colorbar(fig, axes, cmap, norm, ticks, label, shrink=.6):
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=list(np.array(axes).flat),
                      orientation='horizontal', shrink=shrink, aspect=42, pad=.025, ticks=ticks)
    cb.ax.xaxis.set_major_formatter(s.FuncFormatter(lambda v, pos: f'{int(v):d}'))
    cb.set_label(label)
    return cb


def bivariate_palette():
    corners = np.array([to_rgb('#efedf3'), to_rgb(TEAL), to_rgb(ORANGE), to_rgb(PURPLE)])
    colors = []
    for y in np.linspace(0, 1, 3):
        for x in np.linspace(0, 1, 3):
            colors.append((1-x)*(1-y)*corners[0]+x*(1-y)*corners[1]+(1-x)*y*corners[2]+x*y*corners[3])
    return np.array(colors)


def bivariate_key(fig, x_label, y_label, bounds=(.81, .10, .13, .13)):
    ax = fig.add_axes(bounds)
    ax.imshow(bivariate_palette().reshape(3,3,3), origin='lower', interpolation='none', extent=(-.5,2.5,-.5,2.5))
    ax.set(xticks=[0,2], xticklabels=['Low','High'], yticks=[0,2], yticklabels=['Low','High'])
    ax.tick_params(length=0, labelsize=9)
    ax.set_xlabel(x_label, fontsize=9, labelpad=2)
    ax.set_ylabel(y_label, fontsize=9, labelpad=2)
    for spine in ax.spines.values():spine.set_visible(False)


def service_landscape():
    fig = plt.figure(figsize=(14.4, 9.3))
    grid = fig.add_gridspec(3, 2, width_ratios=[2.1, 1], hspace=.07, wspace=.05, bottom=.08, top=.985, left=.01, right=.99)
    axes = [fig.add_subplot(grid[:,0])]+[fig.add_subplot(grid[i,1]) for i in range(3)]
    zooms = [(525000,537500,176000,185500), (529000,543000,183000,193500), (526000,540000,166500,177000)]
    envelopes = gpd.GeoSeries([venue_geo.geometry.buffer(1000).union_all()], crs=27700)
    for i, (ax, extent, label) in enumerate(zip(axes, [EXTENT]+zooms,
                                            ['a  London','b  Central','c  Northeast','d  South'])):
        base(ax, extent, neighbourhoods=i>0)
        envelopes.plot(ax=ax, color=PURPLE, alpha=.25, edgecolor='none', zorder=3)
        venue_geo.plot(ax=ax, color=TEAL, edgecolor='black', linewidth=.35, markersize=17 if i==0 else 30, zorder=12)
        finish(ax, extent, scale=10000 if i==0 else 2000)
        panel(ax,label)
    for i, (xmin,xmax,ymin,ymax) in enumerate(zooms):
        axes[0].add_patch(Rectangle((xmin,ymin),xmax-xmin,ymax-ymin,fill=False,edgecolor='black',lw=.8,ls='--',zorder=21))
        axes[0].text(xmin+250,ymax-500,chr(98+i),fontsize=11,color='black',va='top',zorder=22,
                     bbox={'facecolor':'white','edgecolor':'none','pad':1.2})
    fig.legend(handles=[Line2D([],[],marker='o',ls='none',mfc=TEAL,mec='black',label='Registered venue'),
                        Patch(facecolor=PURPLE,alpha=.25,label='1 km envelope')], loc='lower center', ncol=2, bbox_to_anchor=(.36,.0))
    save(fig,16,'london_multiscale_service_landscape','伦敦避暑点的多尺度服务范围','multiscale catchment map',4,
         '一幅全伦敦总览与三个预定局部窗口，均为同型场所与1km几何包络地图。局部窗口只作观察，不据效果大小挑选。'
         '圆点为固定250个登记场所；半透明区域为直线1km缓冲的并集，仅表达几何范围，不是步行等时圈、开放保障或服务容量。'
         '比例尺使用EPSG27700米制坐标，指北方向按位置的真北投影计算；内部边界是2021统计区。'+CREDITS)


def reliability_bounds():
    fig, axes = plt.subplots(1,3,figsize=(15.0,5.0), layout='constrained')
    values = [p.hot_lower*100,p.hot_upper*100,(p.hot_upper-p.hot_lower)*100]
    norm = Normalize(0,100)
    for ax,v,label in zip(axes,values,['a  Lower bound','b  Upper bound','c  Unknown interval']):
        polygon_values(ax,v,norm=norm);panel(ax,label)
    colorbar(fig,axes,COOL,norm,[0,25,50,75,100],'Hot time share (%)')
    export = p[['code','hot_lower','hot_upper']].copy();export['unknown_interval']=p.hot_upper-p.hot_lower
    data('17_lsoa_reliability_bounds',export)
    save(fig,17,'lsoa_service_reliability_bounds','4994个小区域的覆盖上下界与未知范围','neighbourhood choropleth',3,
         '三幅同型LSOA地图共用0至100色阶，依次表示126个高温小时内公布时段确定可达比例、可能可达比例、两界之差。'
         '未知范围不是统计置信区间，较深不表示更多真实热风险；未登记可达区域为两界均零。全部4994个小区域均保留。'+CREDITS)


def social_bivariate():
    fig, axes = plt.subplots(1,2,figsize=(14.2,6.7))
    fig.subplots_adjust(left=.015,right=.985,bottom=.21,top=.98,wspace=.035)
    reachable = p.static_reach.to_numpy()
    gap = 1-p.hot_lower.to_numpy()
    gap_breaks = np.quantile(gap[reachable],[1/3,2/3])
    assert gap_breaks[0] < gap_breaks[1]
    y = np.searchsorted(gap_breaks,gap,side='left')
    records=[]
    for i,(ax,var,label) in enumerate(zip(axes,[p.older65/p.population,11-p.imd_decile],['a  Age concentration','b  Area deprivation'])):
        breaks=np.quantile(var[reachable],[1/3,2/3]);assert breaks[0]<breaks[1]
        x=np.searchsorted(breaks,var,side='left');classes=y*3+x
        colors=bivariate_palette()[classes];colors[~reachable]=to_rgb('#f8f8f8')
        lsoa.plot(ax=ax,color=colors,edgecolor='white',linewidth=.08,zorder=2)
        finish(ax);panel(ax,label)
        for j in range(len(p)):
            records.append(dict(code=p.code.iloc[j],map=label.split('  ')[1],reachable=bool(reachable[j]),
                                social_value=float(var.iloc[j]),social_lower=float(breaks[0]),social_upper=float(breaks[1]),
                                gap=float(gap[j]),gap_lower=float(gap_breaks[0]),gap_upper=float(gap_breaks[1]),
                                social_class=int(x[j]),gap_class=int(y[j]),colour_class=int(classes[j]) if reachable[j] else -1))
    bivariate_key(fig,'Social concentration','Unavailable share',(.80,.045,.12,.12))
    fig.legend(handles=[Patch(facecolor='#f8f8f8',edgecolor='black',lw=.4,label='Outside registered reach')],
               loc='lower left',bbox_to_anchor=(.055,.065))
    data('18_bivariate_classes',pd.DataFrame(records))
    save(fig,18,'social_concentration_service_bivariate','社会特征与服务不可用的双变量地图','bivariate choropleth',2,
         '两幅同型3乘3双变量地图，仅对原1km静态可达的2379个LSOA着双变量颜色，其余2615个明确列为外部未登记可达。'
         '横向分别为65岁以上人口占比、11减全国IMD十分位序号；纵向为1减高温时段确定覆盖比例。'
         '两变量均按可达区未加权三分位划组，数值边界和并列归类完整保存，不把并列值拆开；属于制图分类，不是风险或显著性检验。'
         '高贫困分组指地区指数，不能推断单个人贫困；图不证明这些变量造成关闭。'+CREDITS)


def policy_geography():
    fig,axes=plt.subplots(1,3,figsize=(15.0,5.0),layout='constrained')
    norm=Normalize(0,100)
    for i,(ax,target,label) in enumerate(zip(axes,TARGETS,TARGET_LABELS)):
        polygon_values(ax,p['gain_minutes_'+target],norm=norm)
        ids={int(j) for text in selected[selected.target==target].selected_ids for j in text.split(',')}
        venue_geo[venue_geo.objectid.isin(ids)].plot(ax=ax,facecolor=ORANGE,edgecolor='black',linewidth=.35,markersize=13,zorder=12)
        panel(ax,f'{chr(97+i)}  {label}')
    colorbar(fig,axes,COOL,norm,[0,25,50,75,100],'Additional potential service (min per hot day)')
    save(fig,19,'equal_budget_policy_gain_maps','同一场所小时预算下的三种空间配置','policy gain choropleth',3,
         '三幅均为冻结社会优先规则的新增确定潜在服务分钟数，按18个高温日平均，共用0至100分钟色阶。'
         '每个方案均720额外场所小时；橙点表示至少一个星期规则曾选中的场所，不等于每天延时，也不是人口数量。'
         '白色零增量完整保留，颜色不表示实际停留或出行。原探索性标准贪心配置不重选，三方案各3个人群目标共9项总量已逐项核回。'+CREDITS)


def redistribution():
    fig,axes=plt.subplots(1,4,figsize=(12.8,3.58))
    fig.subplots_adjust(left=.005,right=.995,bottom=.231,top=.912,wspace=.024)
    norm=SymLogNorm(linthresh=1,vmin=-100,vmax=100,base=10)
    out=p[['code']].copy()
    for col,target in enumerate(TARGETS[1:]):
        v=p['gain_minutes_'+target]-p.gain_minutes_all_residents
        out['delta_minutes_'+target]=v
        for detail,extent in enumerate((EXTENT,CENTRAL)):
            index=2*detail+col
            ax=axes[index]
            polygon_values(ax,v,DIVERGE,norm,extent,5000 if detail else 10000)
            label=['Age priority','Deprivation priority'][col]
            ax.set_title(f'{chr(97+index)}  {label}'+(' detail' if detail else ''),loc='left',fontsize=13,pad=4)
            if not detail:
                xmin,xmax,ymin,ymax=CENTRAL
                ax.add_patch(Rectangle((xmin,ymin),xmax-xmin,ymax-ymin,fill=False,edgecolor='black',lw=.65,ls='--',zorder=21))
    cb=fig.colorbar(plt.cm.ScalarMappable(norm=norm,cmap=DIVERGE),
                    cax=fig.add_axes([.225,.147,.55,.038]),orientation='horizontal',
                    ticks=[-100,-10,-1,0,1,10,100])
    cb.ax.xaxis.set_major_formatter(s.FuncFormatter(lambda v,pos: f'{int(v):d}'))
    cb.ax.tick_params(pad=2,length=3)
    cb.set_label('Difference from population priority (min per hot day)',labelpad=1)
    assert len(axes)==4 and len({round(ax.get_position().y1,4) for ax in axes})==1
    data('20_neighbourhood_redistribution',out)
    save(fig,20,'priority_redistribution_difference_maps','替代社会优先方案的空间得失','diverging difference map',4,
         '四幅地图沿一行自左至右依次为全伦敦年龄优先、全伦敦贫困地区优先、中心区年龄优先、中心区贫困地区优先，均以总人口优先为基准。'
         '共享正负100分钟对称对数色阶，中心正负1分钟为线性区；图例显示非等距数值，避免把色差误读为线性效应。'
         '紫蓝为较少、黄橙为较多、白为准确零。所有负值和零值保留，不能只看受益区。'
         '比较的是固定方案每日平均新增潜在服务时间，非整体服务时长变化，也不是政策实施后的因果结果。'+CREDITS)


def daily_retreat():
    colors=['#f7f7f7',ORANGE,GOLD,TEAL]
    fig,axes=plt.subplots(1,3,figsize=(15.0,4.8),layout='constrained')
    out=p[['code']].copy()
    for i,(ax,hour) in enumerate(zip(axes,[12,16,20])):
        slot=int(np.flatnonzero(schedule['slots']==hour*60)[0])
        state=np.select([~reach.any(axis=1),lo[2,:,slot],hi[2,:,slot]],[0,3,2],default=1)
        polygon_values(ax,state,ListedColormap(colors),BoundaryNorm(np.arange(-.5,4),4))
        panel(ax,f'{chr(97+i)}  Wednesday {hour:02d}')
        out[f'wednesday_{hour:02d}']=state
    fig.legend(handles=[Patch(facecolor=c,edgecolor='black',lw=.3,label=label)
                        for c,label in zip(colors,['Outside','Closed','Uncertain','Open'])],loc='outside lower center',ncol=4)
    data('21_wednesday_retreat_states',out)
    save(fig,21,'wednesday_service_retreat_maps','周三日内公布服务范围的退缩','categorical time slice map',3,
         '三幅同型类别地图，固定周三12、16、20时的15分钟时段：原1km内无登记点为Outside，静态可达但确定无点开放为Closed，'
         '可能有点开放但不能确认开放为Uncertain，至少一点确定公布开放为Open。时点为解释性预定展示，不是挑选最大差异。'
         '类别根据完整上下界直接计算，未知星期未当作关闭；表达周历公布时段，不是某个具体周三实际履约。'+CREDITS)


def deficit_hexagons():
    fig,axes=plt.subplots(1,3,figsize=(15.0,5.0),layout='constrained')
    norm=LogNorm(100,100000)
    records=[]
    for i,(ax,group,label) in enumerate(zip(axes,['population','older65','deprived20'],['All residents','Age 65+','Deprived areas'])):
        base(ax)
        values=p[group]*(1-p.hot_lower)
        h=ax.hexbin(p.x,p.y,C=values,reduce_C_function=np.sum,gridsize=(31,25),extent=EXTENT,
                    mincnt=0,cmap=COOL,norm=norm,edgecolors='white',linewidths=.35,zorder=3)
        # Zero and out-of-range values remain in the export; only colour saturates.
        positions=h.get_offsets();masses=np.asarray(h.get_array())
        assert np.isclose(masses.sum(),values.sum(),atol=1e-6)
        for (x,y),value in zip(positions,masses):records.append(dict(group=group,x=float(x),y=float(y),resident_equivalent=float(value)))
        finish(ax);panel(ax,f'{chr(97+i)}  {label}')
    colorbar(fig,axes,COOL,norm,[100,1000,10000,100000],'Unavailable resident equivalents',shrink=.55)
    data('22_hex_deficit_masses',pd.DataFrame(records))
    save(fig,22,'population_weighted_service_deficit_hexmaps','不同社会群体的空间加权服务缺口','equal area hexagonal map',3,
         '三幅均把原LSOA人口加权点聚合为同一EPSG27700规则六边形，颜色为该人群人口乘高温时段未确定覆盖比例的合计。'
         '可理解为126高温小时平均的未确定覆盖居民当量，不是独特受灾人数、实际服务拒绝或个体风险。'
         '三个群体使用同一对数色阶，100以下与10万以上只色彩饱和，零质量格不着色，完整值导出。'
         '每张地图聚合前后人口当量逐项守恒；没有空间插值或随机添加居民。群体可重叠，不能相加。'+CREDITS)


def park_bivariate():
    cfg=V1/'protocol/protocol_v1.json';s.SOURCES.add(cfg)
    cities=json.loads(cfg.read_text())['cities']
    thermal=[]
    for city in cities:
        rows=[read(path,usecols=['city','date','park_id','pci_500_q0'])
              for path in sorted((V1/'data/derived/zonal_v2').glob(city['id']+'_*.csv'))]
        frame=pd.concat(rows,ignore_index=True)
        assert not frame.duplicated(['date','park_id']).any()
        n_dates=frame.date.nunique()
        f=frame.groupby('park_id').agg(median_contrast=('pci_500_q0','median'),valid_dates=('pci_500_q0','count')).reset_index()
        f['extracted_dates']=n_dates;f['valid_fraction']=f.valid_dates/n_dates;f['city']=city['id'];thermal.append(f)
    thermal=pd.concat(thermal,ignore_index=True)
    good=thermal.median_contrast.notna()
    xbreak=np.quantile(thermal.loc[good,'median_contrast'],[1/3,2/3])
    ybreak=np.quantile(thermal.loc[good,'valid_fraction'],[1/3,2/3])
    assert xbreak[0]<xbreak[1] and ybreak[0]<ybreak[1]
    fig,axes=plt.subplots(2,3,figsize=(13.7,9.9))
    fig.subplots_adjust(left=.01,right=.99,top=.985,bottom=.19,wspace=.025,hspace=.05)
    exports=[]
    for i,(ax,city) in enumerate(zip(axes.flat,cities)):
        crs=32600+int((city['lon']+180)//6)+1
        raster_path=V1/'data/raw/worldpop_chn_2025_1km.tif';s.SOURCES.add(raster_path)
        with rasterio.open(raster_path) as src:
            window=from_bounds(*city['bbox'],src.transform).round_offsets().round_lengths()
            population=src.read(1,window=window);transform=src.window_transform(window)
        rr,cc=np.meshgrid(np.arange(population.shape[0]+1),np.arange(population.shape[1]+1),indexing='ij')
        gx,gy=Transformer.from_crs(4326,crs,always_xy=True).transform(transform.c+transform.a*cc,transform.f+transform.e*rr)
        context=LinearSegmentedColormap.from_list('population_context',['white','#f4f4f4','#dedede'])
        ax.pcolormesh(gx,gy,np.ma.masked_where(~np.isfinite(population)|(population<=0),population),
                      cmap=context,norm=LogNorm(1,30000),shading='flat',rasterized=True,zorder=0)
        parks=geo(V1/'data/derived'/f'{city["id"]}_parks.geojson').to_crs(crs)
        f=parks.merge(thermal[thermal.city==city['id']].drop(columns='city'),on='park_id',how='left',validate='one_to_one')
        assert len(f)==40
        footprint=f.geometry.buffer(1250)
        footprint.plot(ax=ax,color=TEAL,alpha=.10,edgecolor=TEAL,linewidth=.25)
        f.plot(ax=ax,color='white',edgecolor='black',linewidth=.4,zorder=3)
        x=np.searchsorted(xbreak,f.median_contrast,side='left');y=np.searchsorted(ybreak,f.valid_fraction,side='left')
        classes=y*3+x
        colors=bivariate_palette()[classes.clip(0,8)]
        missing=f.median_contrast.isna().to_numpy();colors[missing]=to_rgb('#ffffff')
        centers=f.geometry.centroid
        ax.scatter(centers.x,centers.y,s=43,c=colors,edgecolor='black',linewidth=.45,zorder=4)
        origins=geo(V1/'data/derived'/f'{city["id"]}_origins.parquet').to_crs(crs)
        xmin,ymin,xmax,ymax=origins.total_bounds
        assert np.allclose(population[np.isfinite(population)&(population>0)],origins.population_estimate)
        bx0,by0,bx1,by1=footprint.total_bounds
        xmin,ymin,xmax,ymax=min(xmin,bx0),min(ymin,by0),max(xmax,bx1),max(ymax,by1)
        ax.set(xlim=(xmin-500,xmax+500),ylim=(ymin-500,ymax+500),aspect='equal');ax.set_axis_off()
        assert centers.x.between(xmin,xmax).all() and centers.y.between(ymin,ymax).all()
        ax.add_patch(Rectangle((xmin+400,ymin+100),6200,2600,facecolor='white',edgecolor='none',alpha=.95,zorder=20))
        ax.plot([xmin+1000,xmin+6000],[ymin+800]*2,color='black',lw=1.2,zorder=21)
        ax.text(xmin+3500,ymin+1250,'5 km',ha='center',fontsize=9,color='black',zorder=22)
        panel(ax,f'{chr(97+i)}  {city["name"]}')
        row=f[['park_id','median_contrast','valid_dates','extracted_dates','valid_fraction']].copy()
        row['city']=city['id'];row['contrast_class']=x;row['support_class']=y;row['colour_class']=classes
        row['missing_contrast']=missing;row['contrast_lower']=xbreak[0];row['contrast_upper']=xbreak[1]
        row['support_lower']=ybreak[0];row['support_upper']=ybreak[1];exports.append(row)
    bivariate_key(fig,'Thermal contrast','Valid date share',(.81,.025,.12,.12))
    fig.legend(handles=[Patch(facecolor=TEAL,alpha=.1,edgecolor=TEAL,label='1250 m envelope'),
                        Line2D([],[],marker='o',mfc='white',mec='black',ls='none',label='Missing contrast')],
               loc='lower left',bbox_to_anchor=(.08,.065),ncol=2)
    data('23_park_bivariate_values',pd.concat(exports,ignore_index=True))
    save(fig,23,'six_city_park_cooling_support_maps','六城公园降温代理与观测支持的双变量地图','bivariate park symbol map',6,
         '六个子图均为同型公园地图，完整40候选公园各一个等面积定位符号，圆面积不代表公园面积或人口。'
         '双变量横向为该公园全部2022至2026已有q0温差的中位数，纵向为非缺失q0日期占已提取目录日期的比例。'
         '共用全部城市的三分位界，并列不拆开；数值与负温差、样本支持数完整导出。缺失中位数为空心白符号，未删公园。'
         '浅青为实际公园边界的1250m几何包络，不是已核实的公园使用范围或步行等时圈。'
         '浅灰底为原WorldPop2025人口栅格，仅提供城市空间背景；不做插值，范围外保持空白。图幅包括完整公园和包络，不裁掉边缘候选。'
         '地图仅属已有候选框架的探索性地表温差描述，不推断人体降温；不同公园重复日期不是独立重复。'
         '©OpenStreetMap contributors及Overture Maps Foundation2026-11-18，ODbL；WorldPop R2025A CC BY4；USGS Landsat Collection2无使用限制。')


def main():
    for draw in [service_landscape,reliability_bounds,social_bivariate,policy_geography,redistribution,
                 daily_retreat,deficit_hexagons,park_bivariate]:
        draw()
    (ROOT/'logs/figure_catalogue.json').write_text(json.dumps(s.CATALOGUE,ensure_ascii=False,indent=2),encoding='utf-8')
    manifests=[dict(path=path.relative_to(PROJECT).as_posix(),bytes=path.stat().st_size,
                    sha256=hashlib.sha256(path.read_bytes()).hexdigest()) for path in sorted(s.SOURCES)]
    pd.DataFrame(manifests).to_csv(ROOT/'logs/source_manifest.csv',index=False)
    points=gpd.points_from_xy(lsoa.x,lsoa.y,crs=27700)
    outside=~shapely.covers(lsoa.geometry.to_numpy(),points)
    log=dict(lsoa=4994,boroughs=33,population=int(p.population.sum()),hot_hours=126,hot_dates=18,
             centroid_outside_generalised_polygon=int(outside.sum()),
             max_point_boundary_distance_m=float(shapely.distance(lsoa.geometry.to_numpy(),points).max()),
             original_coordinates_preserved=True,original_nine_policy_totals_reconstructed=True,
             no_model_refit=True,figures=len(s.CATALOGUE))
    (ROOT/'logs/cartographic_data_checks.json').write_text(json.dumps(log,ensure_ascii=False,indent=2),encoding='utf-8')
    assert len(s.CATALOGUE)==8
    print('Completed eight geographic figures',flush=True)


if __name__=='__main__':
    main()
