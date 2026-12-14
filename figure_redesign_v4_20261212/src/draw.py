"""Redraw fixed research results with homogeneous panels and embedded Times New Roman."""
import hashlib
import itertools
import json
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
(ROOT / 'logs').mkdir(parents=True, exist_ok=True)
(ROOT / 'work').mkdir(parents=True, exist_ok=True)
(ROOT / 'figures').mkdir(parents=True, exist_ok=True)

PROJECT = ROOT.parent
for name in ['TEMP', 'TMP', 'MPLCONFIGDIR']:
    os.environ[name] = str(ROOT / 'work')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, LogNorm, SymLogNorm, to_rgba
from matplotlib.collections import PatchCollection
from matplotlib.lines import Line2D
from matplotlib.path import Path as MPath
from matplotlib.patches import PathPatch, Rectangle, Wedge, Patch
from matplotlib.text import Text
from matplotlib.ticker import FuncFormatter, MaxNLocator
import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import from_bounds
from pyproj import Transformer
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import cdist
from scipy.stats import gaussian_kde

V1 = PROJECT / 'research_v1_20261212'
V2 = PROJECT / 'research_v2_20261212'
V3 = PROJECT / 'research_v3_20261212'
SOURCES, CATALOGUE = set(), []
PALETTE = json.loads((ROOT / 'inputs/palette.json').read_text())['sampled_swatch_colors']
RED, ORANGE, OCHRE, GOLD, YELLOW, PURPLE, BLUE, TEAL, GREEN, LIME = PALETTE
COOL = LinearSegmentedColormap.from_list('reference_cool', ['white', BLUE, PURPLE])
WARM = LinearSegmentedColormap.from_list('reference_warm', ['white', YELLOW, ORANGE, RED])
DIVERGE = LinearSegmentedColormap.from_list('reference_diverging', [PURPLE, BLUE, 'white', GOLD, RED])
CITIES = ['beijing', 'tianjin', 'shanghai', 'nanjing', 'wuhan', 'guangzhou']
NAMES = dict(zip(CITIES, ['Beijing', 'Tianjin', 'Shanghai', 'Nanjing', 'Wuhan', 'Guangzhou']))
NAMES['beijingdense'] = 'Beijing dense'
for file in ['times.ttf', 'timesbd.ttf', 'timesi.ttf', 'timesbi.ttf']:
    if Path('C:/Windows/Fonts/' + file).is_file():
        fm.fontManager.addfont('C:/Windows/Fonts/' + file)
plt.rcParams.update({'font.family': 'Times New Roman', 'font.size': 11,
    'text.color': 'black', 'axes.labelcolor': 'black', 'axes.titlecolor': 'black',
    'xtick.color': 'black', 'ytick.color': 'black', 'axes.edgecolor': 'black',
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.linewidth': .65, 'axes.titleweight': 'normal', 'axes.titlesize': 12,
    'legend.frameon': False, 'legend.fontsize': 10, 'legend.labelcolor': 'black',
    'figure.facecolor': 'white', 'axes.facecolor': 'white', 'savefig.facecolor': 'white',
    'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'path',
    'axes.formatter.useoffset': False, 'mathtext.fontset': 'custom',
    'mathtext.rm': 'Times New Roman', 'mathtext.it': 'Times New Roman:italic',
    'mathtext.bf': 'Times New Roman:bold'})


def read(path, **kwargs):
    path = Path(path)
    SOURCES.add(path)
    return pd.read_csv(path, **kwargs)


def geo(path, **kwargs):
    path = Path(path)
    SOURCES.add(path)
    return gpd.read_parquet(path, **kwargs) if path.suffix == '.parquet' else gpd.read_file(path, **kwargs)


def results(version, name):
    return read(version / 'results' / f'{name}.csv')


def data(name, frame):
    frame.to_csv(ROOT / 'data' / f'{name}.csv', index=False, encoding='utf-8-sig')


def panel(ax, text):
    ax.text(.015, .985, text, transform=ax.transAxes, va='top', ha='left', fontsize=13,
            color='black', bbox={'facecolor': 'white', 'edgecolor': 'none', 'pad': 2, 'alpha': .9}, zorder=20)


def integers(ax, which='both'):
    if which in ['both', 'x']:
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    if which in ['both', 'y']:
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))


def save(fig, ident, slug, title, kind, panels, caption):
    fig.canvas.draw()
    labels = []
    fonts = set()
    for obj in fig.findobj(Text):
        if not obj.get_visible() or not obj.get_text().strip():
            continue
        s = obj.get_text()
        assert not re.search(r'[|·•]', s), (ident, s)
        assert to_rgba(obj.get_color())[:3] in [(0., 0., 0.), (1., 1., 1.)], (ident, s, obj.get_color())
        font = fm.findfont(obj.get_fontproperties(), fallback_to_default=False)
        assert Path(font).name.lower() in ['times.ttf', 'timesbd.ttf', 'timesi.ttf', 'timesbi.ttf'], (ident, font)
        fonts.add(Path(font).name)
        labels.append(s)
    stem = f'{ident:02d}_{slug}'
    for suffix in ['pdf', 'svg', 'png']:
        opts = {'dpi': 360} if suffix == 'png' else {}
        opts['metadata'] = ({'Subject': caption, 'Creator': 'Matplotlib'} if suffix == 'pdf'
                            else {'Description': caption})
        fig.savefig(ROOT / 'figures' / f'{stem}.{suffix}', bbox_inches='tight', pad_inches=.08, **opts)
    (ROOT / 'figures' / f'{stem}.txt').write_text(caption, encoding='utf-8')
    CATALOGUE.append(dict(id=ident, stem=stem, title=title, kind=kind, panel_kinds=[kind]*panels,
                          caption=caption, fonts=sorted(fonts), visible_labels=labels))
    plt.close(fig)
    print(f'Saved {stem}', flush=True)


def park_maps():
    cfg = V1 / 'protocol/protocol_v1.json'
    SOURCES.add(cfg)
    cities = json.loads(cfg.read_text())['cities']
    fig, axes = plt.subplots(2, 3, figsize=(12.8, 8.2), layout='constrained')
    all_values = []
    for n, (ax, city) in enumerate(zip(axes.flat, cities)):
        name = city['id']
        crs = 32600+int((city['lon']+180)//6)+1
        p = geo(V1 / 'data/derived' / f'{name}_parks.geojson').to_crs(crs)
        origins = geo(V1 / 'data/derived' / f'{name}_origins.parquet')
        raster_path = V1 / 'data/raw/worldpop_chn_2025_1km.tif'
        SOURCES.add(raster_path)
        with rasterio.open(raster_path) as src:
            window = from_bounds(*city['bbox'], src.transform).round_offsets().round_lengths()
            population = src.read(1, window=window)
            transform = src.window_transform(window)
        valid = np.isfinite(population) & (population > 0)
        assert np.allclose(population[valid], origins.population_estimate)
        row, col = np.where(valid)
        cx, cy = rasterio.transform.xy(transform, row, col, offset='center')
        assert np.allclose(cx, origins.geometry.x) and np.allclose(cy, origins.geometry.y)
        rr, cc = np.meshgrid(np.arange(population.shape[0]+1), np.arange(population.shape[1]+1), indexing='ij')
        lon = transform.c + transform.a*cc
        lat = transform.f + transform.e*rr
        gx, gy = Transformer.from_crs(4326, crs, always_xy=True).transform(lon, lat)
        ax.pcolormesh(gx, gy, np.ma.masked_where(~valid, population), shading='flat',
                      cmap=COOL, norm=LogNorm(vmin=1, vmax=30000), rasterized=True,
                      edgecolors='none', zorder=1)
        origins = origins.to_crs(crs)
        x, y = origins.geometry.x, origins.geometry.y
        p.plot(ax=ax, color=GREEN, edgecolor='black', linewidth=.2, zorder=3)
        xmin, xmax, ymin, ymax = x.min(), x.max(), y.min(), y.max()
        ax.set(xlim=(xmin-500, xmax+500), ylim=(ymin-500, ymax+500), aspect='equal')
        ax.set_axis_off()
        panel(ax, f'{chr(97+n)}  {city["name"]}')
        xx, yy = xmin+1500, ymin+1500
        ax.plot([xx, xx+5000], [yy, yy], color='black', lw=1.2)
        ax.text(xx+2500, yy+400, '5 km', ha='center', fontsize=9)
        all_values.append(dict(city=name, candidate_parks=len(p), population_cells=len(origins)))
    sm = plt.cm.ScalarMappable(norm=LogNorm(vmin=1, vmax=30000), cmap=COOL)
    cb = fig.colorbar(sm, ax=list(axes.flat), shrink=.52, aspect=35, orientation='horizontal', pad=.015,
                      ticks=[10, 100, 1000, 10000])
    cb.ax.xaxis.set_major_formatter(FuncFormatter(lambda v, pos: f'{int(v):d}'))
    cb.set_label('Modelled population per cell')
    data('01_map_inventory', pd.DataFrame(all_values))
    save(fig, 1, 'six_city_park_maps', '六城公园与人口空间背景', 'map', 6,
         '六个预定城市研究窗口，40个几何候选公园；绿色为公园，背景逐格显示WorldPop2025原始人口单元，不进行空间插值或平滑。绘图前核验正值栅格与冻结分析格点逐项一致。固定颜色范围1至30000，超过上限仅颜色饱和。窗口不是完整行政城市。公园©OpenStreetMap contributors及Overture Maps Foundation2026-11-18，ODbL；人口WorldPop R2025A，CC BY4。图形重绘未改变任何候选或分析结果。')


def thermal_ridges():
    rows = []
    for name in CITIES:
        for p in sorted((V1 / 'data/derived/zonal_v2').glob(f'{name}_*.csv')):
            rows.append(read(p, usecols=['city', 'date', 'park_id', 'pci_500_q0']))
    frame = pd.concat(rows, ignore_index=True).dropna(subset=['pci_500_q0'])
    frame['year'] = frame.date.str[:4].astype(int)
    data('02_thermal_values', frame)
    lo, hi = np.floor(frame.pci_500_q0.min()), np.ceil(frame.pci_500_q0.max())
    grid = np.linspace(lo, hi, 650)
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 7.3), sharex=True, sharey=True, layout='constrained')
    groups = [frame[frame.year <= 2024], frame[frame.year >= 2025]]
    densities = {}
    for a, sub in enumerate(groups):
        for city in CITIES:
            v = sub.loc[sub.city == city, 'pci_500_q0'].to_numpy()
            if len(v) >= 5 and np.std(v) >= 1e-10:
                densities[a, city] = np.exp(-.5*((grid[:, None]-v[None, :])/.6)**2).mean(axis=1)/(.6*np.sqrt(2*np.pi))
    density_scale = .84/max(d.max() for d in densities.values())
    for a, (ax, sub, title) in enumerate(zip(axes, groups, ['a  2022 to 2024', 'b  2025 to 2026'])):
        for i, city in enumerate(CITIES):
            v = sub.loc[sub.city == city, 'pci_500_q0'].to_numpy()
            if len(v) < 5 or np.std(v) < 1e-10:
                ax.text(0, i+.13, 'Insufficient data', fontsize=9)
                continue
            density = densities[a, city]
            ax.fill_between(grid, i, i+density_scale*density, color=[PURPLE, BLUE, TEAL, GREEN, GOLD, ORANGE][i], alpha=.8, linewidth=0)
            ax.plot(grid, i+density_scale*density, color='black', lw=.55)
            ax.plot(np.quantile(v, [.25, .75]), [i+.025]*2, color='black', lw=1.5)
        ax.set(yticks=range(6), yticklabels=[NAMES[c] for c in CITIES], xlabel='Surface temperature contrast (C)',
               ylim=(-.1, 6.0), xlim=(lo, hi))
        ax.axvline(0, color='black', lw=.6, ls='--', alpha=.5)
        panel(ax, title)
        ax.spines[['left', 'right', 'top']].set_visible(False)
        integers(ax, 'x')
    save(fig, 2, 'thermal_ridge_distributions', '公园地表温差分布', 'ridgeline', 2,
         '严格保留已有q0有效公园日期及负温差，不以全20公园共同完整作为门槛。曲线为固定0.6C带宽的描述性高斯核，全部山脊共用同一高度缩放因子，横向覆盖全部观察值范围，非置信区间；底部短线为观察四分位距。2022至2024与2025至2026分开，同一公园重复日期不作为独立重复。温差为参考区地表温度减公园地表温度，不是人体降温。原值另存data/02_thermal_values.csv。')


def spatial_dependence():
    pairs = pd.concat([results(V1, 'pair_covariance_decomposition'), results(V1, 'dense_pair_covariance_decomposition')])
    show = ['beijing', 'tianjin', 'shanghai', 'nanjing', 'wuhan', 'beijingdense']
    frame = pairs[pairs.city.isin(show)].dropna(subset=['pci_correlation', 'centroid_distance_m'])
    data('03_spatial_correlations', frame)
    fig, axes = plt.subplots(2, 3, figsize=(12.8, 7.6), sharex=True, sharey=True, layout='constrained')
    mappables = []
    xmax = float(np.ceil(frame.centroid_distance_m.max()/10000)*10)
    for i, (ax, city) in enumerate(zip(axes.flat, show)):
        g = frame[frame.city == city]
        h = ax.hexbin(g.centroid_distance_m/1000, g.pci_correlation*100, gridsize=(18, 14), mincnt=1,
                      extent=(0, xmax, -100, 100), cmap=COOL, norm=LogNorm(vmin=1, vmax=50), linewidths=.12, edgecolors='white')
        mappables.append(h)
        ax.axhline(0, color='black', lw=.6, alpha=.4)
        ax.set(xlim=(0, xmax), ylim=(-100, 100), xlabel='Distance (km)' if i >= 3 else '',
               ylabel='Correlation times 100' if i % 3 == 0 else '')
        ax.set_yticks([-100, -50, 0, 50, 100])
        panel(ax, f'{chr(97+i)}  {NAMES[city]}')
        integers(ax, 'x')
    cb = fig.colorbar(mappables[0], ax=list(axes.flat), shrink=.8, aspect=35, ticks=[1, 2, 5, 10, 20, 50])
    cb.ax.yaxis.set_major_formatter(FuncFormatter(lambda v, pos: f'{int(v):d}'))
    cb.set_label('Park pairs per cell')
    save(fig, 3, 'distance_correlation_hexagons', '空间距离与公园温差相关性', 'hexbin', 6,
         '逐对公园的原始PCI相关与质心距离，沿用原结果至少8个共同有效日期条件。每六边形为真实公园对数，颜色为对数刻度，50对以上颜色饱和；公园对并非独立样本。天气残差相关字段全部缺失，故不画虚假的调整分布。广州仅1对，不绘二维密度；其他图保留广州。北京补充框架含重复公园，不当独立城市。没有因果归因或显著性判断。')


def ribbon(ax, x0, x1, source, target, color, alpha=.75):
    y0, y1 = source
    z0, z1 = target
    mid = (x0+x1)/2
    verts = [(x0,y0),(mid,y0),(mid,z0),(x1,z0),(x1,z1),(mid,z1),(mid,y1),(x0,y1),(x0,y0)]
    codes = [MPath.MOVETO]+[MPath.CURVE4]*3+[MPath.LINETO]+[MPath.CURVE4]*3+[MPath.CLOSEPOLY]
    ax.add_patch(PathPatch(MPath(verts,codes),facecolor=color,edgecolor='white',lw=.35,alpha=alpha))


def information_flows():
    f = results(V2, 'date_observability')
    f = f[f.threshold_c == 1].groupby('city', as_index=False).agg(global_known=('global_core_complete', 'mean'), local_known=('identified_fraction_within_reachable', 'mean'))
    data('04_information_transitions', f)
    fig, axes = plt.subplots(2, 3, figsize=(12.8, 7.0), layout='constrained')
    for i, (ax, city) in enumerate(zip(axes.flat, CITIES)):
        row = f.set_index('city').loc[city]
        g, loc = float(row.global_known), float(row.local_known)
        assert 0 <= g <= loc+1e-8 <= 1+1e-8
        # Source order differs from target order, but the three transition masses are exact.
        ribbon(ax, .08, .92, (0, g), (1.1-loc, 1.1-loc+g), PURPLE)
        ribbon(ax, .08, .92, (g+.1, loc+.1), (1.1-loc+g, 1.1), TEAL)
        ribbon(ax, .08, .92, (loc+.1, 1.1), (0, 1-loc), GOLD, .65)
        for x, y, h, color in [(.05,0,g,PURPLE),(.05,g+.1,1-g,GOLD),(.92,0,1-loc,GOLD),(.92,1.1-loc,loc,TEAL)]:
            ax.add_patch(Rectangle((x,y), .03,h, facecolor=color, edgecolor='black', lw=.4))
        ax.set(xlim=(0,1), ylim=(-.12,1.35))
        ax.set_axis_off()
        panel(ax, f'{chr(97+i)}  {NAMES[city]}')
        ax.text(.06,-.05,f'Global {g*100:.0f}%',ha='left',fontsize=10)
        ax.text(.95,-.05,f'Local {loc*100:.0f}%',ha='right',fontsize=10)
    fig.legend(handles=[Patch(facecolor=PURPLE,label='Retained'),Patch(facecolor=TEAL,label='Recovered'),Patch(facecolor=GOLD,label='Unidentified')],
               loc='outside lower center', ncol=3)
    save(fig, 4, 'local_information_flows', '局地观测挽回的信息机会', 'alluvial', 6,
         '流带单位为固定可达人口乘目录日期的机会比例；紫色是原全局完整病例已识别，青色是局地规则额外识别，黄色仍未知。流带准确守恒，非人员移动或公园使用。源列和目标列的节点顺序为排版选择。局地识别不填补任何温度，也不证明所有热事件可观测。广州无全局共同日期仍有局地信息，完整保留。')


def decision_tiles():
    f = results(V2, 'paired_continuous_differences')
    split_order = f[['city','split']].drop_duplicates().sort_values(['city','split']).reset_index(drop=True)
    comparisons = [('joint','static'),('joint','mean'),('joint','independent'),('joint_lower_tail','joint')]
    columns = ['Joint minus spatial','Joint minus mean','Joint minus independent','Tail minus joint']
    matrices = []
    records = []
    for outcome in ['mean_difference_c','lower_tail_difference_c']:
        matrix = np.full((len(split_order),4),np.nan)
        for i, r in enumerate(split_order.itertuples()):
            sub = f[(f.city==r.city)&(f.split==r.split)]
            for j,(target,baseline) in enumerate(comparisons):
                match=sub[(sub.target==target)&(sub.baseline==baseline)]
                assert len(match)==1
                matrix[i,j]=match[outcome].iloc[0]*1000
                records.append(dict(city=r.city,split=r.split,outcome=outcome,target=target,baseline=baseline,difference_mK=matrix[i,j]))
        matrices.append(matrix)
    data('05_all_continuous_decisions',pd.DataFrame(records))
    bound=max(1.,float(max(np.nanmax(np.abs(m)) for m in matrices)))
    norm=SymLogNorm(linthresh=1,linscale=1,vmin=-bound,vmax=bound,base=10)
    fig,axes=plt.subplots(1,2,figsize=(11.7,11.0),sharey=True,layout='constrained')
    short={'beijing':'BJ','beijingdense':'BJ dense','tianjin':'TJ','shanghai':'SH','nanjing':'NJ','wuhan':'WH'}
    labels=[]
    for r in split_order.itertuples():
        year=re.search(r'20\d\d',r.split).group()
        code='F' if r.split.startswith('forward') else ('R' if r.split.startswith('replay') else 'L')
        labels.append(f'{short[r.city]} {year} {code}')
    for i,(ax,m,title) in enumerate(zip(axes,matrices,['a  Mean service','b  Lower tail service'])):
        im=ax.imshow(m,cmap=DIVERGE,norm=norm,aspect='auto',interpolation='none')
        ax.set(xticks=range(4),xticklabels=columns,yticks=range(len(labels)),yticklabels=labels)
        ax.tick_params(axis='x',rotation=55,labelsize=9)
        ax.tick_params(axis='y',labelsize=9,length=0)
        for edge in np.flatnonzero(split_order.city.to_numpy()[1:]!=split_order.city.to_numpy()[:-1]):
            ax.axhline(edge+.5,color='black',lw=.6)
        ax.set_title(title,loc='left',pad=6)
        ax.set_xticks(np.arange(-.5,4,1),minor=True)
        ax.grid(which='minor',axis='x',color='white',lw=.8)
        ax.tick_params(which='minor',length=0)
    ticks=[v for v in [-1000,-100,-10,-1,0,1,10,100,1000] if -bound<=v<=bound]
    cb=fig.colorbar(im,ax=list(axes),shrink=.55,aspect=36,ticks=ticks,pad=.02)
    cb.ax.yaxis.set_major_formatter(FuncFormatter(lambda v,pos:f'{int(v):d}'))
    cb.set_label('Temperature contrast difference (mK proxy)')
    save(fig,5,'all_split_decision_tiles','35个划分的全部真实增量与损失','matrix',2,
         '完整35个共享数据划分，4项预定比较及均值/最低25%服务两个结果，不删除零值或负值。F为2025前向，R为已看过的2026回放，L为逐年留出探索；不是35次独立重复。色值以mK代理呈现，采用1mK线性中心的对称对数色标以同时显示小值和大值，白色准确表示零；没有把色彩面积当线性效应。原单位C，1C温差等于1000mK；不是实际人体降温。')


def joint_state_cubes():
    states=np.array(list(itertools.product([0,1],repeat=3)))
    xy=np.c_[states[:,0]+.42*states[:,2],states[:,1]+.32*states[:,2]]
    probabilities=[np.where(states.sum(axis=1)%2==0,.25,0),np.ones(8)/8,np.where(states.sum(axis=1)%2==1,.25,0)]
    fig,axes=plt.subplots(1,3,figsize=(12.8,4.2),layout='constrained')
    records=[]
    for i,(ax,p,label,color) in enumerate(zip(axes,probabilities,['Even parity','Independent','Odd parity'],[PURPLE,BLUE,TEAL])):
        for j in range(8):
            for k in range(j+1,8):
                if np.abs(states[j]-states[k]).sum()==1:
                    ax.plot(xy[[j,k],0],xy[[j,k],1],color='black',lw=.6,alpha=.3,zorder=1)
        for j,(xx,yy) in enumerate(xy):
            if p[j]>0:
                ax.scatter(xx,yy,s=2700*p[j],color=RED if j==0 else color,edgecolors='black',lw=.6,zorder=3)
            else:
                ax.scatter(xx,yy,s=32,facecolor='white',edgecolor='black',lw=.5,zorder=3)
            ax.text(xx,yy-.13,''.join(states[j].astype(str)),ha='center',va='top',fontsize=10)
            records.append(dict(model=label,state=''.join(states[j].astype(str)),probability=float(p[j])))
        ax.set(xlim=(-.25,1.67),ylim=(-.25,1.65),aspect='equal')
        ax.set_axis_off()
        panel(ax,f'{chr(97+i)}  {label}')
        assert np.isclose(p.sum(),1)
        assert np.allclose(p@states,.5)
    data('06_exact_joint_states',pd.DataFrame(records))
    save(fig,6,'joint_probability_cubes','相同边际与两两相关并不确定联合保障','probability lattice',3,
         '精确三二元源理论反例，不是观测到的公园。8个立方体顶点对应000至111；实心节点面积正比概率，空心小标只定位零概率状态，红色000表示所有源失败。三模型各源成功率均1/2且两两协方差均0，但至少一个成功概率依次3/4、7/8、1。该已知概率构造不宣称数学原创。')


def missing_service_fans():
    fig,axes=plt.subplots(2,3,figsize=(12.8,7.3),sharey=True,layout='constrained')
    exports=[]
    for i,(ax,city) in enumerate(zip(axes.flat,CITIES)):
        f=results(V1,f'{city}_missingness_bounds')
        f=f[f.radius_m==1250].sort_values('date').copy()
        s=results(V1,f'{city}_spatial_selection_audit')
        reach=s[(s.inventory=='core20')&(s.radius_m==1250)].any_reachable_population_weight.iloc[0]
        f['lower_pct']=100*f.lower_available/reach
        f['upper_pct']=100*f.upper_available/reach
        assert f.upper_pct.max()<=100.00001
        # Use observed-date order with separate seasons, rather than stretching
        # observed bounds across unobserved winter months.
        ticks=[];labels=[];cursor=0
        for year,g in f.groupby(f.date.str[:4],sort=True):
            x=np.arange(len(g))+cursor
            xx=np.r_[x-.5,x[-1]+.5]
            ax.fill_between(xx,np.r_[g.lower_pct,g.lower_pct.iloc[-1]],np.r_[g.upper_pct,g.upper_pct.iloc[-1]],
                            step='post',color=GOLD,alpha=.62,linewidth=0)
            ax.step(xx,np.r_[g.lower_pct,g.lower_pct.iloc[-1]],where='post',color=PURPLE,lw=.8)
            ax.step(xx,np.r_[g.upper_pct,g.upper_pct.iloc[-1]],where='post',color=ORANGE,lw=.8)
            ticks.append(float(x.mean()));labels.append(year);cursor+=len(g)+2
        ax.set(ylim=(0,105),xlim=(-.7,cursor-2.3),ylabel='Possible availability (%)' if i%3==0 else '',
               xlabel='Catalogue date order' if i>=3 else '')
        ax.set_xticks(ticks,labels=labels)
        ax.tick_params(axis='x',labelsize=9)
        ax.set_yticks([0,25,50,75,100])
        panel(ax,f'{chr(97+i)}  {NAMES[city]}')
        exports.append(f)
    data('07_catalogue_service_bounds',pd.concat(exports,ignore_index=True))
    save(fig,7,'missing_service_fan_bounds','所有目录日期的服务缺失界','uncertainty fan',6,
         '原core20、1250m、1C温差门槛下的已知成功/可能成功界，统一除以本城市至少有一个核心公园可达的固定人口质量。黄色宽度代表未观测状态的不确定性，非置信区间。横轴为等间隔目录日期顺序，各年之间留白，横向宽度不表示日历持续时间；不把夏季观测界延伸到冬季，不插补日期间温度。每城市含多个目录日期，广州的宽界与其他负结果完整保留。')


_LONDON=None


def london_data():
    global _LONDON
    if _LONDON is not None:
        return _LONDON
    people=read(V3/'data/derived/lsoa2025_people.csv')
    venues=read(V3/'data/derived/venues.csv')
    path=V3/'data/derived/schedules.npz';SOURCES.add(path)
    schedule=np.load(path)
    lo,hi,ext=schedule['lower'],schedule['upper'],schedule['extension']
    weather=read(V3/'data/derived/weather_hourly.csv')
    hot=weather[(weather.year==2026)&~weather.bank_holiday&weather.hour.between(8,21)&(weather.temperature_2m>=28)]
    weights=np.zeros((7,56))
    for d in range(7):
        hours=hot[hot.weekday==d].groupby('hour').size()
        weights[d]=[hours.get(int(t//60),0)/4 for t in schedule['slots']]
    assert weights.sum()==126 and hot.date.nunique()==18
    reach=cdist(people[['x','y']],venues[['x','y']])<=1000
    cl=np.stack([reach@lo[:,d] for d in range(7)])
    cu=np.stack([reach@hi[:,d] for d in range(7)])
    people['static_reach']=reach.any(axis=1)
    people['hot_lower']=np.einsum('dns,ds->n',cl,weights)/weights.sum()
    people['hot_upper']=np.einsum('dns,ds->n',cu,weights)/weights.sum()
    selected=results(V3,'equity_selected_sites')
    check=results(V3,'equity_policy_tradeoffs')
    for target in ['all_residents','older65','deprived20_areas']:
        gain=np.zeros(len(people))
        for d in range(7):
            ids=selected[(selected.target==target)&(selected.weekday==d)].selected_ids.iloc[0]
            ix=np.flatnonzero(venues.objectid.isin([int(j) for j in ids.split(',')]))
            assert len(ix)==20
            add=reach[:,ix]@ext[ix,d]
            gain+=((add&~cu[d])*weights[d]).sum(axis=1)
        expected=check[(check.target==target)&(check.evaluated_group=='all_residents')].gain_lower.iloc[0]
        assert abs(float(gain@people.population.to_numpy())-expected)<1e-4
        people[f'gain_minutes_{target}']=gain/hot.date.nunique()*60
    data('london_fixed_policy_neighbourhoods',people)
    _LONDON=dict(people=people,venues=venues,lo=lo,hi=hi,ext=ext,weights=weights,selected=selected,hot=hot)
    return _LONDON


def london_maps():
    p=london_data()['people']
    b=geo(V3/'data/raw/london_boroughs.gpkg').to_crs(27700)
    values=[]
    for code,g in p.groupby('lad'):
        weight=g.population.to_numpy()
        values.append(dict(gss_code=code,static=100*np.average(g.static_reach,weights=weight),
            available=100*np.average(g.hot_lower,weights=weight)))
    values=pd.DataFrame(values)
    data('08_london_borough_coverage',values)
    b=b.merge(values,on='gss_code',validate='one_to_one')
    assert len(b)==33
    fig,axes=plt.subplots(1,2,figsize=(12.8,6.0),layout='constrained')
    for i,(ax,col,label) in enumerate(zip(axes,['static','available'],['a  Static reach','b  Hot hour availability'])):
        b.plot(ax=ax,column=col,cmap=COOL,vmin=0,vmax=100,edgecolor='black',linewidth=.4)
        ax.set_aspect('equal');ax.set_axis_off();panel(ax,label)
    cb=fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(0,100),cmap=COOL),ax=list(axes),shrink=.75,aspect=35,orientation='horizontal',pad=.01,ticks=[0,25,50,75,100])
    cb.set_label('Residents with potential access (%)')
    save(fig,8,'london_static_hot_choropleths','伦敦静态与高温时段覆盖','map',2,
         '两个子图均为同一33行政区及同一4994个LSOA人口加权点的居民加权覆盖，避免把不同空间单元硬并排。左为1km直线内至少一登记点；右为公布时段确定开放的2026高温人小时比例下界。固定2025年250点归档，不是2026真实营业；无登记不等于实际无资源。ONS mid2025人口于2026-12-01发布，2021人口加权点的公开图层于2026发布；©Crown/ONS/OS OGLv3。GLA不保证源数据质量或准确性。')


def polar_clocks():
    f=results(V3,'weekday_clock_profile')
    fig,axes=plt.subplots(1,3,figsize=(12.8,4.8),subplot_kw={'projection':'polar'},layout='constrained')
    for i,(ax,day,label) in enumerate(zip(axes,[2,5,6],['Wednesday','Saturday','Sunday'])):
        g=f[f.weekday==day].sort_values('minute')
        theta=g.minute.to_numpy()/1440*2*np.pi
        ax.set_theta_zero_location('N');ax.set_theta_direction(-1)
        ax.fill_between(theta,0,g.lower_coverage.to_numpy()*100,color=TEAL,alpha=.62)
        ax.fill_between(theta,g.lower_coverage.to_numpy()*100,g.upper_coverage.to_numpy()*100,color=GOLD,alpha=.64)
        ax.plot(theta,g.lower_coverage*100,color='black',lw=.65)
        edges=np.r_[theta,theta[-1]+2*np.pi/96]
        ring=ax.pcolormesh(edges,[108,117],g.test_heat_hours.to_numpy()[None,:],cmap=WARM,vmin=0,vmax=4,shading='flat',edgecolor='none')
        ax.set_ylim(0,120)
        ax.set_yticks([25,50,75,100],labels=['25','50','75','100'])
        ax.set_rlabel_position(22)
        ax.set_xticks(np.array([8,12,16,20])/24*2*np.pi,labels=['08','12','16','20'])
        ax.grid(color='black',alpha=.15,lw=.5)
        ax.spines['polar'].set_visible(False)
        ax.set_title(f'{chr(97+i)}  {label}',fontsize=13,pad=10)
    cb=fig.colorbar(ring,ax=list(axes),orientation='horizontal',shrink=.3,aspect=28,pad=.01,ticks=[0,2,4])
    cb.set_label('Hot hour occurrences')
    save(fig,9,'weekly_polar_service_clocks','周三与周末的服务时钟','polar clock',3,
         '三子图均为同型极坐标时钟。半径为原WorldPop可达人口的覆盖百分比；青色为确定开放，黄色为到可能开放上界的未知带。只显示已有08至22时段，不把空白夜间当已知关闭。外环为2026在相应星期/时刻的28C热小时出现次数，复制到四分之一小时不增加观测量。固定2025公布时段的情景，非真实室温。')


def venue_timetables():
    d=london_data();lo,hi=d['lo'],d['hi']
    signatures=np.c_[lo.reshape(250,-1),hi.reshape(250,-1)].astype(float)
    order=leaves_list(linkage(signatures,method='average',metric='hamming'))
    records=[]
    fig,axes=plt.subplots(1,3,figsize=(12.8,8.0),sharey=True,layout='constrained')
    cmap=ListedColormap(['white',GOLD,BLUE])
    for i,(ax,day,label) in enumerate(zip(axes,[2,5,6],['Wednesday','Saturday','Sunday'])):
        matrix=np.where(lo[:,day],2,np.where(hi[:,day],1,0))[order]
        im=ax.imshow(matrix,aspect='auto',interpolation='none',cmap=cmap,vmin=-.5,vmax=2.5)
        ax.set(xticks=[-.5,15.5,31.5,47.5,55.5],xticklabels=['08','12','16','20','22'],xlabel='Local hour',
               yticks=[0,49,99,149,199,249],yticklabels=['1','50','100','150','200','250'],
               ylabel='Venue order' if i==0 else '')
        ax.set_title(f'{chr(97+i)}  {label}',loc='left',pad=5)
        records.extend(dict(rank=int(r+1),objectid=int(d['venues'].iloc[j].objectid),weekday=day) for r,j in enumerate(order))
    cb=fig.colorbar(im,ax=list(axes),shrink=.4,aspect=30,ticks=[0,1,2])
    cb.ax.set_yticklabels(['Closed','Uncertain','Open'])
    data('10_timetable_row_order',pd.DataFrame(records))
    save(fig,10,'venue_opening_timetable','250个避暑点的公布时段纹理','matrix',3,
         '三子图均为250场所乘56个15分钟槽的确定关闭/未知/确定开放矩阵，所有子图用同一行序。行序仅按完整每周上下界的Hamming距离平均链接排序，不做新预测或聚类效应主张；排序不改变源状态。无列出星期、条件性营业、季节及非15分钟端点保持未知，不填作关闭。白、黄、蓝不代表实际室温。完整原文见v3时段台账。')


def rainclouds():
    f=results(V3,'replay_daily')
    f=f[(f.radius_m==1000)&(f.threshold_c==28)].copy()
    f['gain_pp']=100*f.gain_lower_person_hours/(f.heat_hours*f.reachable_population)
    data('11_daily_policy_gains',f)
    methods=['static_population','single_gain_topk','coverage_greedy','coverage_milp']
    labels=['Population','Topk','Greedy','Exact']
    fig,axes=plt.subplots(1,2,figsize=(12.8,6.3),sharex=True,sharey=True,layout='constrained')
    rng=np.random.default_rng(20261212)
    xmax=float(np.ceil(f.gain_pp.max()))
    for a,(ax,k) in enumerate(zip(axes,[10,20])):
        for i,(method,color) in enumerate(zip(methods,[PURPLE,ORANGE,TEAL,BLUE])):
            v=f[(f.k==k)&(f.method==method)].gain_pp.to_numpy()
            assert len(v)==18
            grid=np.linspace(v.min(),v.max(),300)
            if np.std(v)>1e-8:
                density=gaussian_kde(v)(grid);height=.43*density/max(density)
                ax.fill_between(grid,i+.05,i+.05+height,color=color,alpha=.68,linewidth=0)
                ax.plot(grid,i+.05+height,color='black',lw=.6)
            jitter=rng.uniform(-.3,-.1,len(v))
            ax.scatter(v,i+jitter,s=25,facecolor=color,edgecolor='black',lw=.4,zorder=3)
            q=np.quantile(v,[.25,.5,.75])
            ax.plot(q[[0,2]],[i,i],color='black',lw=2)
            ax.scatter(q[1],i,s=25,color='black',zorder=4)
        ax.set(yticks=range(4),yticklabels=labels,xlabel='New coverage (percentage points)',xlim=(-.05,xmax+.1),ylim=(-.4,4.05))
        panel(ax,f'{chr(97+a)}  {k} venues')
        ax.spines[['left','top','right']].set_visible(False)
        integers(ax,'x')
    save(fig,11,'daily_gain_rainclouds','每日延时配置增量的分布','raincloud',2,
         '两个子图均为同型雨云，10和20场所预算，原主规则2024至2025按星期训练、2026回放。每个点为1个真实高温日期的保守新增人小时除以该日固定可达人口乘热小时；18日期来自7段连续高温日期，非18个独立政策试验。核密度只限实际值范围，散点竖向抖动只防重叠，四分位线不是置信区间。零值、相同值和各方法全部保留。')


def parameter_swarms():
    f=results(V3,'replay_annual')
    index=['radius_m','threshold_c','k']
    p=f.pivot(index=index,columns='method',values='gain_lower_pp').reset_index()
    total=f.pivot(index=index,columns='method',values='gain_lower_person_hours').reset_index()
    p['gain_mpp']=(p.coverage_milp-p.single_gain_topk)*1000
    p['relative_pct']=100*(total.coverage_milp-total.single_gain_topk)/total.single_gain_topk
    data('12_all_parameter_comparisons',p)
    fig,axes=plt.subplots(1,2,figsize=(12.8,5.7),layout='constrained')
    for ax,field,title,ylabel in zip(axes,['gain_mpp','relative_pct'],['a  Coverage gain','b  Relative increment'],['Coordination gain (mpp)','Increment over Topk (%)']):
        for row in p.itertuples():
            x=[5,10,20].index(row.k)+.15*([750,1000,1250].index(row.radius_m)-1)+.04*([26,28,30].index(row.threshold_c)-1)
            color={26:BLUE,28:ORANGE,30:RED}[row.threshold_c]
            ax.scatter(x,getattr(row,field),s=(row.radius_m/1250)**2*110,facecolor=color,edgecolor='black',lw=.45,zorder=3)
        ax.axhline(0,color='black',lw=.6,alpha=.4)
        ax.set(xticks=range(3),xticklabels=['5','10','20'],xlabel='Venues extended',ylabel=ylabel,xlim=(-.45,2.45))
        ax.margins(y=.15);integers(ax,'y');panel(ax,title)
    fig.legend(handles=[Line2D([0],[0],marker='o',color='none',mfc=c,mec='black',label=f'{t} C') for t,c in [(26,BLUE),(28,ORANGE),(30,RED)]],loc='outside lower center',ncol=3)
    save(fig,12,'coordination_parameter_swarms','全部参数配置中的协调增量','swarm',2,
         '两子图均显示真实27种半径乘温度门槛乘预算配置，不把共享数据当独立重复。每点一配置；横向固定错位只防重叠，面积正比直线半径平方，颜色为26/28/30C。左为覆盖差的千分之一个百分点mpp，右为同一保守新增目标相对Topk的比例，不是总体人口改善率。12组零值和15组正值全部显示；主数据中标准贪心与MILP回放完全相同。')


def arc_points(a,b,r=1,n=12):
    angle=np.linspace(a,b,n)
    return np.c_[r*np.cos(angle),r*np.sin(angle)]


def policy_chords():
    d=london_data();v=d['venues'].set_index('objectid')
    hot_days=d['hot'].groupby('weekday').date.nunique().to_dict()
    out=[]
    order=['all_residents','older65','deprived20_areas']
    for row in d['selected'].itertuples():
        for ident in map(int,row.selected_ids.split(',')):
            out.append(dict(target=row.target,borough=v.loc[ident,'cs_borough'],venue_hours=2*hot_days.get(row.weekday,0)))
    flows=pd.DataFrame(out).groupby(['target','borough'],as_index=False).venue_hours.sum()
    flows=flows[flows.venue_hours>0]
    assert flows.groupby('target').venue_hours.sum().eq(720).all()
    data('13_policy_venue_hour_flows',flows)
    borough=flows.groupby('borough').venue_hours.sum().sort_values(ascending=False)
    nodes=order+borough.index.tolist()
    masses={**{k:720 for k in order},**borough.to_dict()}
    gap=np.deg2rad(2)
    available=2*np.pi-gap*len(nodes)
    angles={};cursor=np.deg2rad(86)
    for name in nodes:
        width=available*masses[name]/sum(masses.values())
        angles[name]=(cursor,cursor+width);cursor+=width+gap
    used={name:bounds[0] for name,bounds in angles.items()}
    fig,ax=plt.subplots(figsize=(10.5,9.5),layout='constrained')
    col=dict(zip(order,[PURPLE,ORANGE,TEAL]))
    for row in flows.sort_values('venue_hours',ascending=False).itertuples():
        segments=[]
        for node in [row.target,row.borough]:
            a,b=angles[node];start=used[node];end=start+(b-a)*row.venue_hours/masses[node]
            used[node]=end;segments.append((start,end))
        (a,b),(c,e)=segments
        src=arc_points(a,b,.99);dst=arc_points(e,c,.99)
        vertices=[tuple(src[0])];codes=[MPath.MOVETO]
        vertices+=list(map(tuple,src[1:]));codes+=[MPath.LINETO]*(len(src)-1)
        vertices += [tuple(src[-1]*.13),tuple(dst[0]*.13),tuple(dst[0])];codes += [MPath.CURVE4]*3
        vertices += list(map(tuple,dst[1:]));codes += [MPath.LINETO]*(len(dst)-1)
        vertices += [tuple(dst[-1]*.13),tuple(src[0]*.13),tuple(src[0]),tuple(src[0])];codes += [MPath.CURVE4]*3+[MPath.CLOSEPOLY]
        ax.add_patch(PathPatch(MPath(vertices,codes),facecolor=col[row.target],edgecolor='white',lw=.3,alpha=.48))
    names={'all_residents':'All residents','older65':'Age priority','deprived20_areas':'Deprivation priority',
           'Richmond upon Thames':'Richmond','Kensington and Chelsea':'Kensington','Kingston upon Thames':'Kingston','City of London':'City of London'}
    for name,(a,b) in angles.items():
        ax.add_patch(Wedge((0,0),1.07,np.rad2deg(a),np.rad2deg(b),width=.07,facecolor=col.get(name,GOLD),edgecolor='white',lw=.7))
        if name in order or name in borough.index[:9]:
            theta=(a+b)/2;xx,yy=1.16*np.cos(theta),1.16*np.sin(theta)
            text=names.get(name,name)
            if name in order:text+='\n720 h'
            ax.text(xx,yy,text,ha='left' if xx>=0 else 'right',va='center',fontsize=11 if name in order else 10)
    ax.set(xlim=(-1.7,1.7),ylim=(-1.4,1.4),aspect='equal');ax.set_axis_off()
    save(fig,13,'social_priority_hour_chords','相同延时预算在行政区之间的去向','chord',1,
         '弦宽为已有三个探索性社会优先方案的真实场所小时去向：每方案在18高温日期合计720小时；不是居民流动、资金流或实际执行。三方案是互相替代的情景，展示合计2160不表示同一预算可花三次。仅给总量最大的9区和3方案标文字，全部非零区和权重在data/13_policy_venue_hour_flows.csv。固定2025场所、跨星期合并小时热分布的原v3探索规则未变。')


def neighbourhood_tradeoffs():
    p=london_data()['people']
    x=p.gain_minutes_all_residents.to_numpy()
    others=['older65','deprived20_areas']
    maxv=float(np.ceil(max(p['gain_minutes_'+name].max() for name in ['all_residents']+others)/10)*10)
    fig,axes=plt.subplots(1,2,figsize=(12.8,6.1),sharex=True,sharey=True,layout='constrained')
    for i,(ax,target,label) in enumerate(zip(axes,others,['a  Age priority','b  Deprivation priority'])):
        y=p['gain_minutes_'+target].to_numpy()
        h=ax.hexbin(x,y,C=p.population.to_numpy(),reduce_C_function=np.sum,gridsize=(24,24),mincnt=0,
                    extent=(0,maxv,0,maxv),cmap=COOL,norm=LogNorm(vmin=1000,vmax=5000000),linewidth=.1,edgecolors='white')
        ax.plot([0,maxv],[0,maxv],color='black',lw=.8,ls='--')
        ax.set(xlim=(-1,maxv+1),ylim=(-1,maxv+1),aspect='equal',xlabel='Population priority (min)',
               ylabel='Alternative priority (min)' if i==0 else '')
        integers(ax);panel(ax,label)
    cb=fig.colorbar(h,ax=list(axes),shrink=.7,aspect=35,ticks=[1000,10000,100000,1000000])
    cb.ax.yaxis.set_major_formatter(FuncFormatter(lambda val,pos:f'{int(val):d}'))
    cb.set_label('Modelled residents per cell')
    save(fig,14,'neighbourhood_priority_redistribution','社会优先规则改变了哪些地区的新增可达时间','hexbin',2,
         '两子图均比较4994个真实LSOA在固定三个原方案下的保证新增潜在高温服务分钟数，按18高温日平均，不是实际停留或使用时间。六边形按ONS mid2025全体居民加权；零增量地区完整保留，不抖动或制造新样本。虚线相等，线上为替代优先方案新增分钟较多，线下较少。颜色用对数人口刻度，1000以下或500万以上只色彩饱和。新绘图聚合逐项复核回原v3人小时总量，不重新选择方案。')


def social_waffles():
    f=results(V3,'equity_availability')
    f=f[f.denominator=='all_london'].set_index('group')
    fig,axes=plt.subplots(1,3,figsize=(12.8,4.7),layout='constrained')
    records=[]
    for i,(ax,group,label) in enumerate(zip(axes,['all_residents','older65','deprived20_areas'],['All residents','Age 65+','Deprived areas'])):
        r=f.loc[group]
        weights=np.array([r.coverage_lower,r.coverage_upper-r.coverage_lower,r.static_coverage_fraction-r.coverage_upper,1-r.static_coverage_fraction])
        assert np.all(weights>=-1e-10) and np.isclose(weights.sum(),1)
        boundaries=np.r_[0,np.cumsum(weights)*100]
        colors=[TEAL,GOLD,ORANGE,'white']
        for cell in range(100):
            xx=cell%10;yy=9-cell//10
            for j in range(4):
                start=max(float(cell),boundaries[j]);end=min(float(cell+1),boundaries[j+1])
                if end>start:
                    ax.add_patch(Rectangle((xx+.94*(start-cell),yy),.94*(end-start),.93,facecolor=colors[j],edgecolor='none'))
            ax.add_patch(Rectangle((xx,yy),.94,.93,fill=False,edgecolor='black',lw=.3))
        ax.set(xlim=(-.1,10),ylim=(-.1,10.9),aspect='equal');ax.set_axis_off()
        panel(ax,f'{chr(97+i)}  {label}')
        for j,name in enumerate(['Open','Uncertain','Closed','Outside']):records.append(dict(group=group,category=name,fraction=weights[j]))
    fig.legend(handles=[Patch(facecolor=c,edgecolor='black',lw=.5,label=label) for c,label in zip([TEAL,GOLD,ORANGE,'white'],['Open','Uncertain','Closed','Outside'])],
               loc='outside lower center',ncol=4)
    data('15_social_service_components',pd.DataFrame(records))
    save(fig,15,'social_service_opportunity_waffles','不同社会群体的服务机会分层','waffle',3,
         '三子图均为精确面积比例华夫图，100格各代表该群体1%潜在人小时，非100名受访者。边界单元分割保留小数而非把源数据取整。青为确定时段可达，黄为时段未知，橙为静态可达但确定关闭，白为该固定名录在1km内无点。全部伦敦各群体人口分别作分母；年龄与贫困区域居民可重叠，不能相加。ONS2025年龄人口、IMD2025v2与2021人口加权点；非实际使用、室温或健康收益。')


def main():
    drawings=[park_maps,thermal_ridges,spatial_dependence,information_flows,decision_tiles,joint_state_cubes,
              missing_service_fans,london_maps,polar_clocks,venue_timetables,rainclouds,parameter_swarms,
              policy_chords,neighbourhood_tradeoffs,social_waffles]
    for draw in drawings:
        draw()
    source_hashes=[]
    for path in sorted(SOURCES):
        source_hashes.append(dict(path=path.relative_to(PROJECT).as_posix(),bytes=path.stat().st_size,
                                  sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    (ROOT/'logs/figure_catalogue.json').write_text(json.dumps(CATALOGUE,ensure_ascii=False,indent=2),encoding='utf-8')
    pd.DataFrame(source_hashes).to_csv(ROOT/'logs/source_manifest.csv',index=False)
    assert len(CATALOGUE)==15
    print('Completed 15 fixed-data figures',flush=True)


if __name__=='__main__':
    main()
