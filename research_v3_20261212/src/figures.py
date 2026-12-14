"""Publication-style figures from saved results; bounds are never labelled confidence intervals."""
import textwrap
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm, TwoSlopeNorm
from matplotlib.lines import Line2D
import geopandas as gpd
import numpy as np
import pandas as pd
import pymupdf
from scipy.spatial.distance import cdist
from analyze import heat_weights, coverage
from prepare import ROOT, DER, SLOTS

FIG = ROOT / 'figures'
TEAL, ORANGE, NAVY, PINK = '#168C91', '#E38B42', '#173B57', '#B14D76'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.titleweight': 'bold',
    'axes.spines.top': False, 'axes.spines.right': False, 'text.color': NAVY, 'axes.labelcolor': NAVY,
    'axes.edgecolor': '#A4B4BF', 'figure.facecolor': 'white', 'savefig.facecolor': 'white', 'pdf.fonttype': 42})


def read(name):
    return pd.read_csv(ROOT / 'results' / f'{name}.csv')


def save(fig, name, caption):
    FIG.mkdir(exist_ok=True)
    fig.text(.5, -.015, 'Sources: GLA (custom reuse); ONS/OS/MHCLG (OGL v3); WorldPop and Open-Meteo (CC BY 4). GLA does not warrant quality or accuracy.',
             ha='center', fontsize=7, color='#738693')
    fig.savefig(FIG / f'{name}.pdf', bbox_inches='tight')
    fig.savefig(FIG / f'{name}.png', dpi=230, bbox_inches='tight')
    (FIG / f'{name}.txt').write_text(caption, encoding='utf-8')
    plt.close(fig)


def map_background(ax, boroughs):
    boroughs.boundary.plot(ax=ax, color='#C8D4DC', linewidth=.45, zorder=1)
    ax.set_aspect('equal')
    ax.set_axis_off()


def maps():
    p, v = pd.read_csv(DER / 'population.csv'), pd.read_csv(DER / 'venues.csv')
    b = gpd.read_file(ROOT / 'data/raw/london_boroughs.gpkg').to_crs(27700)
    reach = cdist(p[['x', 'y']], v[['x', 'y']]) <= 1000
    schedule = np.load(DER / 'schedules.npz')
    wt, _ = heat_weights(pd.read_csv(DER / 'weather_hourly.csv'), 28, [2026])
    hi = np.stack([coverage(reach, schedule['upper'][:, day]) for day in range(7)])
    open_hi = np.einsum('dns,ds->n', hi, wt)/wt.sum()
    count = reach.sum(axis=1)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.8), layout='constrained')
    cmap = ListedColormap(['#D8EBF3', '#8EC6D9', '#419AB6', '#176484', '#153E5B'])
    for ax in axes:
        map_background(ax, b)
        ax.set_xlim(499000, 565000)
        ax.set_ylim(151000, 204000)
    a = axes[0].scatter(p.x[count > 0], p.y[count > 0], c=np.minimum(count[count > 0], 5),
        cmap=cmap, norm=BoundaryNorm(np.arange(.5, 6.5), 5), s=17, marker='s', linewidth=0, rasterized=True, zorder=2)
    color = fig.colorbar(a, ax=axes[0], orientation='horizontal', shrink=.74, pad=.01, ticks=range(1, 6))
    color.ax.set_xticklabels(['1', '2', '3', '4', '5+'])
    color.set_label('Catalogue venues within 1 km (straight line)')
    a = axes[1].scatter(p.x[count > 0], p.y[count > 0], c=100*(1-open_hi[count > 0]), cmap='YlOrRd',
        vmin=0, vmax=100, s=17, marker='s', linewidth=0, rasterized=True, zorder=2)
    fig.colorbar(a, ax=axes[1], orientation='horizontal', shrink=.74, pad=.01, label='Certainly uncovered hot-time share (%)')
    axes[0].scatter(v.x, v.y, s=5, c=NAVY, alpha=.6, linewidth=0, zorder=3)
    axes[0].set_title('a  Spatial redundancy in the 2025 catalogue', loc='left')
    axes[1].set_title('b  Gaps remaining even with all uncertain hours open', loc='left')
    axes[0].plot([503000, 513000], [154000, 154000], color=NAVY, lw=2)
    axes[0].text(508000, 152200, '10 km', ha='center', fontsize=8)
    fig.suptitle('A DOT ON THE MAP IS NOT A HOT-HOUR SERVICE', fontsize=17, fontweight='bold')
    fig.supxlabel('2026 weather replay · 28°C · 126 hot hours · fixed 2025 venues · no network/usage/indoor-temperature claim', fontsize=9)
    save(fig, '01_catalogue_vs_hot_hours', '2025GLA catalogue, 2026ERA5-Land weather and2025WorldPop weights. Map dots are original population-grid centres, not homes or visits; projectionEPSG27700. Right shows the conservative closure share using all possible opening hours. The rectangular population window is not the full administrative population of London. Borough boundaries©OS/GLA OGLv3; population©WorldPop CC BY4; GLA cannot warrant source quality or accuracy.')


def calendar():
    g = read('weekday_clock_profile')
    days = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 7.4), layout='constrained', gridspec_kw={'height_ratios': [1.4, 1]})
    settings = [('lower_coverage', 'a  Definite normal-hours coverage', 'Blues', 100),
                ('test_heat_hours', 'b  Hot-hour occurrence in the 2026 replay', 'YlOrRd', 1)]
    for ax, (key, title, cmap, scale) in zip(axes[0], settings):
        values = g.pivot(index='weekday', columns='minute', values=key).to_numpy()*scale
        im = ax.imshow(values, aspect='auto', cmap=cmap, extent=(8, 22, 6.5, -.5),
                       vmin=0, vmax=100 if key == 'lower_coverage' else None)
        ax.set(yticks=range(7), yticklabels=days, xticks=range(8, 23, 2), xlabel='Local hour (BST)', title=title)
        fig.colorbar(im, ax=ax, shrink=.85, label='Reachable population (%)' if key == 'lower_coverage' else 'Occurrences per quarter-hour slot')
    for key, color, label in [('training_heat_hours', TEAL, '2024–25 training'), ('test_heat_hours', ORANGE, '2026 replay')]:
        z = g.groupby('minute')[key].sum()
        axes[1, 0].plot(z.index/60, z, color=color, lw=2.5, label=label)
    axes[1, 0].set(xlabel='Local hour (BST)', ylabel='Hot-hour occurrences', title='c  Need persists around closing times', xlim=(8, 22))
    axes[1, 0].legend(frameon=False, fontsize=9)
    for day, label, color in [(2, 'Wednesday', TEAL), (5, 'Saturday', ORANGE), (6, 'Sunday', PINK)]:
        h = g[g.weekday == day]
        axes[1, 1].plot(h.minute/60, 100*h.lower_coverage, label=label, color=color, lw=2)
        axes[1, 1].fill_between(h.minute/60, 100*h.lower_coverage, 100*h.upper_coverage, color=color, alpha=.12)
    axes[1, 1].set(xlabel='Local hour (BST)', ylabel='Reachable population covered (%)',
                   title='d  Shaded bands retain unreported hours', xlim=(8, 22), ylim=(0, 105))
    axes[1, 1].legend(frameon=False, fontsize=8, loc='lower left')
    fig.suptitle('SHARED CLOCKS CREATE SHARED GAPS', fontsize=17, fontweight='bold')
    fig.supxlabel('1 km · 250 venues · bands are schedule bounds, not confidence intervals', fontsize=9)
    save(fig, '02_weekly_clock_and_heat', 'Clock-only schedules are deterministic conditional on weekday and time. The heat profile does not establish a causal weekday climate effect. Definite/possible hours preserve unlisted days and conditional/seasonal opening. Quarter-hour discretisation brackets non-aligned endpoints; weather is observed/modelled hourly, not15-minute independent observations. GLAdata2025/customreuse; ERA5-Land viaOpen-Meteo CC BY4; WorldPop2025 CC BY4. GLA cannot warrant quality/accuracy.')


def policy_frontier():
    d = read('replay_annual')
    main = d[(d.radius_m == 1000) & (d.threshold_c == 28)]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.8), layout='constrained', gridspec_kw={'width_ratios': [1.2, 1]})
    for method, label, color in [('static_population', 'Population priority', '#9DAEBA'),
        ('single_gain_topk', 'Individual-gain Top-k', ORANGE), ('coverage_milp', 'Coordinated greedy = MILP', TEAL)]:
        h = main[main.method == method].sort_values('k')
        axes[0].plot(h.k*2, h.gain_lower_pp, marker='o', color=color, lw=2.4, label=label)
        axes[0].fill_between(h.k*2, h.gain_lower_pp, h.gain_upper_pp, color=color, alpha=.13)
    axes[0].set(xlabel='Additional venue-hours per hot day', ylabel='New potential hot-time coverage (percentage points)',
                title='a  Gains from extending existing venues', xticks=[10, 20, 40], ylim=(0, 2.4))
    axes[0].legend(frameon=False, loc='upper left', fontsize=9)
    axes[0].annotate('+0.030 pp over Top-k\nat40 venue-hours', xy=(40, 2.054), xytext=(23, 1.55),
                     arrowprops={'arrowstyle': '-', 'color': NAVY}, fontsize=9)
    x = d[d.k == 20].pivot(index=['radius_m', 'threshold_c'], columns='method', values='gain_lower_pp')
    matrix = (x.coverage_milp-x.single_gain_topk).unstack('threshold_c').to_numpy()
    im = axes[1].imshow(matrix, cmap='GnBu', vmin=0, aspect='auto')
    for i in range(3):
        for j in range(3):
            axes[1].text(j, i, f'{matrix[i,j]:+.3f}', ha='center', va='center', color='white' if matrix[i,j] > matrix.max()*.6 else NAVY, fontsize=13, fontweight='bold')
    axes[1].set(xticks=range(3), xticklabels=['26°C', '28°C', '30°C'], yticks=range(3), yticklabels=['750 m', '1000 m', '1250 m'],
                xlabel='Comparison threshold', title='b  Coordinated − Top-k, k=20')
    fig.colorbar(im, ax=axes[1], shrink=.8, label='Additional coverage (percentage points)')
    fig.suptitle('EXTEND HOURS FIRST; CHECK THE VALUE OF COORDINATION', fontsize=17, fontweight='bold')
    fig.supxlabel('2026 replay · 2024–25 weekday-specific training · equal venue-hours, not measured equal financial cost', fontsize=9)
    save(fig, '03_equal_hour_policy_frontier', 'Main denominator:4.258million geometrically reachable modelled residents×126hot hours. k5/10/20 gives180/360/720added venue-hours over18days. Shading is a deterministic schedule-uncertainty range; not a confidence interval. Coveragegreedy andstandardMILP coincide in all27shared-data parameter cases; this is not a general optimality result. Preserve zero gains at k5/10 and all distance/threshold variants. No service uptake, capacity or health benefit is measured.')


def stress():
    d = read('design_stress')
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.3), layout='constrained', gridspec_kw={'width_ratios': [1.25, 1]})
    entries = [('original', 'single_gain_topk', 'Weekday fit · simple Top-k', ORANGE),
               ('original', 'coverage_milp', 'Weekday fit · coordinated', TEAL),
               ('pooled_hour_training', 'single_gain_topk', 'Pooled hours · simple Top-k', ORANGE),
               ('pooled_hour_training', 'coverage_milp', 'Pooled hours · coordinated', TEAL)]
    for i, (scenario, method, label, color) in enumerate(entries):
        row = d[(d.scenario == scenario) & (d.method == method) & (d.k == 20)].iloc[0]
        axes[0].plot([row.gain_lower_pp, row.gain_upper_pp], [i, i], color=color, lw=8, alpha=.3, solid_capstyle='round')
        axes[0].scatter(row.gain_lower_pp, i, color=color, s=75, zorder=3)
    axes[0].set(yticks=range(4), yticklabels=[e[2] for e in entries], xlabel='New coverage (percentage points)',
                title='a  More stable temporal estimation matters more', xlim=(1.85, 2.85))
    axes[0].invert_yaxis()
    axes[0].axhline(1.5, color='#D9E2E8', lw=1)
    ww = pd.read_csv(DER / 'weather_hourly.csv')
    tr, _ = heat_weights(ww, 28, [2024, 2025])
    te, _ = heat_weights(ww, 28, [2026])
    x = np.arange(7)
    axes[1].bar(x-.19, tr.sum(axis=1), width=.36, color=TEAL, label='2024–25 training')
    axes[1].bar(x+.19, te.sum(axis=1), width=.36, color=ORANGE, label='2026 replay')
    axes[1].set(xticks=x, xticklabels=['M', 'T', 'W', 'T', 'F', 'S', 'S'], ylabel='Hot hours',
                title='b  A missing weekday is not a climate mechanism')
    axes[1].annotate('Zero training\nWednesday hours', xy=(2-.19, 0), xytext=(2.8, 16),
                     arrowprops={'arrowstyle': '->', 'color': NAVY}, fontsize=9)
    axes[1].legend(frameon=False, fontsize=9)
    fig.suptitle('DATA DESIGN CAN DOMINATE OPTIMIZER COMPLEXITY', fontsize=17, fontweight='bold')
    fig.supxlabel('k=20 · 1 km · 28°C · pooled-hour variant is an explicitly post-primary exploratory repair', fontsize=9)
    save(fig, '04_temporal_design_stress', 'The original protocol is retained. Training has13hot dates and noWednesday hot hour at28°C. Pooling the hourly heat profile across weekdays retains different venue schedules but reduces calendar sampling noise. It was introduced after seeing primary outcomes and is exploratory. It improves even the simpleTop-k above the original weekdayMILP; it is not a new confirmatory test. Intervals are schedule bounds, not statistical confidence intervals.')


def society():
    d = read('equity_availability')
    d = d[d.denominator == 'all_london'].set_index('group').loc[['all_residents', 'older65', 'deprived20_areas']]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.8), layout='constrained', gridspec_kw={'width_ratios': [1.2, 1]})
    labels = ['All residents', 'Age 65+', 'Most-deprived 20% areas']
    for i, row in enumerate(d.itertuples()):
        axes[0].plot([100*row.coverage_lower, 100*row.coverage_upper], [i, i], color=TEAL, lw=10, alpha=.45, solid_capstyle='round')
        axes[0].scatter(100*row.static_coverage_fraction, i, s=95, facecolors='white', edgecolors=NAVY, linewidths=2, zorder=3)
        axes[0].plot([100*row.coverage_upper, 100*row.static_coverage_fraction], [i, i], color='#D1DBE3', lw=1.5, ls='--')
    axes[0].set(yticks=range(3), yticklabels=labels, xlabel='Share of each London group (%)', xlim=(25, 63), title='a  Age and deprivation reveal different gaps')
    axes[0].invert_yaxis()
    axes[0].set_ylim(3, -.5)
    axes[0].legend(handles=[Line2D([0], [0], marker='o', mfc='white', mec=NAVY, color='none', label='Static 1 km reach'),
        Line2D([0], [0], lw=9, color=TEAL, alpha=.45, label='Hot-time availability bounds')], frameon=False, loc='lower right', fontsize=8)
    cases = ['original', 'grid_NE', 'grid_NW', 'grid_SE', 'grid_SW', 'strict_unmarked_clock', 'tier1_only']
    names = ['Original grid', 'Shift NE', 'Shift NW', 'Shift SE', 'Shift SW', 'Strict clock bounds', 'Tier1 diagnostic']
    z = read('design_stress')
    for i, scenario in enumerate(cases):
        rows = z[(z.scenario == scenario) & (z.k == 20)].set_index('method')
        a, b = rows.loc['single_gain_topk'], rows.loc['coverage_milp']
        axes[1].plot([a.gain_lower_pp, b.gain_lower_pp], [i, i], color='#B6C7D1', lw=2)
        axes[1].scatter(a.gain_lower_pp, i, color=ORANGE, s=34)
        axes[1].scatter(b.gain_lower_pp, i, color=TEAL, s=34)
    axes[1].set(yticks=range(7), yticklabels=names, xlabel='New coverage (percentage points)', title='b  Geometry and source-interpretation stress')
    axes[1].invert_yaxis()
    axes[1].legend(handles=[Line2D([0], [0], marker='o', color=ORANGE, lw=0, label='Individual-gain Top-k'),
        Line2D([0], [0], marker='o', color=TEAL, lw=0, label='Coordinated')], frameon=False, loc='upper right', fontsize=8)
    fig.suptitle('WHO CAN REACH AN OPEN SPACE?', fontsize=17, fontweight='bold')
    fig.supxlabel('Panel a: 4,994 official LSOAs, mid-2025 population released Dec 2026 · Panel b: WorldPop primary design', fontsize=9)
    save(fig, '05_social_distribution_and_geometry', 'Exploratory social extension:ONS mid2025broad-age residents, ONS2021population-weighted centroids publicly releasedMay2026, MHCLGIMD2025v2. Each group has its own fullLondon population denominator; IMD<=2defines nationally most-deprived20%areas, not individual poverty. No nearest-neighbour fill;4994/4994joins. Data©Crown/ONS/OS OGLv3. Panelb uses different WorldPop-based denominators; Tier1changes the eligible network and is diagnostic only. Clocksource interpretations and gridshifts do not establish true entrance access.')


def tradeoffs():
    g = read('equity_policy_tradeoffs')
    order = ['all_residents', 'older65', 'deprived20_areas']
    names = ['All residents', 'Age 65+', 'Deprived-area residents']
    matrix = g.pivot(index='target', columns='evaluated_group', values='gain_lower_pp_all_group').loc[order, order].to_numpy()
    relative = (matrix/matrix[0]-1)*100
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 6), layout='constrained')
    for ax, values, title, cmap, kwargs in [(axes[0], matrix, 'a  Guaranteed new potential coverage', 'YlGnBu', {'vmin': 0}),
            (axes[1], relative, 'b  Change from population-targeted plan', 'PuOr', {'norm': TwoSlopeNorm(vmin=-80, vcenter=0, vmax=80)})]:
        im = ax.imshow(values, cmap=cmap, aspect='auto', **kwargs)
        for i in range(3):
            for j in range(3):
                text = f'{values[i,j]:.3f} pp' if ax is axes[0] else f'{values[i,j]:+.1f}%'
                ax.text(j, i, text, ha='center', va='center', fontsize=12, fontweight='bold',
                        color='white' if (ax is axes[0] and values[i,j] > 1.7) or (ax is axes[1] and abs(values[i,j]) > 50) else NAVY)
        ax.set(xticks=range(3), xticklabels=['All', '65+', 'Deprived 20%'], yticks=range(3), yticklabels=names if ax is axes[0] else [],
               xlabel='Group whose coverage is evaluated', ylabel='Target used to allocate hours' if ax is axes[0] else '', title=title)
        fig.colorbar(im, ax=ax, shrink=.8, label='Percentage points' if ax is axes[0] else 'Change in incremental coverage (%)')
    fig.suptitle('THE SAME HOURS CAN SERVE DIFFERENT SOCIAL PRIORITIES', fontsize=17, fontweight='bold')
    fig.supxlabel('20 venues × 2 hours per hot day · pooled 2024–25 hour profile · standard greedy · exploratory 2026 replay', fontsize=9)
    save(fig, '06_equal_budget_social_tradeoffs', 'All9target-by-group cells are retained.3separate objectives use totalresidents, age65+or residents in IMD2025deciles1–2areas. All groups are evaluated using the same7weekday plans per target,720venue-hours over18hotdays. Left uses each fullLondon group population×126hot-hours; right compares lower-bound incremental coverage with the all-residents-targeted plan, not total baseline coverage. Standard greedy solutions are not labelled exact-optimal in this extension. Potential access has no seating, uptake, indoor-temperature, route-heat or health guarantee.')


if __name__ == '__main__':
    for draw in [maps, calendar, policy_frontier, stress, society, tradeoffs]:
        draw()
    atlas = pymupdf.open()
    for path in sorted(FIG.glob('*.pdf')):
        with pymupdf.open(path) as src:
            atlas.insert_pdf(src)
    assert len(atlas) == 6
    (ROOT.parent / 'outputs').mkdir(exist_ok=True)
    atlas.save(ROOT.parent / 'outputs/SCS_v3_Figure_Atlas.pdf')
    print('Saved6PNG/PDFpairs and6pageatlas')
