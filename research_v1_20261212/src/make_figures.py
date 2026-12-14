"""Standalone figures from saved results; simulations and observations stay labelled."""
import json
from pathlib import Path

import geopandas as gpd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize,TwoSlopeNorm
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
(ROOT / 'figures').mkdir(parents=True, exist_ok=True)

CONFIG=json.loads((ROOT/'protocol/protocol_v1.json').read_text())
CITIES=[c['id'] for c in CONFIG['cities']]
NAMES={c['id']:c['name'] for c in CONFIG['cities']}
COLORS={'static':'#798594','mean':'#e4a03c','independent':'#4479bd','joint':'#d34e55','joint_continuous':'#279984'}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.titleweight':'bold','axes.labelcolor':'#344154','text.color':'#243246','axes.edgecolor':'#aab2bc',
                     'figure.facecolor':'white','savefig.facecolor':'white','pdf.fonttype':42,'svg.fonttype':'none'})


def save(fig,name,caption):
    fig.savefig(ROOT/'figures'/f'{name}.png',dpi=220,bbox_inches='tight')
    fig.savefig(ROOT/'figures'/f'{name}.pdf',bbox_inches='tight')
    (ROOT/'figures'/f'{name}.txt').write_text(caption,encoding='utf-8')
    plt.close(fig)


def theory():
    data=pd.read_csv(ROOT/'results/theory_dependence_simulation.csv')
    fig,axes=plt.subplots(1,3,figsize=(14,4),layout='constrained')
    for rho,g in data.groupby('latent_rho'):
        summary=g.groupby('sources').actual_availability.agg(['mean','std'])
        axes[0].plot(summary.index,summary['mean'],marker='o',label=f'{rho:g}',lw=2)
    axes[0].set(xlabel='Number of sources',ylabel='At least one succeeds',ylim=(.65,1.02),title='a  Same marginals, different guarantees')
    axes[0].legend(title='Latent dependence',fontsize=8,frameon=False)
    x=np.arange(1,9);ind=1-.3**x
    axes[1].fill_between(x,.7,np.minimum(1,.7*x),color='#a8c6de',alpha=.4,label='All admissible dependence')
    axes[1].plot(x,ind,'o-',color=COLORS['independent'],label='Independence assumption')
    axes[1].set(xlabel='Number of sources',ylabel='Availability',ylim=(.65,1.02),title='b  Marginals identify a range')
    axes[1].legend(frameon=False,fontsize=8)
    axes[2].bar([0,1,2],[.75,.875,1],color=['#d34e55','#4479bd','#279984'],width=.6)
    axes[2].set(xticks=[0,1,2],xticklabels=['Even parity','Independent','Odd parity'],ylim=(0,1.12),ylabel='At least one succeeds',title='c  Pairwise correlation is insufficient')
    for j,v in enumerate([.75,.875,1]):axes[2].text(j,v+.035,f'{v:.3f}',ha='center')
    axes[2].text(.5,.18,'All three sources: p = 0.5\nEvery pair: covariance = 0',transform=axes[2].transAxes,ha='center',fontsize=10)
    fig.suptitle('THEORY  |  Redundancy depends on joint states',fontsize=17,fontweight='bold')
    save(fig,'01_theory','Illustrative matched-marginal simulations (100 repetitions), sharp marginal bounds, and an exact three-source counterexample. These are not measured parks.')


def maps():
    audit=pd.read_csv(ROOT/'results/thermal_sample_audit.csv').set_index('city')
    selected=pd.read_csv(ROOT/'results/selected_portfolios.csv')
    fig,axes=plt.subplots(2,3,figsize=(14,10),layout='constrained')
    for ax,city in zip(axes.flat,CONFIG['cities']):
        name=city['id'];utm=32600+int((city['lon']+180)//6)+1
        parks=gpd.read_file(ROOT/'data/derived'/f'{name}_parks.geojson').to_crs(utm)
        origins=gpd.read_parquet(ROOT/'data/derived'/f'{name}_origins.parquet').to_crs(utm)
        ax.scatter(origins.geometry.x/1000,origins.geometry.y/1000,c=np.log10(origins.population_estimate+1),s=10,cmap='Greys',vmin=1,vmax=4.3,alpha=.6,linewidths=0)
        plot=parks.copy();plot.geometry=plot.geometry.scale(xfact=.001,yfact=.001,origin=(0,0))
        plot.plot(ax=ax,color='#80bfa1',edgecolor='#287956',linewidth=.35)
        subset=selected[(selected.dataset==name)&(selected.specification=='pci_500_q0')&(selected.access=='geometry_population')&(selected.radius==1250)&(selected.split=='fixed_test_2026')&(selected.threshold_c==1)&(selected.budget_fraction==.25)&(selected.method=='joint')]
        if len(subset):plot[plot.park_id.isin(subset.park_id)].boundary.plot(ax=ax,color=COLORS['joint'],linewidth=1.7)
        row=audit.loc[name]
        ax.set_title(f'{city["name"]}  |  {int(row.complete_primary_dates)} joint dates',loc='left',fontsize=12)
        ax.text(.02,.02,f'2026 test: {int(row.complete_test_dates)} dates\n40 geometric candidates / 20 core',transform=ax.transAxes,fontsize=8,
                bbox={'facecolor':'white','edgecolor':'none','alpha':.85,'pad':3})
        ax.set_aspect('equal');ax.set_xlabel('Easting (km)');ax.set_ylabel('Northing (km)');ax.tick_params(labelsize=8)
        x0,x1=ax.get_xlim();y0,y1=ax.get_ylim();ax.plot([x1-7,x1-2],[y0+2,y0+2],color='#243246',lw=2);ax.text(x1-4.5,y0+2.5,'5 km',ha='center',fontsize=8)
    fig.suptitle('OPEN-DATA RECONSTRUCTION  |  Six fixed urban study windows',fontsize=17,fontweight='bold')
    fig.legend(handles=[Line2D([0],[0],color='#287956',lw=5,label='Mapped candidate park'),Line2D([0],[0],color=COLORS['joint'],lw=2,label='Joint-date priority portfolio (training only)')],loc='outside lower center',ncol=2,frameon=False)
    save(fig,'02_six_city_maps','Park polygons: © OpenStreetMap contributors, Overture Maps Foundation, 2026-11-18 snapshot (ODbL). Population: WorldPop R2025A, modelled 2025 estimates (CC BY 4.0). Red outlines show 2022–24-trained joint portfolios, not observed interventions. Fixed boxes are not full city administrative boundaries.')


def thermal():
    fig,axes=plt.subplots(3,2,figsize=(14,12),layout='constrained')
    cmap=plt.colormaps['RdBu'].copy();cmap.set_bad('#dce0e5')
    for ax,city in zip(axes.flat,CITIES):
        files=sorted((ROOT/'data/derived/zonal_v2').glob(f'{city}_*.csv'));data=pd.concat([pd.read_csv(p) for p in files])
        cat=json.loads((ROOT/'data/raw'/f'{city}_landsat_catalog.json').read_text());dates=[f['properties']['datetime'][:10] for f in cat['features']]
        matrix=data.pivot(index='park_id',columns='date',values='pci_500_q0').reindex(columns=dates)
        im=ax.imshow(matrix.to_numpy(),aspect='auto',cmap=cmap,norm=TwoSlopeNorm(vmin=-3,vcenter=0,vmax=6),interpolation='none')
        years=np.array([int(d[:4]) for d in dates]);ticks=[];labels=[]
        for year in np.unique(years):
            loc=np.flatnonzero(years==year);ticks.append(loc.mean());labels.append(str(year))
            if loc[0]>0:ax.axvline(loc[0]-.5,color='white',lw=1.5)
        ax.set(xticks=ticks,xticklabels=labels,ylabel='All 40 candidate parks',title=NAMES[city])
    fig.colorbar(im,ax=axes,location='bottom',shrink=.6,pad=.025,label='Reference − park surface temperature (°C); grey = missing')
    fig.suptitle('OBSERVABILITY  |  Every catalogue date retained in the audit',fontsize=17,fontweight='bold')
    save(fig,'03_thermal_observability','All 40 geometry-selected parks, all summer catalogue scenes on the fixed primary WRS. q0 retains strict cloud, shadow, saturation and ≥80% zonal validity checks, with ST_QA as a diagnostic. Gaps are not interpolated. Colour saturation is display only.')


def dependence():
    data=pd.read_csv(ROOT/'results/joint_diagnostics.csv')
    frame=data[(data.specification=='pci_500_q0')&(data.access=='geometry_population')&(data.radius==1250)&(data.threshold_c==1)].set_index('dataset').reindex(CITIES)
    fig,axes=plt.subplots(1,2,figsize=(13,5),layout='constrained');y=np.arange(6)
    for j,city in enumerate(CITIES):
        r=frame.loc[city];color=COLORS['joint'] if r.optimism>=0 else COLORS['joint_continuous']
        if not np.isfinite(r.dates):
            axes[0].text(0,j,'No complete core20 date',fontsize=8,va='center');continue
        axes[0].plot([r.conditional_boot_lo*100,r.conditional_boot_hi*100],[j,j],color=color,lw=2)
        axes[0].scatter(r.optimism*100,j,color=color,s=65,zorder=3)
        axes[0].text(.98,1-(j+.5)/6,f'n={int(r.dates)}',transform=axes[0].transAxes,va='center',ha='right',fontsize=8)
        axes[1].plot([r.marginal_identification_lower*100,r.marginal_identification_upper*100],[j,j],color='#c5d2df',lw=9,solid_capstyle='round')
        axes[1].scatter(r.independent_prediction*100,j,c=COLORS['independent'],marker='D',s=45,zorder=3)
        axes[1].scatter(r.observed_available*100,j,c=COLORS['joint'],s=45,zorder=3)
    axes[0].axvline(0,color='#939da8',ls='--',lw=1);axes[0].set(xlabel='Independence − observed availability (percentage points)',yticks=y,yticklabels=[NAMES[c] for c in CITIES],title='a  Empirical independence calibration')
    limit=max(.05,float(np.nanmax(np.abs(frame[['conditional_boot_lo','conditional_boot_hi']].to_numpy())))*130)
    axes[0].set_xlim(-limit,limit)
    axes[1].set(xlabel='Population-weighted destination availability (%)',yticks=y,yticklabels=[],title='b  What the marginals alone identify')
    for ax in axes:ax.invert_yaxis();ax.grid(axis='x',alpha=.15)
    axes[1].legend(handles=[Line2D([0],[0],color='#c5d2df',lw=7,label='Marginal identification range'),Line2D([0],[0],color=COLORS['independent'],marker='D',lw=0,label='Independence'),Line2D([0],[0],color=COLORS['joint'],marker='o',lw=0,label='Observed joint dates')],frameon=False,loc='lower right',fontsize=8)
    fig.suptitle('DEPENDENCE  |  Is redundancy being overcredited?',fontsize=17,fontweight='bold')
    save(fig,'04_dependence','Core20, 1250m geometric radius, 1°C comparison threshold; all complete summer dates. Conditional date-bootstrap intervals (2000 resamples) are descriptive and do not cover cloudy or unsampled heatwaves. Marginal ranges are identification bounds conditional on empirical probabilities, not future confidence intervals.')


def decisions():
    data=pd.read_csv(ROOT/'results/portfolio_replays.csv');exact=pd.read_csv(ROOT/'results/exact_primary.csv')
    fig,axes=plt.subplots(2,3,figsize=(14,8),layout='constrained')
    for ax,city in zip(axes.flat,CITIES):
        g=data[(data.dataset==city)&(data.specification=='pci_500_q0')&(data.access=='geometry_population')&(data.radius==1250)&(data.split=='fixed_test_2026')&(data.threshold_c==1)]
        if g.empty:
            bounds=pd.read_csv(ROOT/'results/partial_portfolio_bounds.csv')
            methods=['static','independent_conditional_observed','joint_known_lower','joint_possible_upper']
            labels=['Static','Observed marginal','Joint lower','Joint upper']
            colors=['#798594','#4479bd','#d34e55','#279984']
            for j,(method,color) in enumerate(zip(methods,colors)):
                r=bounds[(bounds.city==city)&(bounds.core_count==20)&(bounds.method==method)].iloc[0]
                ax.plot([r.test_coverage_lower*100,r.test_coverage_upper*100],[j,j],color=color,lw=8,alpha=.65,solid_capstyle='round')
                ax.scatter(r.test_coverage_lower*100,j,color=color,s=25,zorder=3)
            ax.set(title=f'{NAMES[city]}  |  all-date bounds',xlabel='2026 availability bounds (%)',yticks=range(4),yticklabels=labels)
            ax.set_ylim(4.1,-.3);ax.grid(axis='x',alpha=.15)
            ax.text(.02,.03,'No common-date test estimate\nIntervals identify unknown states; not CIs',transform=ax.transAxes,fontsize=8)
            continue
        for method in ['static','mean','independent','joint','joint_continuous']:
            part=g[g.method==method].sort_values('budget_fraction')
            ax.plot(part.budget_fraction*100,part.test_coverage*100,'o-',color=COLORS[method],label=method,lw=2 if method=='joint' else 1.3,alpha=.9)
        for method in ['static','independent','joint']:
            part=exact[(exact.city==city)&(exact.method==method)]
            if len(part):ax.scatter([25],part.heldout_coverage*100,facecolors='white',edgecolors=COLORS[method],marker='D',s=55,zorder=4)
        n=int(g.test_dates.iloc[0]) if len(g) else 0
        ax.set(title=f'{NAMES[city]}  |  2026: {n} dates',xlabel='Selected share of 20 candidates (%)',ylabel='Held-out availability (%)',xticks=[10,25,50]);ax.grid(alpha=.15)
    fig.suptitle('HELD-OUT DECISIONS  |  Equal budgets, identical candidates',fontsize=17,fontweight='bold')
    handles=[Line2D([0],[0],color=v,lw=2,label=k) for k,v in COLORS.items()]
    handles.append(Line2D([0],[0],marker='D',markerfacecolor='white',markeredgecolor='#243246',lw=0,label='Exact training optimum at 25%'))
    fig.legend(handles=handles,loc='outside lower center',ncol=3,frameon=False,fontsize=9)
    save(fig,'05_heldout_decisions','Training2022–24; fixed2026 evaluation. Top panels: conditional common-date results, greedy lines and exact15504-combination training optima (diamonds); coincident curves overlap. Bottom panels lack complete common-date tests and instead show all-catalogue-date identification bounds for fixed25% portfolios, with different horizontal units. These are unknown-state bounds, not confidence intervals or observed ground truth. Test oracle excluded. No actual park closure or investment effect measured.')


def sensitivity():
    data=pd.read_csv(ROOT/'results/paired_decision_differences.csv')
    base=data[(data.split=='fixed_test_2026')&(data.radius==1250)&(data.threshold_c==1)&(data.budget_fraction==.25)&(data.outcome=='coverage')&(data.baseline=='independent')]
    fields=['pci_500_q0','pci_300_q0','pci_700_q0','pci_500_q2','pci_500_q3','pci_500_q4','pci_land_500_q0','pci_core_500_q0','pci_farcloud_500_q0','pci_500_q0_core10','pci_500_q0_core30','pci_500_q0_core40']
    labels=['Primary: 500m','Reference: 300m','Reference: 700m','ST_QA ≤2K','Original ST_QA ≤3K','ST_QA ≤4K','Exclude park water','Park interior','Cloud distance ≥1km','Core: 10 parks','Core: 30 parks','Core: 40 parks']
    matrix=np.full((len(fields),6),np.nan);counts=np.zeros_like(matrix,int)
    for i,field in enumerate(fields):
        for j,city in enumerate(CITIES):
            p=base[(base.dataset==city)&(base.specification==field)&(base.access=='geometry_population')]
            if len(p):matrix[i,j]=p.joint_minus_baseline.iloc[0]*100;counts[i,j]=p.dates.iloc[0]
    limit=max(1,np.nanmax(np.abs(matrix)));fig,ax=plt.subplots(figsize=(12,8),layout='constrained')
    cmap=plt.colormaps['RdBu_r'].copy();cmap.set_bad('#e4e7eb')
    im=ax.imshow(matrix,cmap=cmap,vmin=-limit,vmax=limit,aspect='auto')
    for i in range(len(fields)):
        for j in range(6):
            label=f'{matrix[i,j]:+.2f}\nn={counts[i,j]}' if np.isfinite(matrix[i,j]) else 'No replay'
            ax.text(j,i,label,ha='center',va='center',fontsize=8,color='white' if np.isfinite(matrix[i,j]) and abs(matrix[i,j])>.6*limit else '#243246')
    ax.set(xticks=np.arange(6),xticklabels=[NAMES[c] for c in CITIES],yticks=np.arange(len(fields)),yticklabels=labels)
    fig.colorbar(im,ax=ax,shrink=.7,label='Joint − independent held-out availability (percentage points)')
    ax.set_title('SENSITIVITY  |  Gains and losses stay visible',fontsize=17,pad=18)
    save(fig,'06_decision_sensitivity','Fixed 2026, threshold1°C, radius1250m, 25% budget. Each sensitivity uses its own complete cases; differences between rows are not causal effects of QA changes. Grey cells have no eligible training/test replay. Matched-date measurement checks are saved separately.')


def attribution():
    pair=pd.read_csv(ROOT/'results/pair_covariance_decomposition.csv');qa=pd.read_csv(ROOT/'results/heat_observation_audit.csv')
    fig,axes=plt.subplots(1,3,figsize=(15,4.5),layout='constrained')
    for j,city in enumerate(CITIES):
        g=pair[pair.city==city];raw=g.pci_correlation.dropna();res=g.weather_residual_correlation.dropna()
        axes[0].plot([j-.15,j+.15],[raw.median(),res.median()],color='#b4bfca',lw=2)
        axes[0].scatter(j-.15,raw.median(),color=COLORS['independent'],s=45)
        axes[0].scatter(j+.15,res.median(),color=COLORS['joint_continuous'],s=45)
        nonover=g[g.reference_overlap_fraction<=1e-8]
        axes[1].scatter(j,g.pci_correlation.median(),color=COLORS['independent'],s=45)
        axes[1].scatter(j,nonover.pci_correlation.median(),color=COLORS['joint'],marker='D',s=40)
        for hot,offset,color in [(False,-.18,'#9cafbd'),(True,.18,'#d87554')]:
            row=qa[(qa.city==city)&(qa.hot35==hot)]
            if len(row):axes[2].bar(j+offset,row.complete_fraction.iloc[0]*100,width=.33,color=color)
    labels=[NAMES[c] for c in CITIES]
    for ax in axes:ax.set(xticks=np.arange(6),xticklabels=labels);ax.tick_params(axis='x',rotation=35);ax.grid(axis='y',alpha=.15)
    axes[0].set(title='a  Common weather adjustment',ylabel='Median pairwise PCI correlation',ylim=(-1,1));axes[0].legend(handles=[Line2D([0],[0],marker='o',color=COLORS['independent'],lw=0,label='Raw'),Line2D([0],[0],marker='o',color=COLORS['joint_continuous'],lw=0,label='Weather residual')],frameon=False,fontsize=8)
    axes[1].set(title='b  Shared reference zones',ylabel='Median pairwise PCI correlation',ylim=(-1,1));axes[1].legend(handles=[Line2D([0],[0],marker='o',color=COLORS['independent'],lw=0,label='All eligible pairs'),Line2D([0],[0],marker='D',color=COLORS['joint'],lw=0,label='Non-overlapping references')],frameon=False,fontsize=8)
    axes[2].set(title='c  Cloud-conditioned sampling',ylabel='Core20 complete dates / catalogue dates (%)',ylim=(0,100));axes[2].legend(handles=[Line2D([0],[0],color='#9cafbd',lw=7,label='Other summer dates'),Line2D([0],[0],color='#d87554',lw=7,label='ERA5-Land Tmax ≥35°C')],frameon=False,fontsize=8)
    fig.suptitle('ATTRIBUTION LIMITS  |  Dependence is not an ecological mechanism',fontsize=17,fontweight='bold')
    save(fig,'07_attribution_and_missingness','Pairs require ≥8 common valid dates, a descriptive reporting threshold, not an effect-selection rule. Weather residuals use same-day reanalysis Tmax and preceding7-day rain (ridge penalty1; descriptive fit, no causal interpretation). Reference overlap is geometric and excludes mapped parks; scene-specific water/cloud exclusions may differ. Heat labels use central-grid reanalysis and are not official warnings.')


def geometry_diagnostic():
    fig,axes=plt.subplots(2,2,figsize=(12,10),layout='constrained')
    origins=gpd.read_parquet(ROOT/'data/derived/beijing_origins.parquet').to_crs(32650)
    for ax,name,title in zip(axes[0],['beijing','beijingdense'],['a  Original area-based frame','b  Geometry-only diagnostic frame']):
        parks=gpd.read_file(ROOT/'data/derived'/f'{name}_parks.geojson').to_crs(32650)
        ax.scatter(origins.geometry.x/1000,origins.geometry.y/1000,c=np.log10(origins.population_estimate+1),s=12,cmap='Greys',vmin=1,vmax=4.3,alpha=.6,linewidths=0)
        parks.geometry=parks.geometry.scale(.001,.001,origin=(0,0));parks.plot(ax=ax,color='#62b395',edgecolor='#23654b',linewidth=.5)
        ax.set(title=title,xlabel='Easting (km)',ylabel='Northing (km)',aspect='equal')
    a=pd.read_csv(ROOT/'results/beijing_spatial_selection_audit.csv');b=pd.read_csv(ROOT/'results/beijingdense_spatial_selection_audit.csv')
    values=[a[(a.inventory==k)&(a.radius_m==1250)].multiple_reachable_population_weight.iloc[0]*100 for k in ['core20','selected40']]
    values +=[b[(b.inventory==k)&(b.radius_m==1250)].multiple_reachable_population_weight.iloc[0]*100 for k in ['core20','selected40']]
    axes[1,0].bar(range(4),values,color=['#a5c8bb','#62b395','#edb9b7','#d34e55'])
    axes[1,0].set(xticks=range(4),xticklabels=['Original20','Original40','Diagnostic20','Diagnostic40'],ylabel='Multi-source population weight (%)',title='c  Which alternatives are being sampled?')
    for i,v in enumerate(values):axes[1,0].text(i,v+.15,f'{v:.2f}',ha='center',fontsize=9)
    frame=pd.read_csv(ROOT/'results/dense_portfolio_replays.csv')
    for method in ['static','independent','joint']:
        g=frame[(frame.method==method)&(frame.specification=='pci_500_q0')&(frame.access=='geometry_population')&(frame.radius==1250)&(frame.split=='fixed_test_2026')&(frame.threshold_c==1)].sort_values('budget_fraction')
        axes[1,1].plot(g.budget_fraction*100,g.test_coverage*100,'o-',color=COLORS[method],label=method)
    axes[1,1].set(title='d  Same held-out evaluation, diagnostic20',xlabel='Selected share of candidates (%)',ylabel='2026 conditional availability (%)',xticks=[10,25,50]);axes[1,1].legend(frameon=False)
    fig.suptitle('DESIGN DIAGNOSTIC  |  Repair the candidate frame, retain the negatives',fontsize=16,fontweight='bold')
    save(fig,'08_geometry_frame_diagnostic','Post-primary exploratory design diagnostic, not a confirmatory replacement. Candidate selection uses population and open geometry only; same years, QA, thresholds and training/test split. New40 shares9 polygons with original40 (31 additional unique parks); repeated polygons are not independent observations. © OpenStreetMap contributors, Overture Maps Foundation; population © WorldPop R2025A (modelled2025). Road entrances and real service use are not verified.')


if __name__=='__main__':
    theory();maps();thermal();dependence();decisions();sensitivity();attribution()
    if (ROOT/'results/dense_portfolio_replays.csv').exists():geometry_diagnostic()
    print('Saved seven PNG/PDF figure pairs with captions')
