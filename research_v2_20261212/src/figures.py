"""Figures distinguish empirical values, model uncertainty and missing-state bounds."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import pymupdf
from research_core import ROOT,CITIES

ORDER=[c['id'] for c in CITIES]
NAMES={c['id']:c['name'] for c in CITIES};NAMES['beijingdense']='Beijing diagnostic'
TEST=['beijing','tianjin','shanghai','beijingdense']
PALETTE=['#467cb4','#dc9250','#439c8b','#c85666']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold',
                     'text.color':'#23364a','axes.labelcolor':'#34465a','axes.edgecolor':'#a6b1bd','figure.facecolor':'white','savefig.facecolor':'white','pdf.fonttype':42,'svg.fonttype':'none'})


def read(name):return pd.read_csv(ROOT/'results'/f'{name}.csv')


def save(fig,name,caption):
    fig.savefig(ROOT/'figures'/f'{name}.pdf',bbox_inches='tight')
    fig.savefig(ROOT/'figures'/f'{name}.png',dpi=220,bbox_inches='tight')
    (ROOT/'figures'/f'{name}.txt').write_text(caption,encoding='utf-8');plt.close(fig)


def structure():
    f=read('zero_effect_decomposition');f=f[(f['sample']=='all_complete')&(f.threshold_c==1)].set_index('city').reindex(ORDER)
    fig,axes=plt.subplots(1,2,figsize=(13,5),layout='constrained')
    keys=['no_reachable','single_reachable','multi_sure_success','multi_atmost_one_uncertain','multi_atleast_two_uncertain']
    colors=['#e1e6eb','#80acd0','#e4a568','#9ac8b8','#c85060']
    labels=['No reachable park','Single reachable park','Multiple, a sampled sure success','Multiple, ≤1 uncertain source','Multiple, ≥2 uncertain sources']
    left=np.zeros(7)
    for key,color,label in zip(keys,colors,labels):
        value=f[key].fillna(0).to_numpy()*100;axes[0].barh(range(7),value,left=left,color=color,label=label,height=.63);left+=value
    axes[0].set(yticks=range(7),yticklabels=[NAMES[c] for c in ORDER],xlabel='Share of total population weight (%)',xlim=(0,100),title='a  Space and empirical threshold saturation')
    axes[0].invert_yaxis()
    for i,city in enumerate(ORDER):
        if not np.isfinite(f.loc[city,'dates']):
            axes[0].text(50,i,'No complete core20 date',ha='center',va='center',fontsize=9)
    for i,city in enumerate(ORDER):
        g=f.loc[city];multi=g.multi_sure_success+g.multi_atmost_one_uncertain+g.multi_atleast_two_uncertain
        if not np.isfinite(multi) or multi<=0:continue
        eligible=g.multi_atleast_two_uncertain/multi*100
        axes[1].barh(i,eligible,color='#c85060',height=.6)
        axes[1].text(eligible+.3,i,f'{eligible:.3f}%',va='center',fontsize=9)
    axes[1].set(yticks=range(7),yticklabels=[],xlabel='Within multi-source population weight (%)',title='b  At least two nondegenerate sources, no sure success',xlim=(0,12));axes[1].invert_yaxis()
    fig.suptitle('WHY BINARY GAINS VANISH  |  A structural decomposition',fontsize=16,fontweight='bold')
    fig.legend(*axes[0].get_legend_handles_labels(),loc='outside lower center',ncol=3,frameon=False,fontsize=8)
    save(fig,'01_structural_decomposition','1°C comparison threshold, core20 and1250m geometric radius, all complete summer dates. Empirical p=1 means every retained observation passed; it does not mean true failure is impossible. Guangzhou lacks a complete core20 date. Only the final category can have a positive marginal dependence envelope. Weights refer to modelled population, not measured use.')


def continuous():
    f=read('continuous_calibration');f=f[f['sample']=='all_complete']
    fig,axes=plt.subplots(1,2,figsize=(13,5),layout='constrained')
    for ax,group,title in zip(axes,['all_population','multi_source_population'],['a  Total population weights','b  Conditional on multiple reachable parks']):
        g=f[f['group']==group].set_index('city').reindex(ORDER)
        for i,city in enumerate(ORDER):
            row=g.loc[city]
            if not np.isfinite(row.dates):continue
            ax.plot([-row.continuous_impact_bound_c,row.continuous_impact_bound_c],[i,i],color='#d2dde7',lw=7,solid_capstyle='round')
            ax.scatter(row.independent_minus_joint_c,i,color='#c85666',s=48,zorder=3)
            if group=='multi_source_population':ax.text(.98,1-(i+.5)/7,f'weight={row.population_mass*100:.2f}%',transform=ax.transAxes,ha='right',va='center',fontsize=8)
        ax.axvline(0,color='#8f9daa',lw=1,ls='--');ax.set(yticks=range(7),yticklabels=[NAMES[c] for c in ORDER] if group=='all_population' else [],xlabel='Independent − joint expected best contrast (°C proxy)',title=title);ax.invert_yaxis();ax.grid(axis='x',alpha=.15)
    fig.legend(handles=[Line2D([0],[0],color='#d2dde7',lw=7,label='Empirical marginal dependence envelope, ±D'),Line2D([0],[0],color='#c85666',marker='o',lw=0,label='Observed same-date calibration difference')],loc='outside lower center',ncol=2,frameon=False,fontsize=9)
    fig.suptitle('CONTINUOUS SERVICE  |  No cooling threshold is required',fontsize=16,fontweight='bold')
    save(fig,'02_continuous_calibration','Exact tail integrals preserve each park’s complete empirical marginal distribution. Grey intervals are deterministic identification envelopes given those marginals, not confidence intervals. The right panel changes the population denominator, whose share is shown; the two panels use different horizontal scales. °C denotes a population-weighted surface-contrast proxy, not experienced air-temperature reduction.')


def certificates():
    f=read('continuous_decision_certificates');f=f[f.split=='replay_2026'].set_index('city').reindex(TEST)
    stress=read('marginal_uncertainty_stress')
    fig,axes=plt.subplots(1,2,figsize=(13,5),layout='constrained')
    for i,city in enumerate(TEST):
        row=f.loc[city];value=row.certification_margin_c
        axes[0].barh(i,value,color='#439c8b' if value>=-1e-10 else '#c85666',height=.55)
        axes[0].text(value+(0.00012 if value>=0 else -.00012),i,f'{value:+.5f}',ha='left' if value>=0 else 'right',va='center',fontsize=9)
        for cap,style in [(10,'-'),(20,'--')]:
            g=stress[(stress.city==city)&(stress.nominal_support_c==cap)&(stress.scenario!='hypothetical_iid_DKW20_95')].sort_values('epsilon')
            axes[1].plot(g.epsilon,g.regret_upper_c/row.independent_optimum_score_c*100,style,color=PALETTE[i],marker='o',lw=1.7,label=NAMES[city] if cap==10 else None)
    axes[0].axvline(0,color='#8f9daa',lw=1);axes[0].set(yticks=range(4),yticklabels=[NAMES[c] for c in TEST],xlabel='Selected lower − best competitor upper (°C proxy)',title='a  Given empirical marginals: positive certifies ranking');axes[0].invert_yaxis();axes[0].margins(x=.25)
    axes[1].set(xlabel='Allowed CDF error ε (scenario, not measured error)',ylabel='Regret upper / empirical independent objective (%)',title='b  Marginal uncertainty removes the certificate',xticks=[0,.05,.1,.2]);axes[1].legend(frameon=False,fontsize=8);axes[1].grid(alpha=.15)
    axes[1].text(.98,.03,'Solid: B≥10°C   Dashed: B≥20°C\nB also ≥largest training contrast',transform=axes[1].transAxes,ha='right',va='bottom',fontsize=8)
    fig.suptitle('VALUATION ≠ ALLOCATION  |  Which robustness is actually established?',fontsize=16,fontweight='bold')
    save(fig,'03_decision_certificates','Left: valid but not necessarily sharp integrated Fréchet bounds for all15504 size-five portfolios; empirical2022–24 marginals treated as known. A negative margin fails a sufficient certificate and does not prove a different portfolio is better. Right: allowed marginal CDF perturbations with explicit future-support caps; bounds are scenarios, not measured regret or climate confidence. These are not future health guarantees.')


def decisions():
    f=read('paired_continuous_differences');f=f[f.split=='replay_2026']
    columns=[('joint','mean','mean_difference_c'),('joint','independent','mean_difference_c'),('joint','static','mean_difference_c'),
             ('joint_lower_tail','joint','mean_difference_c'),('joint_lower_tail','joint','lower_tail_difference_c')]
    labels=['Joint − mean\nexpected service','Joint − independent\nexpected service','Joint − spatial\nexpected service','Tail − joint\nexpected service','Tail − joint\nlower-tail service']
    matrix=np.full((4,5),np.nan);counts=[]
    for i,city in enumerate(TEST):
        g=f[f.city==city];counts.append(int(g.test_dates.iloc[0]))
        for j,(target,baseline,outcome) in enumerate(columns):matrix[i,j]=g[(g.target==target)&(g.baseline==baseline)][outcome].iloc[0]
    fig,ax=plt.subplots(figsize=(13,5),layout='constrained');limit=max(abs(matrix.min()),abs(matrix.max()))
    im=ax.imshow(matrix,cmap='RdBu_r',vmin=-limit,vmax=limit,aspect='auto')
    for i in range(4):
        for j in range(5):ax.text(j,i,f'{matrix[i,j]:+.5f}',ha='center',va='center',fontsize=11,color='white' if abs(matrix[i,j])>.65*limit else '#23364a')
    ax.set(xticks=range(5),xticklabels=labels,yticks=range(4),yticklabels=[f'{NAMES[c]} (n={n})' for c,n in zip(TEST,counts)])
    fig.colorbar(im,ax=ax,shrink=.8,label='Difference in population-weighted contrast proxy (°C)')
    ax.set_title('EXACT PORTFOLIOS  |  Keep the gains, zeros and losses separate',fontsize=16,pad=18)
    save(fig,'04_exact_decision_differences','Exact enumeration, core20, budget5,2022–24 training and already-viewed2026 replay. Both joint and independent methods preserve full empirical intensity distributions; mean and spatial are separate baselines. Tail method maximises the lowest25% of date-level aggregate proxy with fractional observations. Results are point comparisons on3/1/1/4 dates, not statistically established future improvements. Every main2026 training optimum was unique under1e-10 tolerance.')


def missing():
    f=read('date_observability');f=f[f.threshold_c==1];g=f.groupby('city')[['global_core_complete','identified_fraction_within_reachable','reachable_population_weight']].mean().reindex(ORDER)
    b=read('joint_missing_bounds');b=b[(b.year==2026)&(b.threshold_c==1)&(b.baseline=='independent_observed')].groupby('city')[['lower','upper','local_relaxation_lower','local_relaxation_upper']].mean().reindex(ORDER)
    fig,axes=plt.subplots(1,2,figsize=(13,5.5),layout='constrained');y=np.arange(7)
    axes[0].barh(y-.16,g.global_core_complete*100,height=.3,color='#8499ad',label='Usable event opportunities under the whole-core20 gate')
    axes[0].barh(y+.16,g.identified_fraction_within_reachable*100,height=.3,color='#439c8b',label='Identified event opportunities using local evidence')
    axes[0].set(yticks=y,yticklabels=[NAMES[c] for c in ORDER],xlabel='Reachable population × catalogue-date opportunities (%)',xlim=(0,100),title='a  Global complete cases discard local information');axes[0].invert_yaxis()
    fig.legend(*axes[0].get_legend_handles_labels(),loc='outside lower center',ncol=1,frameon=False,fontsize=8)
    for i,city in enumerate(ORDER):
        row=b.loc[city];axes[1].plot([row.lower*100,row.upper*100],[i,i],lw=7,color='#9eb3c7',solid_capstyle='round')
        axes[1].scatter([row.lower*100,row.upper*100],[i,i],s=22,color='#315f85',zorder=3)
    axes[1].set(yticks=y,yticklabels=[],xlabel='2026 joint-lower − observed-marginal coverage (pp)',title='b  Shared missing-state bounds remain inconclusive');axes[1].axvline(0,color='#8b98a7',ls='--',lw=1);axes[1].invert_yaxis();axes[1].grid(axis='x',alpha=.15)
    fig.suptitle('MISSING OBSERVATIONS  |  Identify what the data can actually decide',fontsize=16,fontweight='bold')
    save(fig,'05_observability_and_bounds','Left uses the same reachable-population × catalogue-date denominator for both bars. The global gate retains all origins only on globally complete dates, so its weighted fraction equals the global complete-date fraction. Local rules identify known success or fully observed local sources without imputing any temperature. Geographically unserved known-zero units are excluded. Right: sharp shared-park bounds over2026 catalogue dates for fixed trained portfolios; zero intervals can result from identical selections. All720 MILPs were optimal and did not tighten simpler pointwise bounds here; strict-tightening ability was verified separately.')


def measurement():
    f=read('matched_continuous_sensitivity')
    fields=['pci_300_q0','pci_700_q0','pci_land_500_q0','pci_core_500_q0','pci_farcloud_500_q0','pci_500_q3']
    labels=['300m reference','700m reference','Remove park water','Park interior','Cloud distance ≥1km','Original ST_QA ≤3K']
    matrix=np.full((7,6),np.nan);counts=np.zeros((7,6),int)
    for i,city in enumerate(ORDER):
        for j,field in enumerate(fields):
            g=f[(f.city==city)&(f.alternative==field)&(f.version=='alternative')]
            if len(g):matrix[i,j]=g.independent_minus_joint_c.iloc[0];counts[i,j]=int(g.matched_dates.iloc[0])
    fig,ax=plt.subplots(figsize=(13,6),layout='constrained');cmap=plt.colormaps['RdBu_r'].copy();cmap.set_bad('#e1e6eb')
    limit=max(.001,float(np.nanmax(abs(matrix))));im=ax.imshow(matrix,cmap=cmap,vmin=-limit,vmax=limit,aspect='auto')
    for i in range(7):
        for j in range(6):
            label=f'{matrix[i,j]:+.4f}\nn={counts[i,j]}' if np.isfinite(matrix[i,j]) else 'No common\ndate'
            ax.text(j,i,label,ha='center',va='center',fontsize=9,color='white' if np.isfinite(matrix[i,j]) and abs(matrix[i,j])>.65*limit else '#23364a')
    ax.set(xticks=range(6),xticklabels=labels,yticks=range(7),yticklabels=[NAMES[c] for c in ORDER]);ax.tick_params(axis='x',rotation=18)
    fig.colorbar(im,ax=ax,shrink=.8,label='Independent − joint expected contrast (°C proxy)')
    ax.set_title('MEASUREMENT CHECKS  |  Compare the same observed dates',fontsize=16,pad=18)
    save(fig,'06_matched_measurement','Each cell uses the intersection of primary and alternative complete dates. Colour gives the alternative calibration difference, with both primary and alternative numeric values saved in matched_continuous_sensitivity.csv. Different columns can have different intersections. n=1 is descriptive, not an uncertainty estimate. Grey is no common date; it is not zero bias. ST_QA is an absolute-temperature uncertainty diagnostic, not PCI standard error.')


if __name__=='__main__':
    structure();continuous();certificates();decisions();missing();measurement()
    atlas=pymupdf.open()
    for path in sorted((ROOT/'figures').glob('*.pdf')):
        with pymupdf.open(path) as source:atlas.insert_pdf(source)
    assert len(atlas)==6
    (ROOT.parent / 'outputs').mkdir(exist_ok=True)
    atlas.save(ROOT.parent/'outputs/SCS_v2_Figure_Atlas.pdf')
    print('Saved six PNG/PDF pairs and six-page vector atlas on D drive')
