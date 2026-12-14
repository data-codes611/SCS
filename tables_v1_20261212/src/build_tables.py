"""Produce complementary quantitative tables from fixed data and unchanged policies."""
import hashlib
import json
import os
from pathlib import Path
import re

ROOT=Path(__file__).resolve().parents[1]
(ROOT / 'logs').mkdir(parents=True, exist_ok=True)
(ROOT / 'work').mkdir(parents=True, exist_ok=True)
(ROOT / 'figures').mkdir(parents=True, exist_ok=True)
(ROOT / 'tex/tables').mkdir(parents=True, exist_ok=True)

PROJECT=ROOT.parent
for key in ['TEMP','TMP']:os.environ[key]=str(ROOT/'work')
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

V1=PROJECT/'research_v1_20261212'
V2=PROJECT/'research_v2_20261212'
V3=PROJECT/'research_v3_20261212'
SOURCES=set()
TABLES=[]
DAYS=['Mon','Tue','Wed','Thu','Fri','Sat','Sun']
TARGETS=['all_residents','older65','deprived20_areas']
LABEL={'all_residents':'All','older65':'Age65','deprived20_areas':'IMD20'}
METHOD={'static_population':'Population','single_gain_topk':'Topk','coverage_greedy':'Greedy','coverage_milp':'MILP'}


def read(path):
    SOURCES.add(path)
    return pd.read_csv(path)


def quantile(x,w,q):
    x=np.asarray(x,dtype=float);w=np.asarray(w,dtype=float)
    valid=(w>0)&np.isfinite(x)
    assert valid.any()
    x,w=x[valid],w[valid]
    ix=np.argsort(x,kind='stable');x,w=x[ix],w[ix]
    return float(x[min(np.searchsorted(np.cumsum(w),q*w.sum(),side='left'),len(x)-1)])


def register(ident,section,title,frame,headers,integers=(),why='',overlap=''):
    assert len(headers)==len(frame.columns)
    assert not frame.isna().any().any(), (ident,frame.isna().sum().to_dict())
    numerical=frame.select_dtypes(include=np.number)
    assert np.isfinite(numerical.to_numpy()).all()
    frame.to_csv(ROOT/'data'/f'{ident}.csv',index=False,encoding='utf-8-sig')
    TABLES.append(dict(id=ident,section=section,title=title,frame=frame,headers=headers,
                       integers=set(integers),why=why,overlap=overlap))


p=read(PROJECT/'figure_redesign_v4_20261212/data/london_fixed_policy_neighbourhoods.csv')
v=read(V3/'data/derived/venues.csv')
weather=read(V3/'data/derived/weather_hourly.csv')
path=V3/'data/derived/schedules.npz';SOURCES.add(path)
sched=np.load(path)
lower,upper,extension=sched['lower'],sched['upper'],sched['extension']
slots=sched['slots'];hours=slots//60
hot=weather[(weather.year==2026)&~weather.bank_holiday&weather.hour.between(8,21)&(weather.temperature_2m>=28)]
assert len(p)==4994 and p.population.sum()==9122909 and len(v)==250
assert len(hot)==126 and hot.date.nunique()==18
weights=np.array([[len(hot[(hot.weekday==d)&(hot.hour==h)])/4 for h in hours] for d in range(7)])
assert weights.sum()==126
dist=cdist(p[['x','y']],v[['x','y']]);reach=dist<=1000
nearest=dist.min(axis=1)/1000
assert np.array_equal(reach.any(axis=1),p.static_reach)
baselo=np.stack([reach@lower[:,d] for d in range(7)])
basehi=np.stack([reach@upper[:,d] for d in range(7)])
assert np.allclose(np.einsum('dns,ds->n',baselo,weights)/126,p.hot_lower)
assert np.allclose(np.einsum('dns,ds->n',basehi,weights)/126,p.hot_upper)

# Main 1: operating supply and opportunity, rather than coverage/outcome maps.
venue_definite=lower.sum(axis=(1,2))/4
venue_uncertain=(upper&~lower).sum(axis=(1,2))/4
eligible_days=extension.any(axis=2).sum(axis=1)
hot_extension=(extension*weights[None,:,:]).sum(axis=(1,2))
assert set(v.cs_borough).issubset(set(p.borough))
short={'Barking and Dagenham':'Barking & Dagenham','Hammersmith and Fulham':'Hammersmith & Fulham',
       'Kensington and Chelsea':'Kensington & Chelsea','Kingston upon Thames':'Kingston upon Thames',
       'Richmond upon Thames':'Richmond upon Thames'}
rows=[]
for name in sorted(p.borough.unique())+['London total']:
    pm=np.ones(len(p),bool) if name=='London total' else p.borough.eq(name).to_numpy()
    vm=np.ones(len(v),bool) if name=='London total' else v.cs_borough.eq(name).to_numpy()
    gp=p.loc[pm]
    rows.append(dict(Borough=short.get(name,name),LSOAs=int(pm.sum()),Residents_k=gp.population.sum()/1000,
                     Age65_pct=100*gp.older65.sum()/gp.population.sum(),Venues=int(vm.sum()),
                     Definite_h=float(venue_definite[vm].sum()),Uncertain_h=float(venue_uncertain[vm].sum()),
                     Eligible_days=int(eligible_days[vm].sum()),Hot_extra_h=float(hot_extension[vm].sum()),
                     Nearest_P50_km=quantile(nearest[pm],gp.population,.5),
                     Nearest_P90_km=quantile(nearest[pm],gp.population,.9)))
t1=pd.DataFrame(rows)
assert len(t1)==34 and t1.Venues.iloc[:-1].sum()==250 and (t1.Venues.iloc[:-1]==0).sum()==2
register('T1','main',
    'Archived operating supply and extension opportunity across all 33 London boroughs. '
    'Weekly hours are published venue-hours within 08 to 22 local time; hot extra hours are feasible extension hours overlapping the 126 hot replay hours. '
    'Nearest-venue distances are ONS-population-weighted straight-line distances to the fixed 2025 catalogue, not walking times or actual service capacity.',
    t1,['Borough','LSOAs','Residents\\(1000)','Age65\\(percent)','Archived\\venues','Definite\\hours/week','Uncertain\\hours/week',
        'Eligible\\venue-days/week','Hot extra\\venue-hours','Nearest P50\\(km)','Nearest P90\\(km)'],
    ['LSOAs','Venues','Eligible_days'],why='Operational supply, actionable hours and continuous distances by borough.',
    overlap='Figures show geographic locations, coverage shares and policy outcomes; none reports this operating-supply inventory.')

# Main 2: all hot dates, with supply-time opportunities rather than daily population gains.
rows=[]
for date,g in hot.groupby('date',sort=True):
    d=int(g.weekday.iloc[0]);slot_weight=np.array([int(h in set(g.hour))/4 for h in hours])
    overlap=extension[:,d]& (slot_weight[None,:]>0)
    rows.append(dict(Date=date,Max_C=float(g.daily_max_c.iloc[0]),Mean_hot_C=float(g.temperature_2m.mean()),
                     Hot_h=len(g),Start_h=int(g.hour.min()),End_h=int(g.hour.max()+1),
                     Excess_degree_h=float((g.temperature_2m-28).sum()),
                     Definite_venue_h=float((lower[:,d]*slot_weight).sum()),
                     Uncertain_venue_h=float(((upper[:,d]&~lower[:,d])*slot_weight).sum()),
                     Extra_venues=int(overlap.any(axis=1).sum()),Extra_venue_h=float((extension[:,d]*slot_weight).sum())))
t2=pd.DataFrame(rows)
assert len(t2)==18 and t2.Hot_h.sum()==126 and np.isclose(t2.Extra_venue_h.sum(),hot_extension.sum())
register('T2','main',
    'Daily weather and feasible supply-time opportunities on all 18 hot dates in the 2026 replay at 28 °C. '
    'Temperature is central-grid ERA5-Land; clock hours are local. Published opening hours and post-closing extension opportunities are venue-hours, not resident coverage or implemented operation.',
    t2,['Date','Daily max\\(°C)','Mean hot\\(°C)','Hot\\hours','First hot\\hour','Last hot\\end hour','Excess\\(°C h)',
        'Definite\\venue-hours','Uncertain\\venue-hours','Extension\\venues','Hot extra\\venue-hours'],
    ['Hot_h','Start_h','End_h','Extra_venues'],why='Actual replay dates and the size of deployable supply-time opportunities.',
    overlap='Rainclouds display population gains and clocks display aggregate coverage; this table reports weather and unselected supply-time opportunity.')

# Main 3: resident-level breadth and intensity of unchanged social-priority policies.
selected=read(V3/'results/equity_selected_sites.csv')
original=read(V3/'results/equity_policy_tradeoffs.csv')
group_weights={'all_residents':p.population.to_numpy(),'older65':p.older65.to_numpy(),'deprived20_areas':p.deprived20.to_numpy()}
rows=[]
for target in TARGETS:
    gainlo=np.zeros(len(p));gainhi=np.zeros(len(p))
    for d in range(7):
        ids=selected[(selected.target==target)&(selected.weekday==d)].selected_ids.iloc[0]
        ix=np.flatnonzero(v.objectid.isin([int(i) for i in ids.split(',')]))
        assert len(ix)==20
        add=reach[:,ix]@extension[ix,d]
        gainlo+=((add&~basehi[d])*weights[d]).sum(axis=1)
        gainhi+=((add&~baselo[d])*weights[d]).sum(axis=1)
    assert np.all(gainlo<=gainhi+1e-12)
    for group,w in group_weights.items():
        source=original[(original.target==target)&(original.evaluated_group==group)].iloc[0]
        for label,gain,key in [('Lower',gainlo,'gain_lower'),('Upper',gainhi,'gain_upper')]:
            assert abs(float(gain@w)-source[key])<1e-4
            active=(gain>0)&(w>0);population=float(w[active].sum());minutes=gain[active]/18*60
            mass=gain[active]*w[active]
            rows.append(dict(Priority_group_bound=f'{LABEL[target]} / {LABEL[group]} / {label}',
                             Recipient_LSOAs=int(active.sum()),Recipients_k=population/1000,
                             Breadth_pct=100*population/w.sum(),Extra_person_h_k=float(gain@w)/1000,
                             Mean_min=float(np.average(minutes,weights=w[active])),
                             Median_min=quantile(minutes,w[active],.5),P90_min=quantile(minutes,w[active],.9),
                             Yield_person_h=float(gain@w)/720,Effective_LSOAs=float(mass.sum()**2/(mass@mass))))
t3=pd.DataFrame(rows)
assert len(t3)==18 and (t3.Extra_person_h_k>0).all()
register('T3','main',
    'Breadth, intensity and concentration of additional potential service under all fixed social-priority policies, with 720 added venue-hours per policy. '
    'Row labels identify priority, evaluated population and incremental bound; All, Age65 and IMD20 denote all residents, age 65 plus and deprived-area residents. '
    'Minutes are per hot date among potential recipients; policies use the exploratory pooled-hour design and are not re-optimised.',
    t3,['Priority / group / bound','Recipient\\LSOAs','Recipients\\(1000)','Recipient\\share (percent)','Extra person-\\hours (1000)',
        'Mean extra\\minutes','Median extra\\minutes','P90 extra\\minutes','Potential person-\\hours/venue-hour','Effective gain\\LSOAs'],
    ['Recipient_LSOAs'],why='Potential recipient breadth, within-recipient intensity, opportunity yield and concentration.',
    overlap='Policy maps show locations and per-LSOA minutes; no selected figure reports these population-weighted recipient distributions or yield measures.')

# Main 4: geometric options only, separate from park temperature distributions/bounds.
rows=[]
for city in ['beijing','tianjin','shanghai','nanjing','wuhan','guangzhou']:
    path=V1/'data/derived'/f'{city}_geometry_distance.npz';SOURCES.add(path)
    z=np.load(path);distance=z['distance_m'];w=z['population_estimate']
    assert distance.shape[1]==20 and (w>0).all()
    audit=read(V1/'results'/f'{city}_spatial_selection_audit.csv')
    for radius in [833,1250,1667]:
        access=distance<=radius;counts=access.sum(axis=1);any_access=counts>0
        mass=float(w[any_access].sum());multi=float(w[counts>=2].sum());nearest_park=distance.min(axis=1)
        source=audit[(audit.inventory=='core20')&(audit.radius_m==radius)].iloc[0]
        assert np.isclose(mass/w.sum(),source.any_reachable_population_weight)
        assert np.isclose(multi/w.sum(),source.multiple_reachable_population_weight)
        catchments=w@access
        rows.append(dict(City=city.title(),Radius_m=radius,Residents_k=mass/1000,Origins=int(any_access.sum()),
                         Multiple_k=multi/1000,Multiple_pct=100*multi/mass,
                         Mean_options=float(w[any_access]@counts[any_access]/mass),
                         Nearest_P50_m=quantile(nearest_park[any_access],w[any_access],.5),
                         Nearest_P90_m=quantile(nearest_park[any_access],w[any_access],.9),
                         Effective_parks=float(catchments.sum()**2/(catchments@catchments)),
                         Largest_catchment_pct=100*float(catchments.max())/mass))
t4=pd.DataFrame(rows)
assert len(t4)==18
register('T4','main',
    'Geometric park-option richness in six fixed Chinese urban windows at every original radius, using 20 core parks per window and WorldPop 2025 weights. '
    'Distance summaries condition on at least one reachable park; effective parks use catchment participation concentration. '
    'These are geometric opportunities, not temperature success, human cooling or full administrative-city population.',
    t4,['City','Radius\\(m)','Reachable\\residents (1000)','Reachable\\origins','Multiple-source\\residents (1000)',
        'Multiple-source\\share (percent)','Mean park\\options','Nearest P50\\(m)','Nearest P90\\(m)',
        'Effective\\parks','Largest catchment\\share (percent)'],
    ['Radius_m','Origins'],why='Structural availability of alternative park resources and spatial concentration.',
    overlap='The selected park figures concern temperature, information recovery and missing-state service bounds, not geometric option distributions.')

# Appendix 1: all methods/settings, without filtering effects.
a=read(V3/'results/replay_annual.csv')
base=a[a.method=='single_gain_topk'].set_index(['radius_m','threshold_c','k']).gain_lower_pp
rows=[]
for r in a.itertuples():
    days=weather[(weather.year==2026)&~weather.bank_holiday&weather.hour.between(8,21)&(weather.temperature_2m>=r.threshold_c)].date.nunique()
    budget=2*r.k*days
    rows.append(dict(Radius=r.radius_m,Threshold=r.threshold_c,Budget=r.k,Rule=METHOD[r.method],Venue_h=budget,
                     Lower_pp=r.gain_lower_pp,Upper_pp=r.gain_upper_pp,
                     Lower_person_h_k=r.gain_lower_person_hours/1000,
                     Yield=r.gain_lower_person_hours/budget,
                     Delta_mpp=1000*(r.gain_lower_pp-base.loc[(r.radius_m,r.threshold_c,r.k)])))
a1=pd.DataFrame(rows).sort_values(['Radius','Threshold','Budget','Rule'])
assert len(a1)==108
register('A1','appendix','Complete primary policy comparison across all 27 parameter settings and all four rules. '
         'Bounds are schedule uncertainty, not confidence intervals; differences are relative to Topk and mpp denotes one-thousandth of a percentage point.',
         a1,['Radius\\(m)','Threshold\\(°C)','Daily\\venues','Rule','Added\\venue-hours','Lower gain\\(pp)','Upper gain\\(pp)',
             'Lower person-\\hours (1000)','Person-hours /\\venue-hour','Delta vs Topk\\(mpp)'],['Radius','Threshold','Budget','Venue_h'])

# Appendix 2: all design stresses, including unfavourable and zero changes.
a=read(V3/'results/design_stress.csv')
base=a[a.method=='single_gain_topk'].set_index(['scenario','k']).gain_lower_pp
a['Method']=a.method.map(METHOD)
a['Delta_mpp']=[1000*(r.gain_lower_pp-base.loc[(r.scenario,r.k)]) for r in a.itertuples()]
a['Lower_person_h_k']=a.gain_lower_person_hours/1000
a['Upper_person_h_k']=a.gain_upper_person_hours/1000
a['Reachable_k']=a.reachable_population/1000
a2=a[['scenario','k','Method','Reachable_k','test_heat_hours','gain_lower_pp','gain_upper_pp','Lower_person_h_k','Upper_person_h_k','Delta_mpp']].copy()
assert len(a2)==96
register('A2','appendix','Complete design-stress results. Original, four half-grid offsets, strict schedule interpretation, Tier 1 restriction and pooled-hour training are retained. '
         'Population bases differ by design; pooled-hour training is exploratory and was introduced after primary outcomes.',
         a2,['Design','Daily\\venues','Rule','Reachable\\residents (1000)','Hot\\hours','Lower gain\\(pp)','Upper gain\\(pp)',
             'Lower person-\\hours (1000)','Upper person-\\hours (1000)','Delta vs Topk\\(mpp)'],['k','test_heat_hours'])

# Appendix 3: preserve every social exchange, including reductions versus population priority.
a=original.copy();base=a[a.target=='all_residents'].set_index('evaluated_group').gain_lower_pp_all_group
a['Priority']=a.target.map(LABEL);a['Group']=a.evaluated_group.map(LABEL)
a['Delta_pp']=[r.gain_lower_pp_all_group-base.loc[r.evaluated_group] for r in a.itertuples()]
a['Relative_pct']=[100*(r.gain_lower_pp_all_group/base.loc[r.evaluated_group]-1) for r in a.itertuples()]
a['Lower_person_h_k']=a.gain_lower/1000;a['Upper_person_h_k']=a.gain_upper/1000
a3=a[['Priority','Group','gain_lower_pp_all_group','gain_upper_pp_all_group','Lower_person_h_k','Upper_person_h_k','Delta_pp','Relative_pct']]
assert len(a3)==9 and (a3.Delta_pp<0).any()
register('A3','appendix','All nine priority-by-evaluation comparisons on the full ONS London group denominators. '
         'Changes compare the same evaluated group with its population-priority baseline; negative values indicate less additional potential service, not a measured reduction in health.',
         a3,['Priority','Evaluated\\group','Lower gain\\(pp)','Upper gain\\(pp)','Lower person-\\hours (1000)',
             'Upper person-\\hours (1000)','Change vs All\\(pp)','Relative change\\(percent)'])

# Appendix 4: the complete frozen park comparison table, including the removed figure's evidence.
a=read(V2/'results/paired_continuous_differences.csv')
a['Split']=[('F' if st.startswith('forward') else ('R' if st.startswith('replay') else 'L'))+re.search(r'20\d{2}',st).group() for st in a['split']]
a['Comparison']=a.target.str.replace('joint_lower_tail','Tail',regex=False).str.replace('joint','Joint',regex=False)+' vs '+a.baseline
a['Mean_mK']=1000*a.mean_difference_c;a['Tail_mK']=1000*a.lower_tail_difference_c
a['Min_tie_mK']=1000*a.target_ties_all_vs_baseline_ties_min_c
a['Max_tie_mK']=1000*a.target_ties_all_vs_baseline_ties_max_c
a4=a[['city','Split','Comparison','test_dates','Mean_mK','Tail_mK','shared_training_optima','Min_tie_mK','Max_tie_mK']]
assert len(a4)==175 and (a4.Mean_mK<0).any()
register('A4','appendix','All 175 paired park-policy comparisons across the 35 shared-data splits, retaining zero and negative outcomes and tie ranges. '
         'Contrasts are target minus baseline in the potential cooling proxy (mK), so positive values favour the target; split codes F, R and L denote forward, previously viewed replay and exploratory leave-year-out analyses. '
         'Splits and repeated park frameworks are not independent experiments.',
         a4,['Window','Split','Policy comparison','Test\\dates','Mean change\\(mK)','Tail change\\(mK)',
             'Shared training\\optima','Tie minimum\\(mK)','Tie maximum\\(mK)'],['test_dates','shared_training_optima'])

# Appendix 5: explicit weekday support, including the empty Wednesday training cell.
rows=[]
for year in [2024,2025,2026]:
    for d in range(7):
        g=weather[(weather.year==year)&~weather.bank_holiday&weather.hour.between(8,21)&(weather.weekday==d)]
        h=g[g.temperature_2m>=28]
        rows.append(dict(Year=year,Day=DAYS[d],Dates=int(g.date.nunique()),Hot_dates=int(h.date.nunique()),
                         Hot_h=len(h),Degree_h=float((h.temperature_2m-28).sum()),
                         Morning_h=int(h.hour.between(8,11).sum()),Midday_h=int(h.hour.between(12,15).sum()),
                         Afternoon_h=int(h.hour.between(16,19).sum()),Evening_h=int(h.hour.between(20,21).sum())))
a5=pd.DataFrame(rows)
assert a5[(a5.Year<2026)&a5.Day.eq('Wed')].Hot_h.sum()==0
register('A5','appendix','Weekday heat-sample support at 28 °C over the fixed 08 to 22 local-time window, excluding the designated August bank holiday. '
         'The 2024 to 2025 Wednesday training total is zero; 2026 results are retrospective replay. Hour bins are disjoint and sum to hot hours.',
         a5,['Year','Weekday','Observed\\dates','Hot\\dates','Hot\\hours','Excess\\(°C h)',
             '08 to 12\\hot hours','12 to 16\\hot hours','16 to 20\\hot hours','20 to 22\\hot hours'],
         ['Year','Dates','Hot_dates','Hot_h','Morning_h','Midday_h','Afternoon_h','Evening_h'])


def escape(text):
    result=str(text)
    for a,b in [('&',r'\&'),('%',r'\%'),('_',r'\_'),('#',r'\#')]:result=result.replace(a,b)
    return result


def display(value,column,integers):
    if isinstance(value,str):
        if column=='scenario':
            value={'original':'Original','grid_NE':'Grid NE','grid_NW':'Grid NW','grid_SE':'Grid SE','grid_SW':'Grid SW',
                   'strict_unmarked_clock':'Strict clock','tier1_only':'Tier 1','pooled_hour_training':'Pooled hours'}[value]
        return escape(value)
    x=float(value)
    if column in integers:
        assert np.isclose(x,round(x))
        if column=='Year':return str(int(round(x)))
        return f'{int(round(x)):,}'
    if abs(x)<.005:x=0.
    return f'{x:,.2f}'


for table in TABLES:
    frame=table['frame'];ncol=len(frame.columns)
    first_width='42mm' if table['id']=='T3' else ('35mm' if table['id']=='T1' else ('23mm' if table['id']=='A4' else '25mm'))
    specs='p{'+first_width+'}'+'r'*(ncol-1)
    if table['id']=='A4':specs='p{27mm}p{15mm}p{44mm}'+'r'*(ncol-3)
    # Header strings use double backslashes as explicit line breaks, not row data.
    header=' & '.join(r'\shortstack[l]{'+h.replace('\\',r'\\').replace('&',r'\&').replace('%',r'\%')+'}' for h in table['headers'])+r' \\'
    # Explicit appendix continuation pages avoid longtable's failing page-split glue.
    chunks=[frame] if table['section']=='main' else [frame.iloc[i:i+30] for i in range(0,len(frame),30)]
    lines=[]
    for chunk_number,chunk in enumerate(chunks):
        lines += [r'\clearpage',r'\begingroup',r'\fontsize{9}{10.5}\selectfont',
                  r'\setlength{\tabcolsep}{3.0pt}',r'\renewcommand{\arraystretch}{1.10}',r'\centering']
        if chunk_number==0:
            lines += [r'\pdfbookmark[0]{Table '+table['id']+'}{table'+table['id']+'}',
                      r'\setcounter{table}{'+str(int(table['id'][1:])-1)+'}',
                      r'\captionof{table}{'+escape(table['title'])+r'}\label{tab:'+table['id']+'}']
        else:
            lines.append(r'\captionof*{table}{\textbf{Table '+table['id']+r' continued.} '+escape(table['title'])+'}')
        lines += [r'\begin{tabular}{'+specs+'}',r'\toprule',header,r'\midrule']
        for i,row in enumerate(chunk.itertuples(index=False,name=None)):
            if table['id']=='T1' and i==len(frame)-1:lines.append(r'\midrule')
            lines.append(' & '.join(display(value,column,table['integers']) for value,column in zip(row,frame.columns))+r' \\')
        lines += [r'\bottomrule',r'\end{tabular}',r'\par',r'\endgroup']
    (ROOT/'tex/tables'/f'{table["id"]}.tex').write_text('\n'.join(lines)+'\n',encoding='utf-8')

preamble=r'''\documentclass[10pt,a4paper,landscape]{article}
\usepackage[margin=14mm]{geometry}
\usepackage{fontspec}
\setmainfont{Times New Roman}
\usepackage{booktabs,longtable,array}
\usepackage[font=small,labelfont=bf,justification=raggedright,singlelinecheck=false]{caption}
\usepackage[hidelinks,unicode]{hyperref}
\captionsetup{hypcap=false}
\pagestyle{empty}
\setlength{\LTleft}{\fill}
\setlength{\LTright}{\fill}
\setlength{\LTpre}{0pt}
\setlength{\LTpost}{0pt}
\begin{document}
'''
for section,filename in [('main','main_tables.tex'),('appendix','appendix_tables.tex')]:
    setup='' if section=='main' else r'\renewcommand{\thetable}{A\arabic{table}}'+'\n'
    content=preamble+setup+'\n'.join(r'\input{tables/'+t['id']+'}' for t in TABLES if t['section']==section)+'\n'+r'\end{document}'+'\n'
    (ROOT/'tex'/filename).write_text(content,encoding='utf-8')

metadata=[]
for t in TABLES:
    f=t['frame'];numeric=f.select_dtypes(include=np.number)
    metadata.append(dict(id=t['id'],section=t['section'],rows=len(f),columns=len(f.columns),numeric_columns=len(numeric.columns),
                         missing_cells=int(f.isna().sum().sum()),why=t['why'],figure_overlap=t['overlap'],
                         unique_numeric_values={c:int(numeric[c].nunique()) for c in numeric},
                         negative_cells=int((numeric<0).sum().sum()),zero_cells=int((numeric==0).sum().sum())))
(ROOT/'logs/table_inventory.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding='utf-8')
pd.DataFrame([dict(path=p.relative_to(PROJECT).as_posix(),bytes=p.stat().st_size,
                   sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in sorted(SOURCES)]).to_csv(ROOT/'logs/source_manifest.csv',index=False)
print(json.dumps(dict(status='data_and_tex_ready',tables=[{k:t[k] for k in ['id','rows','columns','missing_cells','negative_cells']} for t in metadata]),ensure_ascii=False,indent=2))
