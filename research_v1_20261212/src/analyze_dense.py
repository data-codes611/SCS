"""Keep post-primary geometry repair separate from six-city primary evidence."""
import json
import time
import pandas as pd
import psutil
from analyze_replay import ROOT,load_city,diagnostic,portfolio_replays
from supplementary import paired_decisions,exact_primary,null_permutations,missing_portfolio_bounds,matched_measurement,covariance_and_missingness

started=time.monotonic();city=json.loads((ROOT/'protocol/dense_frame_city.json').read_text())
panels,audit=load_city(city)
pd.DataFrame([audit]).to_csv(ROOT/'results/dense_thermal_sample_audit.csv',index=False)
dd=[];rr=[];daily=[];selected=[]
for panel in panels:
    dd.extend(diagnostic(panel))
    full=panel['specification']=='pci_500_q0' and panel['radius']==1250 and panel['access']=='geometry_population'
    r,d,s=portfolio_replays(panel,full);rr.extend(r);daily.extend(d);selected.extend(s)
for file,rows in [('joint_diagnostics',dd),('portfolio_replays',rr),('portfolio_daily',daily),('selected_portfolios',selected)]:
    pd.DataFrame(rows).to_csv(ROOT/'results'/f'dense_{file}.csv',index=False)
if daily:
    paired_decisions('dense_')
    bounds,paired=missing_portfolio_bounds(city,'dense_')
    pd.DataFrame(bounds).to_csv(ROOT/'results/dense_missing_portfolio_bounds.csv',index=False)
    pd.DataFrame(paired).to_csv(ROOT/'results/dense_missing_paired_bounds.csv',index=False)
primary=next((p for p in panels if p['specification']=='pci_500_q0' and p['radius']==1250 and p['access']=='geometry_population'),None)
if primary:
    pd.DataFrame(exact_primary(primary)).to_csv(ROOT/'results/dense_exact_primary.csv',index=False)
    n,s=null_permutations(primary)
    pd.DataFrame(n).to_csv(ROOT/'results/dense_null_permutation_summary.csv',index=False)
    pd.DataFrame(s).to_csv(ROOT/'results/dense_null_permutation_samples.csv',index=False)
p,q,h=covariance_and_missingness(city,panels)
for file,rows in [('pair_covariance_decomposition',p),('qa_sensitivity_audit',q),('heat_observation_audit',h),('matched_measurement_sensitivity',matched_measurement(city))]:
    pd.DataFrame(rows).to_csv(ROOT/'results'/f'dense_{file}.csv',index=False)
(ROOT/'logs/dense_analysis_resources.json').write_text(json.dumps({'wall_seconds':time.monotonic()-started,'peak_working_set_bytes':psutil.Process().memory_info().peak_wset},indent=2))
print(json.dumps(audit,indent=2));print('Dense replay rows',len(rr),flush=True)
