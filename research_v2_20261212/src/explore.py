"""Second-round diagnostics and exact continuous portfolios; all extensions exploratory."""
import json
import time

import numpy as np
import pandas as pd
import psutil

from research_core import ROOT,V1,CITIES,load,complete_calibration,enumerate_objectives,joint_curves,lower_tail


def structure(data):
    x=data['matrix'];r=data['reach'];w=data['weights'];dates=data['dates']
    valid=np.isfinite(x).all(axis=1);rows=[];finite=[]
    selections={'all_complete':valid,'training_complete':valid&(dates.year<=2024),'hot_complete':valid&data['hot']}
    for sample,mask in selections.items():
        if not mask.any():continue
        for threshold in [.5,1,2]:
            p=(x[mask]>=threshold).mean(axis=0)
            count=r.sum(axis=1);sure=(r&(p==1)[None,:]).any(axis=1);uncertain=(r&((p>0)&(p<1))[None,:]).sum(axis=1)
            category={'no_reachable':count==0,'single_reachable':count==1,'multi_sure_success':(count>=2)&sure,
                      'multi_atmost_one_uncertain':(count>=2)&~sure&(uncertain<=1),'multi_atleast_two_uncertain':(count>=2)&~sure&(uncertain>=2)}
            assert np.all(np.sum(list(category.values()),axis=0)==1)
            active=(x[mask]>=threshold)[:,None,:]&r[None,:,:];p_origin=p[None,:]*r
            actual=active.any(axis=2).mean(axis=0);ind=1-np.prod(1-p_origin,axis=1)
            low=p_origin.max(axis=1);high=np.minimum(1,p_origin.sum(axis=1));envelope=np.maximum(ind-low,high-ind)
            assert np.array_equal(envelope>1e-12,category['multi_atleast_two_uncertain'])
            rows.append({'city':data['city']['id'],'sample':sample,'dates':int(mask.sum()),'threshold_c':threshold,
                         **{key:float(value@w) for key,value in category.items()},'optimism':float((ind-actual)@w),'dependence_bound':float(envelope@w)})
            if sample=='training_complete':
                for j,park in enumerate(data['ids']):
                    if p[j]==1:
                        n=int(mask.sum())
                        finite.append({'city':data['city']['id'],'park_id':int(park),'threshold_c':threshold,'observed_dates':n,'successes':n,
                                       'iid_one_sided_95_failure_upper':1-.05**(1/n),'iid_family20_95_failure_upper':1-(.05/20)**(1/n),
                                       'scope':'hypothetical iid Bernoulli sensitivity only; clear-sky selection and dependence not certified'})
    return rows,finite


def calibration(data):
    x=data['matrix'];valid=np.isfinite(x).all(axis=1);r=data['reach'];w=data['weights'];dates=data['dates'];rows=[]
    for sample,mask in [('all_complete',valid),('training_complete',valid&(dates.year<=2024)),('validation_2025',valid&(dates.year==2025)),
                        ('replay_2026',valid&(dates.year==2026)),('hot_complete',valid&data['hot'])]:
        if not mask.any():continue
        y=np.maximum(x[mask],0)
        for group,included in [('all_population',np.ones(len(w),bool)),('reachable_population',r.any(axis=1)),('multi_source_population',r.sum(axis=1)>=2)]:
            mass=float(w[included].sum())
            if mass<=0:continue
            weights=w[included]/mass
            stats=complete_calibration(y,r[included],weights)
            rows.append({'city':data['city']['id'],'sample':sample,'group':group,'dates':int(mask.sum()),'population_mass':mass,**stats})
    return rows


def measurement(data):
    primary=data['matrix'];r=data['reach'];w=data['weights'];rows=[]
    for field,alternative in data['fields'].items():
        valid=np.isfinite(primary).all(axis=1)&np.isfinite(alternative).all(axis=1)
        if not valid.any():
            rows.append({'city':data['city']['id'],'alternative':field,'matched_dates':0});continue
        for version,x in [('primary',primary),('alternative',alternative)]:
            rows.append({'city':data['city']['id'],'alternative':field,'version':version,'matched_dates':int(valid.sum()),
                         **complete_calibration(np.maximum(x[valid],0),r,w)})
    return rows


def observability(data):
    x=data['matrix'];r=data['reach'];w=data['weights'];dates=data['dates'];missing=~np.isfinite(x)
    local_missing=missing.astype(int)@r.T;global_complete=~missing.any(axis=1);rows=[];local=[]
    reachable_mass=float(r.any(axis=1)@w)
    for threshold in [.5,1,2]:
        known_success=(x>=threshold).astype(int)@r.T>0
        identified=known_success|(local_missing==0)
        for t,date in enumerate(dates):
            rows.append({'city':data['city']['id'],'date':date.strftime('%Y-%m-%d'),'year':date.year,'hot35':bool(data['hot'][t]),'threshold_c':threshold,
                         'global_core_complete':bool(global_complete[t]),'all_population_event_identified':float(identified[t]@w),
                         'reachable_event_identified':float((identified[t]&r.any(axis=1))@w),'known_success_weight':float(known_success[t]@w),
                         'reachable_population_weight':reachable_mass,'identified_fraction_within_reachable':float((identified[t]&r.any(axis=1))@w/reachable_mass) if reachable_mass>0 else np.nan,
                         'unknown_event_weight':float((~identified[t])@w)})
        for i,(rr,ww) in enumerate(zip(r,w)):
            count=int(rr.sum());n=int((local_missing[:,i]==0).sum());nid=int(identified[:,i].sum())
            local.append({'city':data['city']['id'],'pattern':i,'population_weight':float(ww),'reachable_parks':count,'threshold_c':threshold,
                          'catalogue_dates':len(dates),'globally_complete_dates':int(global_complete.sum()),'locally_complete_dates':n,'identified_event_dates':nid})
    return rows,local


def exact_portfolios(data):
    valid=np.isfinite(data['matrix']).all(axis=1);dates=data['dates'][valid];y=np.maximum(data['matrix'][valid],0)
    rows=[];ties=[];differences=[];certificates=[]
    if len(y)<2:return rows,ties,differences,certificates
    splits=[('forward_2025',dates.year<=2024,dates.year==2025),('replay_2026',dates.year<=2024,dates.year==2026)]
    splits.extend((f'exploratory_leave_{year}',dates.year!=year,dates.year==year) for year in np.unique(dates.year))
    for split,train,test in splits:
        if train.sum()<2 or not test.any():continue
        combos,train_curves,objectives,cache_count,identification=enumerate_objectives(y[train],data['reach'],data['weights'])
        test_curves=joint_curves(y[test],data['reach'],data['weights'],combos)
        test_mean=test_curves.mean(axis=0);test_tail=lower_tail(test_curves)
        sets={};chosen={}
        for method,objective in objectives.items():
            optimal=np.flatnonzero(objective>=objective.max()-1e-10);index=int(optimal[0]);sets[method]=set(optimal);chosen[method]=index
            s=combos[index];base={'city':data['city']['id'],'split':split,'method':method,'train_dates':int(train.sum()),'test_dates':int(test.sum()),
                                 'budget':5,'enumerated_combinations':len(combos),'unique_local_subsets':cache_count,'train_objective':float(objective[index])}
            rows.append({**base,'test_expected_best_c':float(test_mean[index]),'test_lower_tail_c':float(test_tail[index]),
                         'selected_park_ids':json.dumps([int(data['ids'][j]) for j in s]),'test_dates_list':json.dumps(dates[test].strftime('%Y-%m-%d').tolist()),
                         'test_daily_service':json.dumps(test_curves[:,index].tolist())})
            ties.append({**base,'training_ties':len(optimal),'test_expected_best_min_c':float(test_mean[optimal].min()),'test_expected_best_max_c':float(test_mean[optimal].max()),
                         'test_lower_tail_min_c':float(test_tail[optimal].min()),'test_lower_tail_max_c':float(test_tail[optimal].max()),
                         'selection_rule':'first lexicographic index in fixed training-QA order; test outcomes do not break ties'})
        for target,baseline in [('joint','independent'),('joint','mean'),('joint','static'),('joint_lower_tail','joint'),('joint_lower_tail','independent')]:
            curve=test_curves[:,chosen[target]]-test_curves[:,chosen[baseline]]
            draw=np.random.default_rng(20261212).integers(0,test.sum(),(2000,test.sum()))
            low,high=np.quantile(curve[draw].mean(axis=1),[.025,.975]) if test.sum()>1 else (np.nan,np.nan)
            differences.append({'city':data['city']['id'],'split':split,'target':target,'baseline':baseline,'test_dates':int(test.sum()),
                                'mean_difference_c':float(curve.mean()),'lower_tail_difference_c':float(test_tail[chosen[target]]-test_tail[chosen[baseline]]),
                                'conditional_boot_low_c':low,'conditional_boot_high_c':high,'shared_training_optima':len(sets[target]&sets[baseline]),
                                'same_canonical_selection':chosen[target]==chosen[baseline],
                                'target_ties_all_vs_baseline_ties_min_c':float(test_mean[list(sets[target])].min()-test_mean[list(sets[baseline])].max()),
                                'target_ties_all_vs_baseline_ties_max_c':float(test_mean[list(sets[target])].max()-test_mean[list(sets[baseline])].min())})
        index=chosen['independent'];competitors=np.arange(len(combos))!=index
        upper_regret=max(0.,float(identification['upper'][competitors].max()-identification['lower'][index]))
        certificates.append({'city':data['city']['id'],'split':split,'train_dates':int(train.sum()),'test_dates':int(test.sum()),
                             'independent_optimum_score_c':float(objectives['independent'][index]),'observed_joint_regret_c':float(objectives['joint'].max()-objectives['joint'][index]),
                             'selected_marginal_lower_c':float(identification['lower'][index]),'selected_marginal_upper_c':float(identification['upper'][index]),
                             'selected_impact_bound_c':float(identification['impact_envelope'][index]),'robust_regret_upper_c':upper_regret,
                             'best_competitor_upper_c':float(identification['upper'][competitors].max()),'certification_margin_c':float(identification['lower'][index]-identification['upper'][competitors].max()),
                             'ranking_certified_for_empirical_marginals':upper_regret<=1e-10,'basis':'empirical complete-training marginals; not a future or sampling-uncertainty guarantee'})
        if split=='replay_2026':
            np.savez_compressed(ROOT/'results'/f'{data["city"]["id"]}_continuous_enumeration.npz',combos=combos,park_ids=data['ids'],train_curves=train_curves,test_curves=test_curves,**objectives)
        print('Exact',data['city']['id'],split,'train/test',int(train.sum()),int(test.sum()),'local subsets',cache_count,flush=True)
    return rows,ties,differences,certificates


def main():
    started=time.monotonic();structure_rows=[];finite=[];cal=[];matched=[];obs=[];local=[];port=[];ties=[];diff=[];audit=[];cert=[]
    for city in CITIES:
        data=load(city);ss,ff=structure(data);structure_rows.extend(ss);finite.extend(ff)
        cal.extend(calibration(data));matched.extend(measurement(data));oo,ll=observability(data);obs.extend(oo);local.extend(ll)
        pp,tt,dd,cc=exact_portfolios(data);port.extend(pp);ties.extend(tt);diff.extend(dd);cert.extend(cc)
        audit.append({'city':city['id'],'catalogue_dates':len(data['dates']),'global_complete_dates':int(np.isfinite(data['matrix']).all(axis=1).sum())})
        print('Finished diagnostics',city['id'],flush=True)
    for name,records in [('zero_effect_decomposition',structure_rows),('iid_assumption_sensitivity',finite),('continuous_calibration',cal),('matched_continuous_sensitivity',matched),
                         ('date_observability',obs),('local_observability',local),('exact_continuous_portfolios',port),('tied_optimum_ranges',ties),('paired_continuous_differences',diff),('sample_audit',audit),('continuous_decision_certificates',cert)]:
        pd.DataFrame(records).to_csv(ROOT/'results'/f'{name}.csv',index=False)
    (ROOT/'logs/exploration_resources.json').write_text(json.dumps({'wall_seconds':time.monotonic()-started,'peak_working_set_bytes':psutil.Process().memory_info().peak_wset},indent=2))
    print('Saved',len(port),'exact portfolio rows;',len(structure_rows),'structural rows',flush=True)


if __name__=='__main__':main()
