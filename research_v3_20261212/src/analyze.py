"""Frozen-schedule coverage audit, equal-hour policy comparison, and replay."""
import itertools
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import psutil
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import csc_matrix, hstack, vstack, eye
from scipy.spatial.distance import cdist

from prepare import ROOT, DER, SLOTS

RES = ROOT / 'results'


def heat_weights(weather, threshold, years):
    d = weather[weather.year.isin(years) & ~weather.bank_holiday & weather.hour.between(8, 21)].copy()
    d = d[d.temperature_2m >= threshold]
    weights = np.zeros((7, len(SLOTS)))
    for day in range(7):
        counts = d[d.weekday == day].groupby('hour').size()
        weights[day] = [counts.get(int(slot//60), 0)/4 for slot in SLOTS]
    return weights, d


def coverage(reach, state):
    return reach @ state  # boolean OR/AND dot, avoids int8 count overflow


def grouped_problem(reach, extension, baseline, population, weights):
    masks, values = [], []
    for slot in np.flatnonzero(weights):
        eligible = np.flatnonzero(~baseline[:, slot])
        m = reach[eligible] & extension[:, slot][None, :]
        use = m.any(axis=1)
        masks.append(m[use])
        values.append(population[eligible[use]] * weights[slot])
    if not masks or not sum(len(m) for m in masks):
        return np.zeros((0, reach.shape[1]), bool), np.zeros(0)
    masks, values = np.vstack(masks), np.concatenate(values)
    packed, inverse = np.unique(np.packbits(masks, axis=1), axis=0, return_inverse=True)
    return np.unpackbits(packed, axis=1)[:, :reach.shape[1]].astype(bool), np.bincount(inverse, weights=values)


def value(mask, weight, selected):
    return float(weight[mask[:, selected].any(axis=1)].sum()) if len(selected) else 0.


def policies(mask, weight, static_score, k):
    n = mask.shape[1]
    count = min(k, n)
    single = weight @ mask if len(weight) else np.zeros(n)
    out = {'static_population': np.argsort(-static_score, kind='stable')[:count],
           'single_gain_topk': np.argsort(-single, kind='stable')[:count]}
    selected = []
    covered = np.zeros(len(mask), bool)
    for _ in range(count):
        gains = weight[~covered] @ mask[~covered] if (~covered).any() else np.zeros(n)
        gains[selected] = -np.inf
        best = int(np.argmax(gains))
        selected.append(best)
        covered |= mask[:, best]
    out['coverage_greedy'] = np.array(selected, int)
    if n == 0 or len(weight) == 0 or weight.sum() == 0:
        out['coverage_milp'] = np.arange(count)
        return out, dict(status=0, mip_gap=0., seconds=0., groups=len(mask), candidates=n)
    # Standard maximum-coverage MILP; no new method is claimed.
    n_group = len(weight)
    matrix = vstack([hstack([-csc_matrix(mask, dtype=float), eye(n_group, format='csc')]),
                     csc_matrix(np.r_[np.ones(n), np.zeros(n_group)][None, :])], format='csc')
    start = time.monotonic()
    solved = milp(np.r_[np.zeros(n), -weight / max(weight.sum(), 1.)],
                  integrality=np.r_[np.ones(n), np.zeros(n_group)], bounds=Bounds(0, 1),
                  constraints=LinearConstraint(matrix, -np.inf, np.r_[np.zeros(n_group), count]),
                  options={'time_limit': 20., 'mip_rel_gap': 1e-8})
    assert solved.x is not None, solved.message
    choose = np.flatnonzero(solved.x[:n] > .5)
    # Fill zero-marginal unused slots for a literal equal-number policy; does not change training objective.
    choose = np.r_[choose, [j for j in range(n) if j not in choose][:count-len(choose)]].astype(int)
    assert len(choose) == count and value(mask, weight, choose) + .05 >= value(mask, weight, out['coverage_greedy'])
    out['coverage_milp'] = choose.astype(int)
    return out, dict(status=int(solved.status), mip_gap=float(getattr(solved, 'mip_gap', np.nan)),
                     seconds=time.monotonic()-start, groups=n_group, candidates=n)


def availability(reach, lo, hi, population, weights, radius, threshold, year, inside):
    static = reach.any(axis=1)
    multi = reach.sum(axis=1) >= 2
    reachable = population[static].sum()
    total_hours = weights.sum()
    low = np.stack([coverage(reach, lo[:, day]) for day in range(7)])
    high = np.stack([coverage(reach, hi[:, day]) for day in range(7)])
    result = []
    for label, select in [('window', np.ones(len(population), bool)), ('inside_london_window', inside),
                          ('reachable', static), ('multi_source', multi)]:
        p = population * select
        den = p.sum() * total_hours
        actual_lo = float(np.einsum('ins,n,is->', low, p, weights))
        actual_hi = float(np.einsum('ins,n,is->', high, p, weights))
        if total_hours:
            p_lo = np.einsum('jis,is->j', lo, weights)/total_hours
            p_hi = np.einsum('jis,is->j', hi, weights)/total_hours
            indep_lo = np.dot(p, 1-np.prod(np.where(reach, 1-p_lo, 1.), axis=1)) * total_hours
            indep_hi = np.dot(p, 1-np.prod(np.where(reach, 1-p_hi, 1.), axis=1)) * total_hours
        else:
            indep_lo = indep_hi = np.nan
        result.append(dict(radius_m=radius, threshold_c=threshold, year=year, group=label,
            population=float(p.sum()), heat_hours=float(total_hours), denominator_person_hours=float(den),
            static_coverage_fraction=float(np.dot(p, static)/p.sum()),
            coverage_lower=actual_lo/den if den else np.nan, coverage_upper=actual_hi/den if den else np.nan,
            independent_lower=indep_lo/den if den else np.nan, independent_upper=indep_hi/den if den else np.nan,
            closed_certain_fraction=1-actual_hi/den if den else np.nan, closed_possible_fraction=1-actual_lo/den if den else np.nan))
    return low, high, result


def self_check():
    assert (np.ones((1, 200), bool) @ np.ones((200, 1), bool)).item()
    # Duplicate-coverage counterexample: individual-gain top-k can be strictly worse.
    mask = np.array([[1, 1, 0], [0, 0, 1]], bool)
    w = np.array([10., 9.])
    out, diagnostic = policies(mask, w, np.array([10., 10., 9.]), 2)
    assert value(mask, w, out['single_gain_topk']) == 10
    assert value(mask, w, out['coverage_milp']) == 19
    rng = np.random.default_rng(20261212)
    for _ in range(15):
        m, p = rng.random((12, 7)) < .3, rng.random(12)
        out, _ = policies(m, p, m.T @ p, 3)
        exact = max(value(m, p, j) for j in itertools.combinations(range(7), 3))
        assert abs(value(m, p, out['coverage_milp'])-exact) < 1e-6
    print('Maximum-coverage checks: strict counterexample +15 brute-force matches', flush=True)


def main():
    RES.mkdir(exist_ok=True)
    data = np.load(DER / 'schedules.npz')
    lo, hi, ext = data['lower'], data['upper'], data['extension']
    venues, pop = pd.read_csv(DER / 'venues.csv'), pd.read_csv(DER / 'population.csv')
    weather = pd.read_csv(DER / 'weather_hourly.csv')
    population = pop.population.to_numpy(dtype=float)
    distances = cdist(pop[['x', 'y']], venues[['x', 'y']])
    audits, policy_rows, replay_rows, differences, solves, profiles = [], [], [], [], [], []
    for radius in [750, 1000, 1250]:
        reach = distances <= radius
        for threshold in [26, 28, 30]:
            train, _ = heat_weights(weather, threshold, [2024, 2025])
            test, dtest = heat_weights(weather, threshold, [2026])
            for year in [2024, 2025, 2026]:
                weights, _ = heat_weights(weather, threshold, [year])
                low, high, rows = availability(reach, lo, hi, population, weights, radius, threshold, year,
                                                pop.inside_london.to_numpy())
                audits.extend(rows)
            low = np.stack([coverage(reach, lo[:, day]) for day in range(7)])
            high = np.stack([coverage(reach, hi[:, day]) for day in range(7)])
            staticpop = population[reach.any(axis=1)].sum()
            if radius == 1000 and threshold == 28:
                for day in range(7):
                    for slot in range(len(SLOTS)):
                        profiles.append(dict(weekday=day, minute=int(SLOTS[slot]),
                            lower_coverage=np.dot(population, low[day, :, slot])/staticpop,
                            upper_coverage=np.dot(population, high[day, :, slot])/staticpop,
                            training_heat_hours=train[day, slot]*4, test_heat_hours=test[day, slot]*4,
                            open_lower=int(lo[:, day, slot].sum()), open_upper=int(hi[:, day, slot].sum())))
            for k in [5, 10, 20]:
                chosen = {}
                for day in range(7):
                    candidates = np.flatnonzero(ext[:, day].any(axis=1))
                    m, w = grouped_problem(reach[:, candidates], ext[candidates, day], high[day], population, train[day])
                    static_score = population @ reach[:, candidates]
                    choices, diagnostic = policies(m, w, static_score, k)
                    solves.append(dict(radius_m=radius, threshold_c=threshold, k=k, weekday=day, **diagnostic))
                    for method, js in choices.items():
                        selected = candidates[js]
                        added = coverage(reach[:, selected], ext[selected, day])
                        chosen[day, method] = added
                        guaranteed, possible = added & ~high[day], added & ~low[day]
                        train_lo = float(np.einsum('ns,n,s->', guaranteed, population, train[day]))
                        test_lo = float(np.einsum('ns,n,s->', guaranteed, population, test[day]))
                        test_hi = float(np.einsum('ns,n,s->', possible, population, test[day]))
                        policy_rows.append(dict(radius_m=radius, threshold_c=threshold, k=k, weekday=day, method=method,
                            selected_objectids=','.join(venues.iloc[selected].objectid.astype(str)),
                            selected_count=len(selected), venue_hours_per_heatday=2*len(selected),
                            train_gain_lower_person_hours=train_lo, test_gain_lower_person_hours=test_lo,
                            test_gain_upper_person_hours=test_hi, test_heat_hours=test[day].sum(),
                            reachable_population=float(staticpop)))
                for date, hours in dtest.groupby('date'):
                    day = int(hours.weekday.iloc[0])
                    dayweights = np.array([.25 if slot//60 in set(hours.hour) else 0. for slot in SLOTS])
                    baseline = chosen[day, 'single_gain_topk']
                    for method in ['static_population', 'single_gain_topk', 'coverage_greedy', 'coverage_milp']:
                        added = chosen[day, method]
                        guaranteed, possible = added & ~high[day], added & ~low[day]
                        gain_lo = float(np.einsum('ns,n,s->', guaranteed, population, dayweights))
                        gain_hi = float(np.einsum('ns,n,s->', possible, population, dayweights))
                        delta = added.astype(np.int8) - baseline.astype(np.int8)
                        delta_lo = np.where(delta > 0, delta * ~high[day], delta * ~low[day])
                        delta_hi = np.where(delta > 0, delta * ~low[day], delta * ~high[day])
                        dlo = float(np.einsum('ns,n,s->', delta_lo, population, dayweights))
                        dhi = float(np.einsum('ns,n,s->', delta_hi, population, dayweights))
                        replay_rows.append(dict(radius_m=radius, threshold_c=threshold, k=k, date=date, weekday=day,
                            method=method, gain_lower_person_hours=gain_lo, gain_upper_person_hours=gain_hi,
                            difference_lower_vs_topk=dlo, difference_upper_vs_topk=dhi,
                            heat_hours=len(hours), reachable_population=float(staticpop)))
                print('Completed radius/threshold/k', radius, threshold, k, flush=True)
    pd.DataFrame(audits).to_csv(RES / 'availability_audit.csv', index=False)
    policies_frame = pd.DataFrame(policy_rows)
    policies_frame.to_csv(RES / 'policies.csv', index=False)
    replay = pd.DataFrame(replay_rows)
    replay.to_csv(RES / 'replay_daily.csv', index=False)
    pd.DataFrame(solves).to_csv(RES / 'solver_diagnostics.csv', index=False)
    pd.DataFrame(profiles).to_csv(RES / 'weekday_clock_profile.csv', index=False)
    annual = replay.groupby(['radius_m', 'threshold_c', 'k', 'method'], as_index=False).agg(
        heat_days=('date', 'nunique'), heat_hours=('heat_hours', 'sum'), reachable_population=('reachable_population', 'first'),
        gain_lower_person_hours=('gain_lower_person_hours', 'sum'), gain_upper_person_hours=('gain_upper_person_hours', 'sum'),
        difference_lower_vs_topk=('difference_lower_vs_topk', 'sum'), difference_upper_vs_topk=('difference_upper_vs_topk', 'sum'))
    annual['gain_lower_pp'] = 100*annual.gain_lower_person_hours/(annual.heat_hours*annual.reachable_population)
    annual['gain_upper_pp'] = 100*annual.gain_upper_person_hours/(annual.heat_hours*annual.reachable_population)
    annual.to_csv(RES / 'replay_annual.csv', index=False)
    print(annual[(annual.radius_m == 1000) & (annual.threshold_c == 28)].to_string(index=False), flush=True)
    meta = dict(peak_rss_mib=psutil.Process().memory_info().peak_wset/2**20,
                complete=True, solver_calls=len(solves), methods=4,
                protocol='protocol/EXPERIMENT_PLAN.md', main_increment='guaranteed lower bound under unknown base states')
    (ROOT / 'logs/analysis_completion.json').write_text(json.dumps(meta, indent=2))


if __name__ == '__main__':
    self_check()
    main()
