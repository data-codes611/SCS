"""Stress fixed data, retain negative results, and audit simple-policy certificates."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from pyproj import Transformer
from scipy.spatial.distance import cdist
from analyze import heat_weights, coverage, grouped_problem, policies, value
from prepare import ROOT, DER, SLOTS

RES = ROOT / 'results'


def main():
    schedules = np.load(DER / 'schedules.npz')
    lo, hi, ext = schedules['lower'], schedules['upper'], schedules['extension']
    v, p = pd.read_csv(DER / 'venues.csv'), pd.read_csv(DER / 'population.csv')
    w = pd.read_csv(DER / 'weather_hourly.csv')
    people = p.population.to_numpy(dtype=float)
    train, _ = heat_weights(w, 28, [2024, 2025])
    test, dt = heat_weights(w, 28, [2026])
    xy = p[['x', 'y']].to_numpy()
    coordinate = Transformer.from_crs(4326, 27700, always_xy=True)
    meta = json.loads((DER / 'population_metadata.json').read_text())
    scenarios = [('original', xy, lo.copy(), hi.copy(), ext.copy(), train.copy())]
    for sx, sy, label in [(1, 1, 'grid_NE'), (-1, 1, 'grid_NW'), (1, -1, 'grid_SE'), (-1, -1, 'grid_SW')]:
        x, y = coordinate.transform(p.lon.to_numpy()+sx*meta['pixel_lon']/2, p.lat.to_numpy()+sy*meta['pixel_lat']/2)
        scenarios.append((label, np.c_[x, y], lo.copy(), hi.copy(), ext.copy(), train.copy()))
    uncertain_ids = [5, 74, 75, 76, 133, 208, 239]
    uncertain = v.objectid.isin(uncertain_ids).to_numpy()
    low, high, action = lo.copy(), hi.copy(), ext.copy()
    low[uncertain], high[uncertain], action[uncertain] = False, True, False
    scenarios.append(('strict_unmarked_clock', xy, low, high, action, train.copy()))
    use = v.Tier.eq('Tier 1').to_numpy()
    low, high, action = lo.copy(), hi.copy(), ext.copy()
    low[~use], high[~use], action[~use] = False, False, False
    scenarios.append(('tier1_only', xy, low, high, action, train.copy()))
    # Exploratory design repair: calendar weekday is not a physical cause of heat.
    pooled = np.tile(train.sum(axis=0), (7, 1))
    scenarios.append(('pooled_hour_training', xy, lo.copy(), hi.copy(), ext.copy(), pooled))
    totals, selected_rows, certificates = [], [], []
    for label, locations, lower, upper, actions, training in scenarios:
        reach = cdist(locations, v[['x', 'y']]) <= 1000
        if label == 'tier1_only':
            reach[:, ~use] = False
        pop_reach = people[reach.any(axis=1)].sum()
        for k in [5, 10, 20]:
            running = {}
            for day in range(7):
                base_lo, base_hi = coverage(reach, lower[:, day]), coverage(reach, upper[:, day])
                candidates = np.flatnonzero(actions[:, day].any(axis=1))
                m, wt = grouped_problem(reach[:, candidates], actions[candidates, day], base_hi, people, training[day])
                output, diagnostic = policies(m, wt, people @ reach[:, candidates], k)
                top = output['single_gain_topk']
                singles = wt @ m if len(wt) else np.zeros(len(candidates))
                top_value, opt_value = value(m, wt, top), value(m, wt, output['coverage_milp'])
                bound = max(0., float(singles[top].sum()-top_value))
                assert opt_value-top_value <= bound+.05
                certificates.append(dict(scenario=label, k=k, weekday=day, topk_train_value=top_value,
                    mip_train_value=opt_value, simple_regret_upper=bound, zero_overlap_certificate=bound < 1e-6,
                    train_heat_hours=float(training[day].sum()), selected_ids=','.join(v.iloc[candidates[top]].objectid.astype(str))))
                for method, js in output.items():
                    select = candidates[js]
                    add = coverage(reach[:, select], actions[select, day])
                    gain_lo = float(np.einsum('ns,n,s->', add & ~base_hi, people, test[day]))
                    gain_hi = float(np.einsum('ns,n,s->', add & ~base_lo, people, test[day]))
                    accumulator = running.setdefault(method, [0., 0.])
                    accumulator[0] += gain_lo
                    accumulator[1] += gain_hi
                    selected_rows.append(dict(scenario=label, k=k, weekday=day, method=method,
                        selected_ids=','.join(v.iloc[select].objectid.astype(str))))
            for method, values in running.items():
                totals.append(dict(scenario=label, k=k, method=method, gain_lower_person_hours=values[0],
                    gain_upper_person_hours=values[1], reachable_population=float(pop_reach), test_heat_hours=float(test.sum()),
                    gain_lower_pp=100*values[0]/(pop_reach*test.sum()), gain_upper_pp=100*values[1]/(pop_reach*test.sum())))
    pd.DataFrame(totals).to_csv(RES / 'design_stress.csv', index=False)
    pd.DataFrame(selected_rows).to_csv(RES / 'stress_selected_sites.csv', index=False)
    pd.DataFrame(certificates).to_csv(RES / 'simple_policy_certificates.csv', index=False)

    # Events are consecutive hot dates, not individual hours or optimizer repetitions.
    days = pd.DataFrame({'date': sorted(dt.date.unique())})
    daytime = pd.to_datetime(days.date)
    days['event'] = (daytime.diff().dt.days.ne(1)).cumsum()
    d = pd.read_csv(RES / 'replay_daily.csv')
    d = d[(d.radius_m == 1000) & (d.threshold_c == 28)].merge(days, on='date', how='left')
    events = d.groupby(['event', 'k', 'method'], as_index=False).agg(start=('date', 'min'), end=('date', 'max'),
        days=('date', 'nunique'), heat_hours=('heat_hours', 'sum'), gain_lower=('gain_lower_person_hours', 'sum'),
        gain_upper=('gain_upper_person_hours', 'sum'), difference_lower=('difference_lower_vs_topk', 'sum'),
        difference_upper=('difference_upper_vs_topk', 'sum'))
    events.to_csv(RES / 'replay_events.csv', index=False)
    n_event = days.event.nunique()
    event_note = {'main_2026_events': int(n_event), 'bootstrap_ci_reported': bool(n_event >= 10),
        'reason': 'Fewer than10 consecutive-date events: report event-level ranges, no confidence or significance claim.' if n_event < 10 else 'Cluster by event.'}
    if n_event >= 10:
        rng = np.random.default_rng(20261212)
        boot = []
        for k in [5, 10, 20]:
            x = events[(events.k == k) & events.method.eq('coverage_milp')]
            idx = rng.integers(0, len(x), size=(2000, len(x)))
            left = x.difference_lower.to_numpy()[idx].sum(axis=1)
            right = x.difference_upper.to_numpy()[idx].sum(axis=1)
            boot.append(dict(k=k, lower_025=float(np.quantile(left, .025)), upper_975=float(np.quantile(right, .975))))
        pd.DataFrame(boot).to_csv(RES / 'event_bootstrap.csv', index=False)
    (RES / 'event_inference.json').write_text(json.dumps(event_note, indent=2))

    # A data audit, not a demand model: seating values must never be labelled served population.
    seats = pd.to_numeric(v.cs_max_seating.astype(str).str.replace(',', '', regex=False), errors='coerce')
    seat_info = dict(records=len(v), numeric=int(seats.notna().sum()), positive=int(seats.gt(0).sum()),
        total_listed_max_seating=float(seats.sum()), median_listed_seating=float(seats.median()),
        max_listed_seating=float(seats.max()), units='self-reported simultaneous seats; not visitors, actual capacity or demand')
    (RES / 'seating_audit.json').write_text(json.dumps(seat_info, indent=2))
    print(pd.DataFrame(totals).query('k==20').to_string(index=False))
    print(event_note, seat_info)


if __name__ == '__main__':
    main()
