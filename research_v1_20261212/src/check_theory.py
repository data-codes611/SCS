import itertools
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from core import availability_bounds, evaluate, greedy

ROOT = Path(__file__).resolve().parents[1]
rng = np.random.default_rng(20261212)
checks = []


def passed(name, details):
    checks.append({'check': name, 'status': 'passed', 'details': details})


# Verify the exact two-source identity under every four-outcome distribution.
for _ in range(1000):
    q = rng.dirichlet(np.ones(4))
    p1, p2 = q[2] + q[3], q[1] + q[3]
    true, independent = 1-q[0], 1-(1-p1)*(1-p2)
    covariance = q[3] - p1*p2
    assert abs(independent - true - covariance) < 1e-12
    low, high = availability_bounds([p1, p2])
    assert low-1e-12 <= true <= high+1e-12
passed('pair_covariance_and_frechet', '1000 random joint distributions; no independence assumption')

# Preserve empirical marginals exactly while varying positive latent dependence.
rows = []
for repetition in range(100):
    common, residual = rng.normal(size=(1, 1000)), rng.normal(size=(8, 1000))
    for rho in [0., .25, .5, .75, 1.]:
        z = np.sqrt(rho)*common + np.sqrt(1-rho)*residual
        x = np.argsort(np.argsort(z, axis=1), axis=1) >= 300
        assert np.all(x.sum(axis=1) == 700)
        for count in [1, 2, 4, 8]:
            subset = x[:count]
            true = subset.any(axis=0).mean()
            independent = 1 - .3**count
            low, high = availability_bounds(subset.mean(axis=1))
            assert low-1e-12 <= true <= high+1e-12
            rows.append({'replicate': repetition, 'latent_rho': rho, 'sources': count, 'marginal_p': .7, 'actual_availability': true, 'independent_prediction': independent, 'optimism': independent-true})
passed('matched_marginal_simulation', '100 replicates x 5 dependence levels x 4 source counts; illustrative, not empirical parks')

# Additive expectations remain unchanged after column-wise date reordering.
v = rng.uniform(0, 5, (50, 7))
permuted = np.column_stack([rng.permutation(v[:, j]) for j in range(v.shape[1])])
assert np.allclose(v.mean(axis=0), permuted.mean(axis=0))
assert np.isclose(v.sum(axis=1).mean(), permuted.sum(axis=1).mean())
passed('additive_expectation_invariance', 'Column permutations preserve additive mean exactly')

# Check diminishing returns for every subset and extra item on random finite panels.
ratios = []
for _ in range(30):
    values = rng.uniform(0, 4, (5, 4, 6))
    for name, utility in [('continuous', values), ('binary', (values >= 2).astype(float))]:
        f = {mask: evaluate(utility, [j for j in range(6) if mask & (1 << j)]).mean() for mask in range(64)}
        for a in range(64):
            for b in range(64):
                if a & b != a:
                    continue
                for j in range(6):
                    if b & (1 << j):
                        continue
                    assert f[a | (1 << j)] - f[a] >= f[b | (1 << j)] - f[b] - 1e-12
        for k in [1, 2, 3]:
            selected = greedy(utility, k)
            optimum = max(value for mask, value in f.items() if mask.bit_count() == k)
            ratio = evaluate(utility, selected).mean() / optimum
            assert ratio >= 1-(1-1/k)**k-1e-12
            ratios.append({'utility': name, 'budget': k, 'greedy_ratio': ratio})
passed('submodularity_and_greedy', 'Exhaustive subset checks on 60 random panels; exact enumeration optimum for budgets 1–3')

# Complementarity counterexample for worst-scenario objectives.
a = np.array([1., 0.]); b = np.array([0., 1.])
assert min(a) == min(b) == 0 and min(np.maximum(a,b)) == 1
passed('risk_objective_counterexample', 'Worst-case coverage violates diminishing returns; no greedy approximation guarantee asserted')

even=np.array([[0,0,0],[0,1,1],[1,0,1],[1,1,0]])
odd=1-even
assert np.allclose(even.mean(axis=0),odd.mean(axis=0))
assert np.allclose(np.cov(even,rowvar=False),np.cov(odd,rowvar=False))
assert even.any(axis=1).mean()==.75 and odd.any(axis=1).mean()==1
passed('pairwise_independence_is_insufficient','Same marginals and every pairwise covariance; three-source coverage differs by 25 percentage points')

states=np.array(list(itertools.product([0,1],repeat=6)))
for _ in range(1000):
    probability=rng.dirichlet(np.ones(len(states)))
    p=probability@states
    for subset in [np.arange(6),np.array([0,1,2]),np.array([0])]:
        actual=probability@states[:,subset].any(axis=1)
        independent=1-np.prod(1-p[subset])
        low,high=availability_bounds(p[subset])
        bound=max(independent-low,high-independent)
        assert abs(actual-independent)<=bound+1e-12
passed('dependence_impact_envelope','3000 joint distributions/subsets checked against the marginal Fréchet envelope')

eps = []
for n, k, t in [(72, 18, 14), (40, 10, 40), (40, 10, 100)]:
    epsilon = math.sqrt(math.log(2*math.comb(n,k)/.05)/(2*t))
    eps.append({'parks': n, 'budget': k, 'iid_dates': t, 'delta': .05, 'uniform_hoeffding_epsilon': epsilon, 'informative': epsilon < 1})
pd.DataFrame(rows).to_csv(ROOT/'results/theory_dependence_simulation.csv', index=False)
pd.DataFrame(ratios).to_csv(ROOT/'results/theory_greedy_enumeration.csv', index=False)
pd.DataFrame(eps).to_csv(ROOT/'results/theory_sample_bounds.csv', index=False)
(ROOT/'results/theory_checks.json').write_text(json.dumps(checks, indent=2))
print(json.dumps({'checks': checks, 'minimum_greedy_ratio': min(x['greedy_ratio'] for x in ratios), 'sample_bounds': eps}, indent=2))
