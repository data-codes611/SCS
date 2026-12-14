"""Scenario coverage comparisons. Inputs are observed utility, not intervention effects."""
import numpy as np


def greedy(values, budget, mode='joint', reachable=None, weights=None):
    """values: date x origin x park, nonnegative. Equal-cost cardinality only."""
    values = np.asarray(values, dtype=float)
    assert values.ndim == 3 and np.isfinite(values).all() and (values >= 0).all()
    dates, origins, parks = values.shape
    weights = np.ones(origins)/origins if weights is None else np.asarray(weights,dtype=float)
    assert weights.shape == (origins,) and (weights>=0).all() and weights.sum()>0
    weights = weights/weights.sum()
    budget = min(int(budget), parks)
    assert 0 <= budget <= parks and mode in ['joint', 'independent', 'mean', 'static']
    if mode == 'joint':
        state = np.zeros((dates, origins))
        candidate = values
    elif mode == 'independent':
        assert values.max(initial=0) <= 1
        candidate = values.mean(axis=0)
        state = np.ones(origins)
    else:
        candidate = values.mean(axis=0) if mode == 'mean' else np.asarray(reachable, dtype=float)
        assert candidate.shape == (origins, parks)
        state = np.zeros(origins)
    chosen = []
    for _ in range(budget):
        gains = np.full(parks, -np.inf)
        for j in range(parks):
            if j in chosen:
                continue
            difference = state * candidate[:, j] if mode == 'independent' else np.maximum(state, candidate[..., j]) - state
            gains[j] = float(np.dot(difference.mean(axis=0) if difference.ndim==2 else difference,weights))
        j = int(np.argmax(gains))
        chosen.append(j)
        state = state * (1 - candidate[:, j]) if mode == 'independent' else np.maximum(state, candidate[..., j])
    return chosen


def evaluate(values, chosen):
    if len(chosen)==0:
        return np.zeros(values.shape[:2])
    return np.max(values[..., chosen], axis=-1)


def availability_bounds(probabilities):
    p = np.asarray(probabilities)
    return p.max(initial=0), min(1., p.sum())


def difference_bounds(success,unknown,a,b):
    """Valid pointwise coverage-difference bounds, respecting shared unknown sources."""
    ka=success[...,a].any(axis=-1);kb=success[...,b].any(axis=-1)
    ua=unknown[...,a].any(axis=-1);ub=unknown[...,b].any(axis=-1)
    only_a=unknown[...,list(set(a)-set(b))].any(axis=-1)
    only_b=unknown[...,list(set(b)-set(a))].any(axis=-1)
    low=np.where(ka,np.where(kb,0,1-ub.astype(int)),np.where(kb,-1,-only_b.astype(int)))
    high=np.where(kb,np.where(ka,0,ua.astype(int)-1),np.where(ka,1,only_a.astype(int)))
    assert np.all(low<=high)
    return low,high
