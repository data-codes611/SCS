"""Independent enumeration verifies the distribution integral and exact objectives."""
import itertools,json
import numpy as np
from research_core import ROOT,independent_expected_max,enumerate_objectives,joint_curves,lower_tail

rng=np.random.default_rng(20261212);checks=[]
for _ in range(30):
    y=rng.integers(0,8,(3,5)).astype(float)/2;r=rng.integers(0,2,(4,5)).astype(bool);w=rng.random(4);w/=w.sum()
    combos,curves,objectives,_,bounds=enumerate_objectives(y,r,w,k=2)
    assert np.all(objectives['joint']>=bounds['lower']-1e-12) and np.all(objectives['joint']<=bounds['upper']+1e-12)
    assert np.all(np.abs(objectives['joint']-objectives['independent'])<=bounds['impact_envelope']+1e-12)
    np.testing.assert_allclose(curves,joint_curves(y,r,w,combos))
    for j,subset in enumerate(combos):
        actual=np.where(r[None,:,:],y[:,None,:],0)[:,:,subset].max(axis=2)@w
        np.testing.assert_allclose(curves[:,j],actual)
        independent_values=[]
        for indices in itertools.product(range(3),repeat=2):
            sample=y[indices,subset]
            independent_values.append(np.where(r[:,subset],sample[None,:],0).max(axis=1)@w)
        expected=np.mean(independent_values)
        assert np.isclose(objectives['independent'][j],expected)
        assert np.isclose(independent_expected_max(y[:,subset],r[:,subset],w),expected)
        assert objectives['joint'][j]>=objectives['mean'][j]-1e-12
checks.append({'check':'independent_integral_and_subset_enumeration','passed':True,'random_panels':30,'subsets_per_panel':10,'independent_states_per_subset':9})
assert lower_tail(np.array([1.,2.,3.]),q=.5)==4/3
assert lower_tail(np.array([1.,2.,3.]),q=.25)==1
checks.append({'check':'fractional_lower_tail_mass','passed':True})
# A zero marginal identification width iff no sure-success and >=2 uncertain sources fails.
for p in itertools.product([0,.2,.7,1],repeat=4):
    p=np.array(p);low=p.max();high=min(1,p.sum());ind=1-np.prod(1-p)
    d=max(ind-low,high-ind)
    potentially_sensitive=(not (p==1).any()) and ((p>0)&(p<1)).sum()>=2
    assert (d>1e-12)==potentially_sensitive
checks.append({'check':'zero_envelope_iff','passed':True,'marginal_vectors':256})
(ROOT/'logs/core_checks.json').write_text(json.dumps(checks,indent=2))
print(json.dumps(checks,indent=2))
