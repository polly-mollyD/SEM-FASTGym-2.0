"""Small offline safeguards. No job files or external dataset needed."""
import json
from pathlib import Path
import numpy as np
import pytest
from sklearn.ensemble import ExtraTreesClassifier

from sem_research.features import FeatureConfig, FeatureExtractor
from sem_research.feature_research import ablation as ab, direction_controls as ctl
from sem_research.feature_research.ablation_report import intervals, resampler, shapley
from sem_research.feature_research.ablation_scores import masks
from sem_research.feature_research.permute_direction import joint_columns, permutation_indices, tree_votes
from sem_research.feature_research.panel_selection import select,nested_masks


@pytest.fixture
def catalog():
    ext=FeatureExtractor(FeatureConfig.load(Path('configs/features.yaml')))
    return ab.catalog(json.loads(ext.schema.serialize()))


def test_catalog_complements(catalog):
    assert len(catalog['main'])==20
    assert len(catalog['remove'])==102
    assert len(set(catalog['aliases'].values()))==189
    for target,indices in catalog['remove'].items():
        complement=catalog['sets']['minus_'+target]
        assert not set(indices).intersection(complement)
        assert sorted(indices+complement)==list(range(66))
        assert indices
    for k,j in catalog['aliases'].items():
        assert catalog['sets'][k]==catalog['sets'][j]
    for j,k in enumerate(catalog['names'][1:],1):
        assert catalog['sets']['plus_'+k]==[0,j]
    assert [catalog['names'][j] for j in catalog['sets']['U01_b0_moments']]==[
        'steer_lmin_s2',*[f'power_b0_a{i}' for i in range(8)],'cos2','sin2']


def test_shards_unique(catalog):
    jobs=[j for stage in ['groups','drop','add','extra'] for j in ab.schedule(catalog,stage)]
    assert len(jobs)==len(set(ab.filekey(*job) for job in jobs))==7320
    tasks=[(p,f,a,arm,k) for p,f,a,arm,keys,_ in jobs for k in keys]
    assert len(tasks)==len(set(tasks))==30*4*189


@pytest.mark.parametrize('arm',list(ab.INPUTS))
def test_remove_exactly_selected_columns(catalog,arm):
    arr=np.arange(660).reshape(66,10)
    data={'q0':arr,'q1':arr+1000,'delta':arr+2000}
    x=ab.design(data,ab.FULL,arm)
    for k,idx in catalog['remove'].items():
        cols=joint_columns(idx,arm)
        np.testing.assert_array_equal(np.delete(x,cols,axis=1),
            ab.design(data,catalog['sets']['minus_'+k],arm))
        np.testing.assert_array_equal(x[:,cols],ab.design(data,idx,arm))


def test_permutation_and_vote_parity():
    v=np.arange(185)%7
    perms=permutation_indices(v,11)
    assert np.array_equal(perms,permutation_indices(v,11))
    x=np.random.default_rng(42).normal(size=(len(v),6)).astype('f4')
    model=ExtraTreesClassifier(n_estimators=7,random_state=42,min_samples_leaf=4).fit(x,x[:,0]>0)
    for idx in perms:
        assert sorted(idx)==list(range(len(v)))
        assert np.array_equal(v,v[idx])
        np.testing.assert_array_equal(tree_votes(model,x[idx]),model.predict(x[idx]))


def test_scope_and_labels():
    pos=np.array([[0,1,-1],[3,0,0],[1,1,1],[-2,1,-1],[0,2,1],[-4,3,2]])
    vols=np.repeat([1,2],3)
    split=np.tile(vols,(2,1))-1
    tr,te,y=ab.parts({'vol':vols,'splits':split,'pos':pos},1,1,0)
    assert list(np.flatnonzero(tr))==[1,2]
    assert list(np.flatnonzero(te))==[3,5]
    assert y[te].all()
    all_,near,far,face,interior=masks(pos,vols)
    assert (near==~far).all() and (face==~interior).all() and all_.all()
    assert face.tolist()==[False,True,False,False,False,True]


def test_shapley_additive_and_interaction():
    sets=['','U','T','F','UT','UF','TF','UTF']
    values={s:np.repeat(50+3*('U' in s)+6*('T' in s and 'F' in s),40) for s in sets}
    for v in shapley(values).values():
        np.testing.assert_allclose(v,3)


def test_paired_bootstrap_and_simultaneous():
    cfg=dict(bootstrap=2000,bootstrap_seed=2026)
    w=resampler(cfg)
    assert np.array_equal(w,resampler(cfg))
    np.testing.assert_allclose(w.sum(1),1)
    x=np.random.default_rng(3).normal(size=(6,40))
    v=intervals(x,w)
    np.testing.assert_allclose(v[:,0],x.mean(1))
    np.testing.assert_allclose(intervals(x-x,w),0)
    assert np.all(v[:,4]>=v[:,0]) and np.all(v[:,3]<=v[:,0])


def test_nested_membership_and_rule(catalog):
    pos=np.ones((10,3))
    splits=np.tile(np.repeat(range(5),2),(2,1))
    tr,te=nested_masks(pos,splits,0,0,1,3)
    assert tr.sum()==6 and set(splits[0,te])=={1,3} and not np.any(tr&te)
    with pytest.raises(ValueError):
        nested_masks(pos,splits,0,0,2,2)
    s=np.array([[98.,90.,60.],[90.,81.,80.],[91.,82.,82.]])
    assert select(s,['U01','b0','full'],catalog,2.)==1
    assert select(s,['U01','b0','full'],catalog,1.)==2


def test_same_reference_settings(catalog):
    keys,params=ctl.plan(catalog,'legacy')
    assert params==ab.d.TREE
    assert set(['plus_'+k for k in catalog['names'][1:]])<=set(keys)
    assert ctl.plan(catalog,'seed43')[1]==dict(ab.TREES,random_state=43)
