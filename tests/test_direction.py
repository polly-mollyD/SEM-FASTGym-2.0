"""Matched-start and leakage safeguards for the direction screen."""
import numpy as np
from sem_research.feature_research.direction import changes, design, targets, shuffle, GROUPS


def test_label_is_initial_correction_and_zero_is_axis_specific():
    p=np.array([[-1,0,1],[0,1,-1],[1,-1,0]])
    for a in range(3):
        keep,y=targets(p,a)
        assert keep.sum()==2
        np.testing.assert_array_equal(2*y[keep].astype(int)-1,-p[keep,a])


def test_transforms_raw_signed_and_positive():
    x=np.array([[2.,-3.],[0.,0.]])
    z=np.array([[1.,-5.],[0.,0.]])
    diff=changes(x,z,np.array([True,False]),1e-12)
    np.testing.assert_allclose(diff,[[np.log(.5),-2],[0,0]])


def test_single_does_not_read_probe_or_labels():
    a=np.arange(12.).reshape(3,4)
    d=dict(q0=a, q1=a+3, delta=np.full_like(a,3))
    np.testing.assert_array_equal(design(dict(q0=a),1,'single')[:,0],a[1])
    np.testing.assert_array_equal(design(d,1,'combined').T,[a[1],a[1]+3,[3]*4])
    assert design(d,1,'change').shape==(4,1)
    assert design(d,1,'absolute').shape==(4,2)
    assert design(d,66,'combined').shape==(4,9)


def test_scramble_preserves_each_volume_prior():
    y=np.arange(100)%3==0
    v=np.repeat([1,2],50)
    a=shuffle(y,v,4)
    assert not np.array_equal(a,y)
    np.testing.assert_array_equal(a,shuffle(y,v,4))
    for k in [1,2]:
        assert a[v==k].sum()==y[v==k].sum()


def test_session_coverage():
    assert GROUPS[3]==(25,31)
    assert [v for lo,hi in GROUPS for v in range(lo,hi+1)]==list(range(1,41))
