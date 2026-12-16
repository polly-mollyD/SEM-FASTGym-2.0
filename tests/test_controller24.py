import numpy as np
import pytest
from sem_research.controller24.control import Clean,Trial,lookup,dist,ZERO
from sem_research.controller24.fit import design,jobs,tag
from sem_research.controller24.runner import OPTIONS
from sem_research.controller24.scores import ci,weights
from sem_research.controller24.stress import sigma


@pytest.fixture
def env():
    xyz=np.stack(np.meshgrid(*([np.arange(-5,6)]*3),indexing='ij'),axis=-1)
    e=Clean((200-(xyz**2).sum(-1))[...,None])
    e.pred=-xyz
    return e


@pytest.mark.parametrize('mode',['ctf','ascent','fixed','probe','warm','plus'])
def test_exact_quadratic(env,mode):
    r=Trial(env,(2,-2,1)).run(mode)
    assert r.done=='success'
    assert r.track[-1]==ZERO and r.track[0]==(2,-2,1)
    assert r.calls==len(r.track)
    assert r.row()['exact']==1


def test_return_and_stop(env):
    r=Trial(env,ZERO).run('ctf')
    assert r.calls==14 and r.returns==1
    assert r.track[1:3]==[(-2,0,0),(2,0,0)] and r.track[-2]==(0,0,1)
    assert r.done=='success' and r.reserve(20)==ZERO


def test_truncation_and_left_area(env):
    r=Trial(env,ZERO,limit=7).run('ascent')
    assert r.calls==7 and r.done=='truncated'
    assert r.track[-1]==(0,0,1) and r.reserve(7)==ZERO
    env.pred=np.full((11,11,11,3),2)
    r=Trial(env,(3,3,3)).run('probe')
    assert r.done=='left_area' and r.row()['steps']==r.row()['acquisitions']+1
    assert r.row()['exact']==0 and r.track[-1][0]==6


def test_zero_step_and_plus_reuse(env):
    r=Trial(env,(1,0,0)).run('fixed')
    assert r.track[:4]==[(1,0,0),(2,0,0),(0,0,0),(1,0,0)]
    assert r.probes==2 and r.tail_at==4 and r.moves==0
    env.pred=np.zeros((11,11,11,3))
    env.pred[...,0]=4.
    r=Trial(env,(-1,0,0)).run('plus',1,3)
    assert r.tail_at==2 and r.track[1]==ZERO


def test_zero_predictions_never_receive_expert_feedback(env):
    env.pred=np.zeros((11,11,11,3))
    t=Trial(env,(2,1,-1)).run('probe')
    assert t.done=='wrong_stop' and t.calls==4 and t.moves==0
    assert t.track[-1]==t.track[0]


def test_inputs_are_restricted_to_panel():
    x=np.arange(1.,8.)
    z=design(x,x+1,x-1,[1,5],np.array([False,True]))
    np.testing.assert_allclose(z,[2,6,3,7,1,np.log(7/6),1,5,-1,np.log(5/6)])
    assert np.array_equal(design(x,x+1,None,[1,5],np.array([False,True])),z[:6])


def test_registry_and_exclusions():
    man={'folds':{k:[[i] for i in range(n)] for k,n in [('official',5),('session',5),('setting',21)]}}
    schedule=list(jobs(man))
    assert len(set(map(tag,schedule)))==len(schedule)==284
    assert sum(j[2]=='inner' for j in schedule)==80
    assert len(OPTIONS)==12


def test_noise_and_bootstrap():
    assert sigma(np.zeros((40,40),np.uint8))==0
    image=np.random.default_rng(42).normal(128,12,(388,388)).astype('u1')
    assert abs(sigma(image)-12)<.5
    w=weights(40)
    np.testing.assert_allclose(w.sum(1),1)
    for result in ci(np.ones((40,1))*2,w):
        np.testing.assert_allclose(result,2)
