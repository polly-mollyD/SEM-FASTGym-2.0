"""Reduce out-of-fold predictions. All measures are matched by held-out volume."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from . import ablation as ab
from . import direction_controls as ctl

P=ab.d.PROTOCOLS
A=ab.d.AXES
M=ab.d.MODELS
R=tuple(ab.INPUTS)
STRATA=('all','near','far','face','interior')
CONTROL=('legacy','all64','sqrt32','seed43','seed44')


def save(path,rows):
    it=iter(rows)
    first=next(it)
    with path.open('w',newline='',encoding='utf-8') as file:
        w=csv.DictWriter(file,fieldnames=first.keys())
        w.writeheader()
        w.writerow(first)
        w.writerows(it)


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def group_ids(cfg,p):
    return [np.array(g)-1 for g in cfg['input']['groups'][p]]


def masks(pos,vol):
    near=np.max(abs(pos),axis=1)<=2
    half=np.zeros(41,dtype=int)
    np.maximum.at(half,vol,np.max(abs(pos),axis=1))
    face=(np.max(abs(pos),axis=1)==half[vol])
    return np.array([np.ones(len(pos),dtype=bool),near,~near,face,~face])


def check_fold(s,vol,pos,splits):
    p,f,a=int(s['p']),int(s['f']),int(s['a'])
    te=s['test']
    keep=(pos[:,a]!=0)
    expected=keep & (splits[p]==f)
    assert np.array_equal(te,np.flatnonzero(expected))
    if 'train_n' in s:
        assert int(s['train_n'])==int(keep.sum()-len(te))
    return p,f,a,te


def reduce_jobs(root,ct,scope,paths,vol,pos,splits):
    # Index order: protocol, axis, arm, model, panel, volume, response.
    sets=list(dict.fromkeys(ct['aliases'].values()))
    shape=(2,3,4,2,len(sets),40)
    hits=np.full(shape+(len(STRATA),),-1,dtype=np.int32)
    tp=np.full(shape,-1,dtype=np.int32)
    shuf=np.full(shape,-1,dtype=np.int32)
    positive=np.zeros((3,40),dtype=np.int32)
    totals=np.zeros((3,40,len(STRATA)),dtype=np.int32)
    strata=masks(pos,vol)
    for a in range(3):
        for i in range(40):
            ok=(vol==i+1)&(pos[:,a]!=0)
            totals[a,i]=strata[:,ok].sum(1)
            positive[a,i]=(pos[ok,a]<0).sum()
    assert totals.min()>0 and np.all(totals[:,:,0]>positive) and positive.min()>0
    timing=[]
    for path in paths:
        with np.load(path) as s:
            p,f,a,te=check_fold(s,vol,pos,splits)
            arm=str(s['arm'])
            r=R.index(arm)
            keys=list(s['keys'])
            pr=s['pred']
            tt=s['times']
            assert pr.dtype==bool and np.isfinite(tt).all()
            assert pr.shape==(len(keys),2,2 if str(s['block'])=='groups' else 1,len(te))
            js=[sets.index(k) for k in keys]
            for j,k in enumerate(keys):
                for m,model in enumerate(M):
                    timing.append(dict(protocol=P[p],axis=A[a],fold=f,arm=arm,panel=k,
                                       model=model,train=int(s['train_n']),test=len(te),
                                       fit_s=tt[j,m,0,0],predict_s=tt[j,m,0,1]))
            ids=vol[te]
            for v in np.unique(ids):
                which=ids==v
                rows=te[which]
                true=pos[rows,a]<0
                predicted=pr[:,:,:,which]
                ok=predicted[:,:,0,:]==true
                assert (tp[p,a,r,:,js,v-1]<0).all()
                tp[p,a,r,:,js,v-1]=(predicted[:,:,0,:]&true).sum(-1)
                hits[p,a,r,:,js,v-1,:]=ok.astype(np.int32)@strata[:,rows].astype(np.int32).T
                if pr.shape[2]==2:
                    shuf[p,a,r,:,js,v-1]=(predicted[:,:,1,:]==true).sum(-1)
    ids=[sets.index(ct['aliases'][k]) for k in (ct['groups'] if scope=='groups' else ct['sets'])]
    keys=list(ct['groups'] if scope=='groups' else ct['sets'])
    hits,tp,shuf=[np.take(x,ids,axis=4) for x in (hits,tp,shuf)]
    assert hits.min()>=0 and tp.min()>=0 and shuf[:,:,:,:,:len(ct['groups'])].min()>=0
    n=totals[None,:,None,None,None,:,:]
    assert (hits<=n).all()
    for k,i in [(1,2),(3,4)]:
        np.testing.assert_array_equal(hits[...,k]+hits[...,i],hits[...,0])
    np.testing.assert_array_equal(totals[:,:,0].sum(1),[19538,19876,19876])
    return dict(panels=keys,totals=totals,positive=positive,hits=hits,tp=tp,shuffled_hits=shuf),timing


def reduce_controls(root,ct,vol,pos,splits):
    result={k:np.full((2,3,4,len(ctl.plan(ct,k)[0]),40),-1,dtype=np.int32) for k in CONTROL}
    for path in sorted((root/'controls').glob('*.npz')):
        with np.load(path) as s:
            p,f,a,te=check_fold(s,vol,pos,splits)
            key=str(s['kind'])
            r=R.index(str(s['arm']))
            ref=ctl.plan(ct,key)[0]
            idx=[ref.index(k) for k in s['keys']]
            pred=s['pred']
            for v in np.unique(vol[te]):
                keep=vol[te]==v
                assert (result[key][p,a,r,idx,v-1]<0).all()
                result[key][p,a,r,idx,v-1]=(pred[:,keep]==(pos[te[keep],a]<0)).sum(-1)
    for k,mat in result.items():
        assert (mat if k=='legacy' else mat[:,:,1]).min()>=0
    return result


def reduce_permutations(root,ct,vol,pos,splits,jobs):
    from .permute_direction import REPEATS
    result=np.full((2,3,4,2,len(ct['remove']),REPEATS,40),-1,dtype=np.int32)
    for path in sorted((root/'permutations').glob('*.npz')):
        with np.load(path) as s:
            p,f,a,te=check_fold(s,vol,pos,splits)
            r=R.index(str(s['arm']))
            assert list(s['keys'])==list(ct['remove'])
            hits=s['hits']
            ids=s['volumes']
            baseline=s['base']
            np.testing.assert_array_equal(ids,np.unique(vol[te]))
            for j,v in enumerate(ids):
                mask=vol[te]==v
                assert int(s['n'][j])==int(mask.sum())
                observed=(baseline[:,mask]==(pos[te[mask],a]<0)).sum(-1)
                expected=jobs['hits'][p,a,r,:,jobs['panels'].index('full'),v-1,0]
                np.testing.assert_array_equal(observed,expected)
                assert (result[p,a,r,:,:,:,v-1]<0).all()
                result[p,a,r,:,:,:,v-1]=hits[:,:,:,j].transpose(1,0,2)
    assert result.min()>=0
    return result


def prior_scores(root,cfg,ct):
    prior=Path(cfg['previous'])
    with (prior/'checksums.json').open() as f:
        hashes=json.load(f)
    assert ab.d.digest(prior/'confusion.npy')==hashes['confusion.npy']
    counts=np.load(prior/'confusion.npy')
    tp,fp,fn,tn=np.moveaxis(counts,-1,0)
    acc=100.*(tp+tn)/(tp+fp+fn+tn)
    return acc.transpose(0,1,4,2,3,5,6)


def run(root,scope):
    cfg,ct=[read_json(root/(k+'.json')) for k in ('config','catalog')]
    dest=root/('tables' if scope=='all' else 'groups')
    dest.mkdir(exist_ok=True)
    data,_,groups=ab.d.read_data(Path(cfg['input']['database']),Path('configs/folds_cv5.json'))
    for k,v in data.items():
        np.testing.assert_array_equal(v,np.load(root/(k+'.npy')))
    assert groups==cfg['input']['groups']
    inp=(data['vol'],data['pos'],data['splits'])
    todo=['groups'] if scope=='groups' else ['groups','drop','add','extra']
    files=[root/'jobs'/(ab.filekey(*job)+'.npz') for stage in todo for job in ab.schedule(ct,stage)]
    assert len(set(files))==len(files)
    print('Reading',len(files),'prediction shards',flush=True)
    jobs,timing=reduce_jobs(root,ct,scope,files,*inp)
    prior=prior_scores(root,cfg,ct)
    j=jobs['panels'].index('full')
    n=jobs['totals'][None,:,None,None,:,0]
    for key,obs in [('original',jobs['hits'][:,:,:,:,j,:,0]),('shuffle',jobs['shuffled_hits'][:,:,:,:,j,:])]:
        np.testing.assert_allclose(100.*obs/n,prior[:,:,:,:,66,int(key=='shuffle')])
    np.savez_compressed(dest/'counts.npz',**jobs,prior=prior)
    save(dest/'times.csv',timing)
    print('Matched full model and full label-control rates against 2.1',flush=True)
    if scope=='all':
        perm=reduce_permutations(root,ct,*inp,jobs)
        controls=reduce_controls(root,ct,*inp)
        np.testing.assert_allclose(100.*controls['legacy'][:,:,:,0]/n[:,:,:,0],prior[:,:,:,0,0,0])
        np.savez_compressed(dest/'diagnostics.npz',permuted=perm,**controls)
        print('Verified permutation baselines and scalar U01 control',flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('run', type=Path)
    cli.add_argument('--scope',choices=['groups','all'],default='all')
    args=cli.parse_args()
    run(args.run,args.scope)
