"""Nested assessment of compact-panel selection using 2.2 combined inputs."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
from itertools import combinations
from pathlib import Path
import time
import numpy as np
from sklearn.preprocessing import StandardScaler

from . import ablation as ab
from .ablation_report import Results,attach
from .ablation_scores import P,M,A,CONTROL,group_ids,save,read_json


def candidates(ct):
    return [k for k,v in ct['groups'].items() if len(v)<=14 or k=='full']


def select(score,keys,ct,margin):
    """Use a common panel across axes. Size first, then higher worst difference, then mean."""
    if score.shape!=(len(keys),3) or not np.isfinite(score).all():
        raise ValueError('Missing inner results')
    dif=score-score[keys.index('full')]
    eligible=[j for j in range(len(keys)) if min(dif[j])>=-margin]
    return min(eligible,key=lambda j:(len(ct['groups'][keys[j]]),-min(dif[j]),-score[j].mean(),keys[j]))


def nested_masks(pos,splits,p,axis,f,g):
    if f==g:
        raise ValueError('Outer and inner folds must differ')
    excluded=np.isin(splits[p],[f,g])
    return (pos[:,axis]!=0)&~excluded,(pos[:,axis]!=0)&excluded


def job(p,f,g,a,keys):
    d=ab.DATA
    tr,te=nested_masks(d['pos'],d['splits'],p,a,f,g)
    y=d['pos'][:,a]<0
    v=d['vol'][te]
    ids=np.unique(v)
    pred=np.empty((len(keys),2,len(v)),dtype=bool)
    # Training excludes both folds. One fit supplies two reciprocal inner evaluations.
    for j,k in enumerate(keys):
        x=ab.design(d,ab.CAT['sets'][k],'combined')
        scale=StandardScaler().fit(x[tr])
        train,test=scale.transform(x[tr]),scale.transform(x[te])
        for m,model in enumerate(ab.models()):
            pred[j,m]=model.fit(train,y[tr]).predict(test)
    name=f'{p}_{f}_{g}_{a}_{keys[0]}'
    tmp=ab.ROOT/'nested'/(name+'.part.npz')
    np.savez_compressed(tmp,p=p,f=f,g=g,a=a,train_vol=np.unique(d['vol'][tr]),test=np.flatnonzero(te),
                        keys=keys,pred=pred)
    tmp.replace(ab.ROOT/'nested'/(name+'.npz'))
    return name


def finish(root,ct):
    results=Results(root,'groups')
    vol,pos,splits=[np.load(root/(k+'.npy')) for k in ('vol','pos','splits')]
    keys=candidates(ct)
    accuracies=np.full((2,5,2,len(keys),3,40),np.nan)
    for path in (root/'nested').glob('*.npz'):
        with np.load(path) as s:
            p,f,g,a=(int(s[c]) for c in ('p','f','g','a'))
            tr,te=nested_masks(pos,splits,p,a,f,g)
            np.testing.assert_array_equal(np.flatnonzero(te),s['test'])
            np.testing.assert_array_equal(np.unique(vol[tr]),s['train_vol'])
            assert not set(vol[te]).intersection(s['train_vol'])
            ok=s['pred']==(pos[te,a]<0)
            js=[keys.index(k) for k in s['keys']]
            for outer,inner in [(f,g),(g,f)]:
                for i in group_ids(results.cfg,p)[inner]:
                    assert np.isnan(accuracies[p,outer,:,js,a,i]).all()
                    accuracies[p,outer,:,js,a,i]=ok[:,:,vol[te]==i+1].mean(-1)*100
    dest=root/'selection'
    dest.mkdir(exist_ok=True)
    inner_rows=[]
    decisions=[]
    summary=[]
    volumes=[]
    for p,m in np.ndindex(2,2):
        vs=group_ids(results.cfg,p)
        for margin in [1.,2.,3.]:
            score=np.full((3,40),np.nan)
            dims=np.zeros(40)
            for f,group in enumerate(vs):
                matrix=accuracies[p,f,m]
                assert np.isnan(matrix[:,:,group]).all()
                train_ids=np.setdiff1d(np.arange(40),group)
                inner=matrix[:,:,train_ids].mean(-1)
                i=select(inner,keys,ct,margin)
                if margin==1:
                    for k,row in zip(keys,inner):
                        inner_rows.append(dict(protocol=P[p],model=M[m],outer=f,panel=k,
                                               **dict(zip(A,row))))
                k=keys[i]
                j=results.keys.index(k)
                score[:,group]=results.acc[p,:,1,m,j][:,group]
                dims[group]=len(ct['groups'][k])
                decisions.append(dict(protocol=P[p],model=M[m],margin=margin,outer=f,
                    held_out='|'.join(str(i+1) for i in group),panel=k,scalars=len(ct['groups'][k]),
                    **{'inner_'+a:inner[i,t] for t,a in enumerate(A)},
                    **{'outer_'+a:score[t,group].mean() for t,a in enumerate(A)}))
                for v in group:
                    volumes.append(dict(protocol=P[p],model=M[m],margin=margin,outer=f,
                                        volume=f'vol_{v+1:02}',panel=k,scalars=int(dims[v]),
                                        **dict(zip(A,score[:,v]))))
            assert np.isfinite(score).all()
            rows=[dict(protocol=P[p],model=M[m],margin=margin,axis=a,
                       mean_dimension=dims.mean(),min_dimension=int(dims.min()),
                       max_dimension=int(dims.max()),fallback_volumes=int(sum(dims==66)),
                       session_25_31=score[t,24:31].mean()) for t,a in enumerate(A)]
            attach(rows,'accuracy',score,results.w)
            attach(rows,'vs_full',score-results.full[p,:,1,m],results.w,True)
            summary.extend(rows)
    save(dest/'inner_scores.csv',inner_rows)
    save(dest/'choices.csv',decisions)
    save(dest/'by_volume.csv',volumes)
    save(dest/'summary.csv',summary)
    print('Nested assessment complete',len(keys),'candidate panels',len(decisions),'decisions',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    parser.add_argument('--workers',type=int,default=3)
    args=parser.parse_args()
    root=args.run
    prior=Path(read_json(root/'config.json')['previous'])
    ct=ab.prepare(root,prior)
    keys=candidates(ct)
    (root/'nested').mkdir(exist_ok=True)
    jobs=[(p,f,g,a,keys[i:i+4]) for p in range(2) for f,g in combinations(range(5),2)
          for a in range(3) for i in range(0,len(keys),4)
          if not (root/'nested'/f'{p}_{f}_{g}_{a}_{keys[i]}.npz').exists()]
    start=time.perf_counter()
    with ProcessPoolExecutor(args.workers,initializer=ab.init,initargs=(root,)) as pool:
        futures=[pool.submit(job,*j) for j in jobs]
        with (root/'nested.log').open('a') as log:
            for n,f in enumerate(as_completed(futures),1):
                line=f'{n}/{len(futures)} {f.result()} elapsed={time.perf_counter()-start:.1f}s'
                print(line,file=log,flush=True)
                if n%100==0:print(line,flush=True)
    finish(root,ct)


if __name__=='__main__':
    main()
