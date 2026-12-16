"""Joint permutation of each scalar or logical block within held-out volumes."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import time

import numpy as np
from sklearn.preprocessing import StandardScaler

from . import ablation as ab

REPEATS = 5


def permutation_indices(volumes, seed, repeats=REPEATS):
    rng = np.random.default_rng(seed)
    result = np.empty((repeats,len(volumes)), dtype=np.int32)
    for v in np.unique(volumes):
        selected = np.flatnonzero(volumes == v)
        for rep in result:
            rep[selected] = rng.permutation(selected)
    return result


def joint_columns(subset, arm):
    """Expand a set of raw feature indices across every available channel."""
    return np.array([j+66*offset for offset in range(len(ab.INPUTS[arm])) for j in subset])


def tree_votes(forest, x):
    # Avoid repeated estimator input checks. Same leaf probabilities as sklearn.
    scores = np.zeros((len(x),2))
    for tree in forest.estimators_:
        scores += tree.tree_.predict(x)
    return scores.argmax(axis=1).astype(bool)


def task(p,f,a,arm):
    start=time.perf_counter()
    d=ab.DATA
    tr,te,y=ab.parts(d,p,f,a)
    X=ab.design(d,ab.FULL,arm)
    sc=StandardScaler().fit(X[tr])
    xt,xv=sc.transform(X[tr]),sc.transform(X[te])
    forest,linear=ab.models()
    for model in (forest,linear):
        model.fit(xt,y[tr])
    truth=y[te]
    base=np.array([model.predict(xv) for model in (forest,linear)])
    vol=d['vol'][te]
    vs,vi=np.unique(vol,return_inverse=True)
    order=permutation_indices(vol, 4800+100*p+10*f+a)
    assert np.all(vol[order]==vol)
    xv32=np.ascontiguousarray(xv,dtype=np.float32)
    assert np.array_equal(tree_votes(forest,xv32),base[0])
    keys=list(ab.CAT['remove'])
    hits=np.empty((len(keys),2,REPEATS,len(vs)),dtype=np.int32)
    # Work in batches. The same row mapping is used for every column in a block.
    expanded=np.tile(xv32,(REPEATS,1))
    dec=linear.decision_function(xv)
    for i,k in enumerate(keys):
        cols=joint_columns(ab.CAT['remove'][k],arm)
        expanded[:,cols]=xv32[order.ravel()[:,None],cols]
        tree=tree_votes(forest,expanded).reshape(REPEATS,-1)
        part=xv[:,cols] @ linear.coef_[0,cols]
        logit=(dec-part+part[order])>0
        if i==0 or k in ('T','F','F03'):
            check=xv.copy()
            check[:,cols]=xv[order[0][:,None],cols]
            assert np.array_equal(forest.predict(check),tree[0])
            assert np.array_equal(linear.predict(check),logit[0])
        for m,pred in enumerate((tree,logit)):
            for r,correct in enumerate(pred==truth):
                hits[i,m,r]=np.bincount(vi,weights=correct)
        expanded[:,cols]=np.tile(xv32[:,cols],(REPEATS,1))
    key=f'{p}_{f}_{a}_{arm}'
    tmp=ab.ROOT/'permutations'/(key+'.part.npz')
    np.savez_compressed(tmp,base=base,hits=hits,volumes=vs,keys=keys,p=p,f=f,a=a,arm=arm,
                        test=np.flatnonzero(te),n=np.bincount(vi))
    tmp.replace(ab.ROOT/'permutations'/(key+'.npz'))
    return key,time.perf_counter()-start


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('run', type=Path)
    cli.add_argument('--workers',type=int,default=3)
    cli.add_argument('--arms',nargs='+',default=list(ab.PRIMARY+ab.AUX))
    args=cli.parse_args()
    root=args.run
    prior=Path(json.loads((root/'config.json').read_text())['previous'])
    ab.prepare(root,prior)
    (root/'permutations').mkdir(exist_ok=True)
    jobs=[(p,f,a,arm) for arm in args.arms for p in range(2) for f in range(5) for a in range(3)
          if not (root/'permutations'/f'{p}_{f}_{a}_{arm}.npz').exists()]
    start=time.perf_counter()
    with ProcessPoolExecutor(args.workers,initializer=ab.init,initargs=(root,)) as pool:
        futures=[pool.submit(task,*j) for j in jobs]
        with (root/'permutation.log').open('a') as log:
            for n,f in enumerate(as_completed(futures),1):
                key,t=f.result()
                line=f'{n}/{len(futures)} {key} {t:.2f}s elapsed={time.perf_counter()-start:.1f}s'
                print(line,file=log,flush=True)
                if n%20==0:print(line,flush=True)


if __name__=='__main__':
    main()
