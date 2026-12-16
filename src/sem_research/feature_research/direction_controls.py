"""Sensitivity to tree feature subsampling in small panels and alternate seeds."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import time

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.preprocessing import StandardScaler

from . import ablation as ab

# The add-one control matches the scalar estimator used for Experiment 2.1.
# Repeat the combined-arm comparison under the original reference estimator
# at fixed hyperparameters for small panels, and vary seed for major panels.
PANELS=['U01','U','U01_Q','U01_moments','b0','F03','U01_b0','U01_F03','F',
        'TF','full','U01_Q_moments','U01_b0_Q','U01_b0_moments',
        'U01_b0_Q_moments','U01_b0_Q_moments_U02']


def plan(cat,kind):
    if kind=='legacy':
        keys=list(dict.fromkeys(['U01']+[k for k in cat['groups'] if len(cat['sets'][k])<=3]+
                                [k for k in cat['sets'] if k.startswith('plus_')]))
        return keys,dict(ab.d.TREE)
    if kind=='all64':
        return ['U01','U02','U','U01_Q','U01_moments'],dict(ab.d.TREE,n_estimators=64)
    if kind=='sqrt32':
        return ['U01','U02','U','U01_Q','U01_moments'],dict(ab.d.TREE,max_features='sqrt')
    if kind in ('seed43','seed44'):
        return PANELS,dict(ab.TREES, random_state=int(kind[4:]))
    raise ValueError(kind)


def one(kind,p,f,a,arm,offset):
    now=time.perf_counter()
    keys,params=plan(ab.CAT,kind)
    keys=keys[offset:offset+8]
    tr,te,y=ab.parts(ab.DATA,p,f,a)
    preds=np.empty((len(keys),int(te.sum())),dtype=bool)
    for i,k in enumerate(keys):
        x=ab.design(ab.DATA,ab.CAT['sets'][k],arm)
        scaler=StandardScaler().fit(x[tr])
        model=ExtraTreesClassifier(**params).fit(scaler.transform(x[tr]),y[tr])
        preds[i]=model.predict(scaler.transform(x[te]))
    name=f'{kind}_{p}_{f}_{a}_{arm}_{offset}'
    tmp=ab.ROOT/'controls'/(name+'.part.npz')
    np.savez_compressed(tmp,keys=keys,p=p,f=f,a=a,arm=arm,kind=kind,
                        test=np.flatnonzero(te),pred=preds)
    tmp.replace(ab.ROOT/'controls'/(name+'.npz'))
    return name,time.perf_counter()-now


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('run', type=Path)
    cli.add_argument('--workers',type=int,default=3)
    args=cli.parse_args()
    root=args.run
    prior=Path(json.loads((root/'config.json').read_text())['previous'])
    cat=ab.prepare(root,prior)
    (root/'controls').mkdir(exist_ok=True)
    jobs=[]
    for kind in ['sqrt32','all64','legacy','seed43','seed44']:
        for arm in (ab.PRIMARY+ab.AUX if kind=='legacy' else ('combined',)):
            for offset in range(0,len(plan(cat,kind)[0]),8):
                for p in range(2):
                    for f in range(5):
                        for a in range(3):
                            name=f'{kind}_{p}_{f}_{a}_{arm}_{offset}'
                            if not (root/'controls'/(name+'.npz')).exists():
                                jobs.append((kind,p,f,a,arm,offset))
    start=time.perf_counter()
    with ProcessPoolExecutor(args.workers,initializer=ab.init,initargs=(root,)) as pool:
        futures=[pool.submit(one,*j) for j in jobs]
        with (root/'controls.log').open('a') as log:
            for n,f in enumerate(as_completed(futures),1):
                key,t=f.result()
                line=f'{n}/{len(futures)} {key} {t:.2f}s elapsed={time.perf_counter()-start:.1f}s'
                print(line,file=log,flush=True)
                if n%200==0:print(line,flush=True)


if __name__=='__main__':
    main()
