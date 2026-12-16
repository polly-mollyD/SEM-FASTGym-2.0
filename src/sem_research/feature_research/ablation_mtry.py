"""Separate changes in the Extra Trees split budget from removed measurements."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
from math import isqrt
from pathlib import Path
import time
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.preprocessing import StandardScaler
from . import ablation as ab
from .ablation_report import Results,attach
from .ablation_scores import read_json,save,P,A,R,check_fold


def budget(count,arm):
    return isqrt(count*len(ab.INPUTS[arm]))


def settings(ct,arm):
    return sorted({budget(66-len(ids),arm) for ids in ct['remove'].values()}-{budget(66,arm)})


def job(p,f,a,arm):
    train,test,y=ab.parts(ab.DATA,p,f,a)
    x=ab.design(ab.DATA,ab.FULL,arm)
    sc=StandardScaler().fit(x[train])
    xt,xv=sc.transform(x[train]),sc.transform(x[test])
    k=settings(ab.CAT,arm)
    preds=[]
    for value in k:
        classifier=ExtraTreesClassifier(**dict(ab.TREES,max_features=value))
        preds.append(classifier.fit(xt,y[train]).predict(xv))
    name=f'{p}_{f}_{a}_{arm}'
    tmp=ab.ROOT/'mtry'/(name+'.part.npz')
    np.savez_compressed(tmp,p=p,f=f,a=a,arm=arm,k=k,test=np.flatnonzero(test),pred=preds)
    tmp.replace(ab.ROOT/'mtry'/(name+'.npz'))
    return name


def finish(root):
    res=Results(root)
    vol,pos,splits=[np.load(root/(k+'.npy')) for k in ('vol','pos','splits')]
    keys=list(res.ct['remove'])
    ref=np.full((2,3,4,15,40),np.nan)
    for r,arm in enumerate(R):
        ref[:,:,r,budget(66,arm)]=res.full[:,:,r,0]
    for path in (root/'mtry').glob('*.npz'):
        with np.load(path) as s:
            p,f,a,te=check_fold(s,vol,pos,splits)
            r=R.index(str(s['arm']))
            for v in set(vol[te]):
                select=vol[te]==v
                correct=s['pred'][:,select]==(pos[te[select],a]<0)
                ref[p,a,r,s['k'],v-1]=100.*correct.mean(1)
    output=[]
    for p,a,r in np.ndindex(2,3,4):
        base=res.full[p,a,r,0]
        counts=[budget(66-len(res.ct['remove'][k]),R[r]) for k in keys]
        matched=ref[p,a,r,counts]
        reduced=res.acc[p,a,r,0,[res.keys.index('minus_'+k) for k in keys]]
        assert np.isfinite(matched).all()
        rows=[dict(protocol=P[p],axis=A[a],arm=R[r],feature=k,
                   k_full=budget(66,R[r]),k_reduced=counts[i],
                   accuracy_full=base.mean(),accuracy_full_matched=matched[i].mean(),
                   accuracy_reduced=reduced[i].mean()) for i,k in enumerate(keys)]
        attach(rows,'standard_drop',base-reduced,res.w)
        attach(rows,'split_budget_component',base-matched,res.w)
        attach(rows,'fixed_k_drop',matched-reduced,res.w,True)
        np.testing.assert_allclose(base-reduced,(base-matched)+(matched-reduced),atol=1.e-10)
        output.extend(rows)
    save(res.dest/'drop_fixed_k.csv',output)
    np.save(res.dest/'split_budget_reference.npy',ref)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--report-only',action='store_true')
    args=parser.parse_args()
    root=args.run
    if args.report_only:
        finish(root)
        return
    ab.prepare(root,Path(read_json(root/'config.json')['previous']))
    (root/'mtry').mkdir(exist_ok=True)
    jobs=[(p,f,a,arm) for arm in ab.PRIMARY+ab.AUX for p in range(2) for f in range(5) for a in range(3)
          if not (root/'mtry'/f'{p}_{f}_{a}_{arm}.npz').exists()]
    start=time.perf_counter()
    with ProcessPoolExecutor(args.workers,initializer=ab.init,initargs=(root,)) as pool:
        futures=[pool.submit(job,*j) for j in jobs]
        with (root/'mtry.log').open('a') as log:
            for n,f in enumerate(as_completed(futures),1):
                line=f'{n}/{len(futures)} {f.result()} elapsed={time.perf_counter()-start:.1f}s'
                print(line,file=log,flush=True)
                if n%30==0:print(line,flush=True)


if __name__=='__main__':
    main()
