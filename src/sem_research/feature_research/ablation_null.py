"""Post-hoc sensitivity to the training-label shuffle on held-out session X/Y."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import time
import numpy as np
from sklearn.preprocessing import StandardScaler

from . import ablation as ab
from .ablation_report import Results
from .ablation_scores import save

PANELS = ['full','U01_b0_moments','b0']
DRAWS = 32


def fit(f,a,start):
    tr,te,y=ab.parts(ab.DATA,1,f,a)
    base=1100+10*f+a
    seeds=base+np.arange(start,start+4)*10000
    labels=[ab.d.shuffle(y[tr],ab.DATA['vol'][tr],int(seed)) for seed in seeds]
    pred=np.empty((len(PANELS),4,int(te.sum())),dtype=bool)
    for i,k in enumerate(PANELS):
        x=ab.design(ab.DATA,ab.CAT['sets'][k],'combined')
        scaler=StandardScaler().fit(x[tr])
        xt,xv=scaler.transform(x[tr]),scaler.transform(x[te])
        for j,lab in enumerate(labels):
            model=ab.models()[0]
            pred[i,j]=model.fit(xt,lab).predict(xv)
    name=f'{f}_{a}_{start}'
    path=ab.ROOT/'null'/name
    tmp=path.with_suffix('.part.npz')
    np.savez_compressed(tmp,f=f,a=a,seeds=seeds,start=start,test=np.flatnonzero(te),pred=pred)
    tmp.replace(path.with_suffix('.npz'))
    return name


def integrate(root):
    res=Results(root,'groups')
    vol,pos,splits=[np.load(root/(k+'.npy')) for k in ('vol','pos','splits')]
    hit=np.full((2,len(PANELS),DRAWS,40),-1)
    for path in (root/'null').glob('*.npz'):
        with np.load(path) as d:
            f,a,start=[int(d[k]) for k in ('f','a','start')]
            np.testing.assert_array_equal(d['seeds'],1100+10*f+a+10000*np.arange(start,start+4))
            te=d['test']
            np.testing.assert_array_equal(te,np.flatnonzero((pos[:,a]!=0)&(splits[1]==f)))
            ok=d['pred']==(pos[te,a]<0)
            for v in np.unique(vol[te]):
                hit[a-1,:,start:start+4,v-1]=ok[:,:,vol[te]==v].sum(-1)
    assert hit.min()>=0
    report=[]
    for a in (1,2):
        for i,k in enumerate(PANELS):
            idx=res.keys.index(k)
            np.testing.assert_array_equal(hit[a-1,i,0],res.shuf[1,a,1,0,idx])
            acc=100.*hit[a-1,i]/res.ns[a,:,0]
            scores=acc.mean(-1)
            real=res.acc[1,a,1,0,idx]
            for j in range(DRAWS):
                report.append(dict(protocol='session',axis='ZXY'[a],model='ExtraTrees',arm='combined',panel=k,
                    draw=j,accuracy=scores[j],real=real.mean(),v25_31=acc[j,24:31].mean(),real_25_31=real[24:31].mean(),
                    mean_null=scores.mean(),sd_null=scores.std(ddof=1),min_null=scores.min(),max_null=scores.max(),
                    at_least_real=int(sum(scores>=real.mean()))))
    (root/'tables').mkdir(exist_ok=True)
    save(root/'tables'/'shuffle_sensitivity.csv',report)


if __name__=='__main__':
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument('run',type=Path)
    args.add_argument('--workers',type=int,default=4)
    args.add_argument('--report-only',action='store_true')
    opt=args.parse_args()
    root=opt.run
    if not opt.report_only:
        (root/'null').mkdir(exist_ok=True)
        jobs=[(f,a,s) for s in range(0,DRAWS,4) for a in (2,1) for f in range(5)
              if not (root/'null'/f'{f}_{a}_{s}.npz').exists()]
        tick=time.perf_counter()
        with ProcessPoolExecutor(opt.workers,initializer=ab.init,initargs=(root,)) as pool:
            futures=[pool.submit(fit,*job) for job in jobs]
            with (root/'null.log').open('a') as log:
                for n,f in enumerate(as_completed(futures),1):
                    line=f'{n}/{len(futures)} {f.result()} elapsed={time.perf_counter()-tick:.1f}s'
                    print(line,file=log,flush=True)
                    if n%20==0:print(line,flush=True)
    integrate(root)
