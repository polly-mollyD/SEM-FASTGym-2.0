"""Paired update of 2.1 and selected 2.3 contrasts on the matched +Z starts."""
import argparse,time,itertools
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sem_research.feature_research import direction as d
from .bank import PRIOR,load,write,PANELS
from .aligned import NEW
from .scores import ci,weights

SETS=PANELS+['minus_b0','minus_U01_b0_moments']


def init(root):
    global DATA,CT
    DATA={k:np.load(root/'inputs'/(k+'.npy'),mmap_mode='r') for k in ('q0','q1','delta','vol','pos')}
    DATA['splits']=np.load(PRIOR/'splits.npy')
    CT=load(PRIOR/'catalog.json')


def score(job):
    p,f,a,r,offset=job
    data=DATA
    ok,y=d.targets(data['pos'],a)
    test=ok&(data['splits'][p]==f)
    train=ok&~test
    vt=data['vol'][test]
    ids=np.unique(vt)
    res=[]
    for j in range(offset,min(offset+6,72)):
        features=[j] if j<66 else CT['sets'][SETS[j-66]]
        x=np.concatenate([data[k][features] for k in (['q0'] if r==0 else ['q0','q1','delta'])]).T.copy()
        scale=StandardScaler().fit(x[train])
        args=dict(d.TREE)
        if j>=66:args.update(n_estimators=64,max_features='sqrt')
        trainx,testx=scale.transform(x[train]),scale.transform(x[test])
        for m,model in enumerate([ExtraTreesClassifier(**args),LogisticRegression(**d.LOGIT)]):
            hit=model.fit(trainx,y[train]).predict(testx)==y[test]
            res.append((j,m,[100*hit[vt==v].mean() for v in ids]))
    return p,a,r,ids,res


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',type=Path,default=NEW)
    parser.add_argument('--workers',type=int,default=8)
    opt=parser.parse_args()
    root=opt.run
    with np.load(PRIOR/'tables/counts.npz') as data:
        solo=data['prior'][:,:,:2,:,:66,0]
        names=list(data['panels'])
        group=data['hits'][:,:,:2,:,:,:,0]/data['totals'][None,:,None,None,None,:,0]*100
    before=np.concatenate([solo,group[:,:,:,:,[names.index(k) for k in SETS]]],axis=4)
    after=before.copy()
    after[:,:,:,:,18:]=np.nan
    jobs=list(itertools.product(range(2),range(5),range(3),range(2),range(18,72,6)))
    start=time.perf_counter()
    with ProcessPoolExecutor(opt.workers,initializer=init,initargs=(root,)) as pool:
        work=[pool.submit(score,j) for j in jobs]
        with (root/'screen.log').open('w') as log:
            for i,future in enumerate(as_completed(work),1):
                p,a,r,ids,res=future.result()
                for j,m,raw in res:after[p,a,r,m,j,ids-1]=raw
                if i%10==0:print(f'{i}/{len(work)} {time.perf_counter()-start:.1f}s',file=log,flush=True)
    assert np.isfinite(after).all()
    out=[]
    labels=load(PRIOR/'catalog.json')['names']+SETS
    np.savez_compressed(root/'tables/direction_before_after.npz',before=before,after=after,labels=labels)
    for p,a,r,m in np.ndindex(2,3,2,2):
        ix=p,a,r,m
        diff=after[ix]-before[ix]
        gain,lo,hi=ci(diff.T,weights(40))
        for j,k in enumerate(labels):
            out.append(dict(protocol=['official','session'][p],axis='ZXY'[a],arm=['single','combined'][r],
                model=['ExtraTrees','Logistic'][m],feature=k,refit=int(j>=18),previous=before[ix][j].mean(),
                aligned=after[ix][j].mean(),gain_pp=gain[j],lo=lo[j],hi=hi[j],
                drop_old=(before[ix][69]-before[ix][j]).mean() if j>=70 else '',
                drop_new=(after[ix][69]-after[ix][j]).mean() if j>=70 else ''))
    write(root/'tables/direction_before_after.csv',out)
    print('Direction comparisons',len(out))


if __name__=='__main__':main()
