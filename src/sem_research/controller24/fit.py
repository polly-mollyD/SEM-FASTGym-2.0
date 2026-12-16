"""Fit signed corrections without access to outer test volumes. No pickle artifacts."""
import argparse, itertools, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.preprocessing import StandardScaler
from .bank import RUN, PRIOR, PANELS, load, dump, sha

PARAMS=dict(n_estimators=64,max_depth=10,min_samples_leaf=40,max_features='sqrt',random_state=42,n_jobs=1)


def design(q,plus,minus,ids,log):
    def take(x):return np.asarray(x[...,ids],dtype=np.float64)
    def change(a,b):
        dx=b-a
        dx[...,log]=np.log(np.maximum(0,b[...,log])+1e-12)-np.log(np.maximum(0,a[...,log])+1e-12)
        return dx
    a,b=take(q),take(plus)
    pieces=[a,b,change(a,b)]
    if minus is not None:
        c=take(minus)
        pieces.extend([c,change(a,c)])
    return np.concatenate(pieces,axis=-1)


def jobs(man):
    for protocol,folds in man['folds'].items():
        for f,group in enumerate(folds):
            for variant in (['main'] if protocol=='setting' else ['main','shuffle','plus']):
                for n,panel in enumerate(PANELS):
                    yield protocol,(f,),variant,n,group
        if protocol!='setting':
            for f,g in itertools.combinations(range(5),2):
                for n,panel in enumerate(PANELS):
                    yield protocol,(f,g),'inner',n,sorted(folds[f]+folds[g])


def tag(job):
    p,fg,k,n,_=job
    return f"{p}_{'-'.join(map(str,fg))}_{k}_{n}"


def init(root):
    global DATA,MAN,ROOT,LOG
    ROOT=root
    MAN=load(root/'manifest.json')
    LOG=np.array([s['transform']=='log_ratio' for s in load(root/'schema.json')['scalars']])
    inputs=root/'inputs' if 'input_schema' in MAN else PRIOR
    vn,xyz,q0,qp,delta=[np.load(inputs/(k+'.npy')) for k in ['vol','pos','q0','q1','delta']]
    q0,qp=q0.T,qp.T
    index={(v,*p):j for j,(v,p) in enumerate(zip(vn,xyz))}
    prev=np.array([index.get((v,z-1,x,y),-1) for v,(z,x,y) in zip(vn,xyz)])
    mask=prev>=0
    assert np.array_equal(qp[prev[mask]],q0[mask])
    ids=list(range(66))
    x=design(q0,qp,None,ids,LOG)
    np.testing.assert_array_equal(x[:,132:],delta.T)
    both=design(q0[mask],qp[mask],q0[prev[mask]],ids,LOG)
    DATA=[(x,vn,-xyz),(both,vn[mask],-xyz[mask])]


class Trees:
    """Portable vectorized evaluation of a standardized forest of regression trees."""
    def __init__(self,path):
        with np.load(path,allow_pickle=False) as d:
            for k in d.files:setattr(self,k,d[k])
        self.depth=int(self.depth)
        self.n=len(self.starts)

    def predict(self,x):
        z=((x-self.mu)/self.scale).astype(np.float32)
        assert np.isfinite(z).all()
        idx=np.broadcast_to(self.starts,(len(x),self.n))
        rows=np.arange(len(x))[:,None]
        for _ in range(self.depth):
            go=z[rows,self.col[idx]]>self.cut[idx]
            idx=np.where(go,self.right[idx],self.left[idx])
        return self.value[idx].mean(axis=1)


def fit(job):
    p,fg,variant,n,excluded=job
    x,vol,y=DATA[int(variant!='plus')]
    ids=MAN['panels'][PANELS[n]]
    cols=np.concatenate([np.array(ids)+j*66 for j in range(x.shape[1]//66)])
    tr=~np.isin(vol,excluded)
    assert len(set(vol[tr]))==40-len(excluded)
    xt=x[:,cols][tr]
    labels=y[tr].copy()
    if variant=='shuffle':
        rng=np.random.default_rng(9521+100*int(p=='session')+fg[0])
        vv=vol[tr]
        for v in np.unique(vv):
            take=vv==v
            labels[take]=rng.permutation(labels[take],axis=0)
    sc=StandardScaler().fit(xt)
    forest=ExtraTreesRegressor(**PARAMS).fit(sc.transform(xt),labels)
    starts=[]; tables=[]; offset=0
    for est in forest.estimators_:
        t=est.tree_
        starts.append(offset)
        leaf=t.children_left<0
        def child(a):return np.where(leaf,np.arange(t.node_count),a)+offset
        tables.append((child(t.children_left),child(t.children_right),np.maximum(t.feature,0),
                       t.threshold,t.value[:,:,0]))
        offset+=t.node_count
    left,right,col,cut,value=[np.concatenate(q) for q in zip(*tables)]
    path=ROOT/'models'/(tag(job)+'.npz')
    tmp=path.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,starts=np.array(starts,dtype=np.int32),depth=10,mu=sc.mean_,scale=sc.scale_,
                       left=left.astype('i4'),right=right.astype('i4'),col=col.astype('i2'),cut=cut,value=value,
                       ids=ids,log=LOG[ids],training=np.unique(vol[tr]),excluded=excluded,train_n=int(tr.sum()))
    model=Trees(tmp)
    check=x[:,cols][::23]
    np.testing.assert_allclose(model.predict(check),forest.predict(sc.transform(check)),atol=1e-12,rtol=0)
    tmp.replace(path)
    return tag(job)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=RUN)
    parser.add_argument('--workers',type=int,default=4)
    opt=parser.parse_args()
    root=opt.run
    (root/'models').mkdir(exist_ok=True)
    man=load(root/'manifest.json')
    if 'input_schema' in man:
        inputs=prior=root/'inputs'
    else:
        old=load(PRIOR/'config.json')
        assert old['input']['database_hash']==man['database_sha256']
        prior=Path(old['previous'])
        inputs=PRIOR
    hashes=load(prior/'checksums.json')
    for k in ('vol','pos','q0','q1','delta'):
        assert hashes[k+'.npy']==sha(inputs/(k+'.npy'))
    dump(root/'fit.json',dict(parameters=PARAMS,prior=inputs.as_posix(),input_hashes={k:hashes[k] for k in hashes if k.endswith('.npy')}))
    work=[j for j in jobs(load(root/'manifest.json')) if not (root/'models'/(tag(j)+'.npz')).exists()]
    start=time.perf_counter()
    with ProcessPoolExecutor(opt.workers,initializer=init,initargs=(root,)) as pool:
        futures=[pool.submit(fit,j) for j in work]
        with (root/'fit.log').open('a') as log:
            for i,f in enumerate(as_completed(futures),1):
                line=f'{i}/{len(work)} {f.result()} {time.perf_counter()-start:.1f}s'
                print(line,file=log,flush=True)
                if i%40==0:print(line,flush=True)
    dump(root/'model_hashes.json',{p.name:sha(p) for p in sorted((root/'models').glob('*.npz'))})


if __name__=='__main__':main()
