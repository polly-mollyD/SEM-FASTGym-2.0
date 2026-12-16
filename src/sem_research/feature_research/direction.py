"""Experiment 2.1. Compare individual direction cues on identical real +Z pairs."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
import json
from pathlib import Path
import platform
import sqlite3
import time
import warnings

import numpy as np
import sklearn
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

AXES = 'ZXY'
PROTOCOLS = ('official', 'session')
MODELS = ('ExtraTrees', 'Logistic')
ARMS = ('single', 'combined', 'change', 'absolute')
TREE = dict(n_estimators=32, max_depth=10, min_samples_leaf=40, max_features=1.0,
            n_jobs=1, random_state=42)
LOGIT = dict(solver='newton-cholesky', max_iter=100, tol=1e-6)
GROUPS = ((1, 13), (14, 17), (18, 24), (25, 31), (32, 40))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read_data(folder, folds):
    desc = json.loads((folder / 'run.json').read_text())
    for name in ('features.sqlite', 'schema.json'):
        if digest(folder / name) != desc['checksums'][name]:
            raise ValueError(f'Checksum failed for {name}')
    schema = json.loads((folder / 'schema.json').read_text())
    db = sqlite3.connect((folder / 'features.sqlite').resolve().as_uri()+'?mode=ro', uri=True)
    names = [s['name'] for s in schema['scalars']]
    if names != [c[1] for c in db.execute('pragma table_info(features)')][1:] or len(names) != 66:
        raise ValueError('Column mismatch')
    frame = list(db.execute('SELECT frame_id,volume,iz,ix,iy FROM frame_index ORDER BY frame_id'))
    values = np.array(db.execute('SELECT * FROM features ORDER BY frame_id').fetchall())
    valid = np.array(db.execute('SELECT * FROM validity ORDER BY frame_id').fetchall())
    db.close()
    ids = np.array([r[0] for r in frame])
    if not (len(ids)==25346 and np.array_equal(ids,values[:,0]) and np.array_equal(ids,valid[:,0])
            and valid[:,1:].all() and np.isfinite(values).all()):
        raise ValueError('Incomplete data. Missingness requires a separate protocol.')
    lookup = {tuple(r[1:]):i for i,r in enumerate(frame)}
    pairs = [(i,lookup[v,z+1,x,y]) for i,(_,v,z,x,y) in enumerate(frame) if (v,z+1,x,y) in lookup]
    a,b = np.array(pairs).T
    vol = np.array([int(r[1][4:]) for r in frame])[a]
    pos = np.array([r[2:] for r in frame])[a]
    assert len(a)==22442 and len(lookup)==len(ids)
    assert np.all(np.array([r[2:] for r in frame])[b]==pos+[1,0,0])
    official=json.loads(folds.read_text())['folds']
    universe={f'vol_{i:02}' for i in range(1,41)}
    for f in official:
        assert set(f['train']) == universe-set(f['val']) and len(f['val'])==8
    groups=[[[int(v[4:]) for v in f['val']] for f in official],
            [list(range(l,h+1)) for l,h in GROUPS]]
    splits=np.zeros((2,len(a)),dtype=np.int8)
    for k,g in enumerate(groups):
        assert sorted(sum(g,[]))==list(range(1,41))
        for j,vs in enumerate(g):
            splits[k,np.isin(vol,vs)]=j
    q0,q1=values[a,1:],values[b,1:]
    log=np.array([s['transform']=='log_ratio' for s in schema['scalars']])
    delta=changes(q0,q1,log,schema['config']['epsilon'])
    return dict(vol=vol, pos=pos, start_id=ids[a], probe_id=ids[b], splits=splits,
                q0=q0.T.copy(),q1=q1.T.copy(),delta=delta.T.copy()), schema, groups


def changes(q0,q1,log,eps):
    delta=q1-q0
    delta[:,log]=np.log(np.maximum(q1[:,log],0)+eps)-np.log(np.maximum(q0[:,log],0)+eps)
    return delta


def targets(pos,axis):
    # Positive class = move in the positive direction from the initial frame.
    return pos[:,axis]!=0, pos[:,axis]<0


def design(data,j,arm):
    key=slice(None) if j==66 else slice(j,j+1)
    cols={'single':['q0'],'combined':['q0','q1','delta'],'change':['delta'],
          'absolute':['q0','q1']}[arm]
    return np.concatenate([data[c][key] for c in cols]).T.copy()


def shuffle(y,vol,seed):
    rng=np.random.default_rng(seed)
    answer=y.copy()
    for v in np.unique(vol):
        mask=vol==v
        answer[mask]=rng.permutation(y[mask])
    return answer


def init_worker(folder):
    global DATA,ROOT
    ROOT=folder
    DATA={k:np.load(folder/(k+'.npy'),mmap_mode='r') for k in ('q0','q1','delta','vol','pos','splits')}
    warnings.filterwarnings('error',category=ConvergenceWarning)


def task(protocol,fold,axis,js,arms):
    started=time.perf_counter()
    d=DATA
    ok,y=targets(d['pos'],axis)
    test=ok & (d['splits'][protocol]==fold)
    train=ok & (d['splits'][protocol]!=fold)
    yy=y[train]
    labels=[yy,shuffle(yy,d['vol'][train],1000+100*protocol+10*fold+axis)]
    out=np.empty((len(js),len(arms),2,2,int(test.sum())),dtype=bool)
    for u,j in enumerate(js):
        for a,arm in enumerate(arms):
            x=design(d,j,arm)
            scaler=StandardScaler().fit(x[train])
            xt=scaler.transform(x[train])
            xv=scaler.transform(x[test])
            for s,l in enumerate(labels):
                options=dict(TREE)
                if j==66:
                    options.update(max_features='sqrt',n_estimators=64)
                out[u,a,0,s]=ExtraTreesClassifier(**options).fit(xt,l).predict(xv)
                out[u,a,1,s]=LogisticRegression(**LOGIT).fit(xt,l).predict(xv)
    key=f'{protocol}_{fold}_{axis}_{js[0]:02}_{arms[0]}'
    tmp=ROOT/'jobs'/(key+'.part.npz')
    np.savez_compressed(tmp, js=js, arms=arms, protocol=protocol, fold=fold, axis=axis,
                        idx=np.flatnonzero(test), pred=out, majority=int(yy.mean()>.5))
    tmp.replace(ROOT/'jobs'/(key+'.npz'))
    return key,round(time.perf_counter()-started,2)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--db',type=Path,required=True)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--folds',type=Path,default=Path('configs/folds_cv5.json'))
    parser.add_argument('--workers',type=int,default=10)
    args=parser.parse_args()
    root=args.run
    data,schema,groups=read_data(args.db,args.folds)
    cfg=dict(database=args.db.as_posix(),database_hash=digest(args.db/'features.sqlite'),
             folds_hash=digest(args.folds), code_hash=digest(Path(__file__)),groups=groups,
             tree=TREE, logistic=LOGIT, python=platform.python_version(),sklearn=sklearn.__version__,
             numpy=np.__version__,workers=args.workers,bootstrap=2000,bootstrap_seed=2026)
    if not root.exists():
        (root/'jobs').mkdir(parents=True)
        for k,v in data.items():
            np.save(root/(k+'.npy'),v)
        (root/'config.json').write_text(json.dumps(cfg,indent=2))
        (root/'schema.json').write_text(json.dumps(schema,indent=2))
    else:
        assert json.loads((root/'config.json').read_text())==cfg
        for k,v in data.items():
            np.testing.assert_array_equal(np.load(root/(k+'.npy')),v)
    started=time.perf_counter()
    print(root, 'matched starts',len(data['vol']), 'nonzero',np.count_nonzero(data['pos'],axis=0),flush=True)
    jobs=[]
    for arms in (ARMS[:2],ARMS[2:]):
        for j in [66]+list(range(0,66,6)):
            for p in range(2):
                for f in range(5):
                    for a in range(3):
                        if not (root/'jobs'/f'{p}_{f}_{a}_{j:02}_{arms[0]}.npz').exists():
                            jobs.append((p,f,a,list(range(j,min(67,j+6))),arms))
    log=root/'progress.log'
    with ProcessPoolExecutor(args.workers,initializer=init_worker,initargs=(root,)) as pool:
        futures=[pool.submit(task,*job) for job in jobs]
        for n,f in enumerate(as_completed(futures),1):
            k,t=f.result()
            msg=f'{n}/{len(futures)} {k} {t}s, elapsed {time.perf_counter()-started:.1f}s'
            with log.open('a') as file:
                file.write(msg+'\n')
            if n%30==0:print(msg,flush=True)


if __name__=='__main__':
    main()
