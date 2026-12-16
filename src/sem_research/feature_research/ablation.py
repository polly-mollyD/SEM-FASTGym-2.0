"""Matched direction experiments 2.2–2.3. See docs/direction_22_23.md."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import json
import platform
import time
import warnings

import numpy as np
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression

from . import direction as d

INPUTS = dict(single=('q0',), combined=('q0','q1','delta'),
              change=('delta',), absolute=('q0','q1'))
FULL = tuple(range(66))
PRIMARY = ('combined','single')
AUX = ('change','absolute')
TREES = dict(d.TREE, max_features='sqrt', n_estimators=64)
BLOCKS = ('U','T','F')


def catalog(schema):
    scalars = schema['scalars']
    names = [s['name'] for s in scalars]
    base = {s['group']: [] for s in scalars}
    for j,s in enumerate(scalars):
        base[s['group']].append(j)
    def join(*groups):
        return sorted(set(i for g in groups for i in base[g]))
    for letter in BLOCKS:
        base[letter]=join(*(g for g in base if g.startswith(letter)))
    for i in range(4):
        base['b'+str(i)]=[j for j in base['F03'] if names[j].startswith(f'power_b{i}_a')]
    base['grad']=join('T01','T02','T03')
    base['tensor']=join('T04','T05','T06','T07')
    for target,groups in {
            'U01_Q':['U01','T06'], 'U01_moments':['U01','F06'],
            'U01_b0':['U01','b0'], 'U01_F03':['U01','F03'],
            'TF':['T','F'], 'full':['U','T','F'],
            'UT':['U','T'], 'UF':['U','F'],
            'U01_Q_moments':['U01','T06','F06'],
            'U01_b0_Q':['U01','b0','T06'],
            'U01_b0_moments':['U01','b0','F06'],
            'U01_b0_Q_moments':['U01','b0','T06','F06'],
            'U01_b0_Q_moments_U02':['U','b0','T06','F06']}.items():
        base[target]=join(*groups)
    main=['U01','U','grad','tensor','T','F01','F02','b0','b1','b2','b3','F03',
          'F06','F','U01_Q','U01_moments','U01_b0','U01_F03','TF','full']
    assert [len(base[g]) for g in main]==[1,2,3,13,16,4,8,8,8,8,8,32,2,48,3,3,9,33,64,66]
    assert base['full']==list(FULL) and len(set(names))==66
    groups={g:base[g] for g in dict.fromkeys(main+list(base))}
    remove={**{s:[j] for j,s in enumerate(names)},**{g:v for g,v in groups.items() if g!='full'}}
    sets={**groups,**{'minus_'+k:sorted(set(FULL)-set(v)) for k,v in remove.items()},
          **{'plus_'+names[j]:[0,j] for j in range(1,66)}}
    # Identical feature sets use the same fitted models and predictions.
    canonical={}
    aliases={k:canonical.setdefault(tuple(v),k) for k,v in sets.items()}
    return dict(names=names,groups=groups,main=main,remove=remove,sets=sets,aliases=aliases)


def design(data,ids,arm):
    return np.concatenate([data[k][list(ids)] for k in INPUTS[arm]]).T.copy()


def init(root):
    global ROOT, DATA, CAT
    ROOT=root
    CAT=json.loads((root/'catalog.json').read_text())
    DATA={k:np.load(root/(k+'.npy'),mmap_mode='r')
          for k in ('q0','q1','delta','vol','pos','splits')}
    warnings.filterwarnings('error',category=ConvergenceWarning)


def parts(data,p,f,a):
    ok,y=d.targets(data['pos'],a)
    train=ok & (data['splits'][p]!=f)
    test=ok & (data['splits'][p]==f)
    return train,test,y


def models():
    return (ExtraTreesClassifier(**TREES),LogisticRegression(**d.LOGIT))


def task(p,f,a,arm,keys,block):
    then=time.perf_counter()
    tr,te,y=parts(DATA,p,f,a)
    labels=[y[tr],d.shuffle(y[tr],DATA['vol'][tr],1000+100*p+10*f+a)]
    repeats=2 if block=='groups' else 1
    preds=np.empty((len(keys),2,repeats,int(te.sum())),dtype=bool)
    times=np.empty((len(keys),2,repeats,2))
    for j,k in enumerate(keys):
        x=design(DATA,CAT['sets'][k],arm)
        scaler=StandardScaler().fit(x[tr])
        xt=scaler.transform(x[tr])
        xv=scaler.transform(x[te])
        for r,lab in enumerate(labels[:repeats]):
            for m,model in enumerate(models()):
                tick=time.perf_counter()
                model.fit(xt,lab)
                fitted=time.perf_counter()
                preds[j,m,r]=model.predict(xv)
                times[j,m,r]=fitted-tick,time.perf_counter()-fitted
    key=filekey(p,f,a,arm,keys,block)
    temp=ROOT/'jobs'/(key+'.part.npz')
    np.savez_compressed(temp,keys=keys,p=p,f=f,a=a,arm=arm,block=block,
                        test=np.flatnonzero(te),train_n=int(tr.sum()),pred=preds,times=times)
    temp.replace(ROOT/'jobs'/(key+'.npz'))
    return key,time.perf_counter()-then


def filekey(p,f,a,arm,keys,block):
    return f'{block}_{p}_{f}_{a}_{arm}_{keys[0]}'


def schedule(cat,stage):
    for block,arm in {
            'groups':[('groups',arm) for arm in PRIMARY+AUX],
            'drop':[('drop',arm) for arm in PRIMARY],
            'add':[('add',arm) for arm in PRIMARY],
            'extra':[('drop',arm) for arm in AUX]+[('add',arm) for arm in AUX]}[stage]:
        keys=[k for k in dict.fromkeys(cat['aliases'].values())
              if (block=='groups' and k in cat['groups']) or
              (block=='drop' and k.startswith('minus_')) or
              (block=='add' and k.startswith('plus_'))]
        step={'groups':4,'drop':2,'add':10}[block]
        for j in range(0,len(keys),step):
            for p in range(2):
                for f in range(5):
                    for a in range(3):
                        yield p,f,a,arm,keys[j:j+step],block


def prepare(root,prior):
    old=json.loads((prior/'config.json').read_text())
    folds=Path('configs/folds_cv5.json')
    assert d.digest(folds)==old['folds_hash'] and d.digest(Path(d.__file__))==old['code_hash']
    data,schema,groups=d.read_data(Path(old['database']),folds)
    assert groups==old['groups'] and d.digest(Path(old['database'])/'features.sqlite')==old['database_hash']
    assert old['tree']==d.TREE and old['logistic']==d.LOGIT
    ct=catalog(schema)
    cfg=dict(previous=prior.as_posix(),input=old,source=d.digest(Path(__file__)),trees=TREES,
             logistic=d.LOGIT,arms=INPUTS,python=platform.python_version(),sklearn=sklearn.__version__,
             numpy=np.__version__,bootstrap=2000,bootstrap_seed=2026)
    if not root.exists():
        (root/'jobs').mkdir(parents=True)
        for k,v in data.items():
            np.testing.assert_array_equal(v,np.load(prior/(k+'.npy')))
            np.save(root/(k+'.npy'),v)
        for name,obj in [('config',cfg),('catalog',ct),('schema',schema)]:
            (root/(name+'.json')).write_text(json.dumps(obj,indent=2))
    else:
        for name,obj in [('config',cfg),('catalog',ct),('schema',schema)]:
            assert json.loads((root/(name+'.json')).read_text())==json.loads(json.dumps(obj))
        for k,v in data.items():
            np.testing.assert_array_equal(v,np.load(root/(k+'.npy')))
    return ct


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--prior',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=12)
    parser.add_argument('--stages',nargs='+',default=['groups','drop','add','extra'])
    args=parser.parse_args()
    ct=prepare(args.run,args.prior)
    jobs=[j for stage in args.stages for j in schedule(ct,stage)
          if not (args.run/'jobs'/(filekey(*j)+'.npz')).exists()]
    print(args.run,len(jobs),'shards',len(set(ct['aliases'].values())),'distinct sets',flush=True)
    started=time.perf_counter()
    with ProcessPoolExecutor(args.workers,initializer=init,initargs=(args.run,)) as pool:
        futures=[pool.submit(task,*j) for j in jobs]
        with (args.run/'progress.log').open('a') as log:
            for n,f in enumerate(as_completed(futures),1):
                key,t=f.result()
                line=f'{n}/{len(futures)} {key} {t:.2f}s elapsed={time.perf_counter()-started:.1f}s'
                print(line,file=log,flush=True)
                if n%250==0:print(line,flush=True)


if __name__=='__main__':
    main()
