"""Common starts, paired evaluation, train-only handover choice and trajectory export."""
import argparse, csv, gzip, time, itertools
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
from .bank import RUN, PANELS, load, dump, write, read, sha
from .fit import Trees,tag
from .control import Trial,Clean,lookup,dist,ZERO

SCENARIOS=['clean','noise1','noise2','jitter','noise2_jitter']
BASE=['stay','ascent','ctf']
OPTIONS=list(itertools.product((1,2,3,4),(2,3,4)))
SETS={'s0':(0,32),'s1':(1,32),'s2':(2,32),'check64':(0,64),'stress16':(0,16),'inner16':(77,16)}
KINDS=['start','positive','negative','search','correction','handover','return']


def starts(man):
    grids={v:list(itertools.product(range(-h,h+1),repeat=3)) for v,h in enumerate(
        (int(r['grid_size'])//2 for r in man['meta']),1)}
    samples={v:{'all':points} for v,points in grids.items()}
    for key,(seed,n) in SETS.items():
        rng=np.random.default_rng(seed)
        for v,points in grids.items():
            samples[v][key]=[points[i] for i in sorted(rng.choice(len(points),size=n,replace=False))]
    return samples


def group(man,p,v):
    return next(i for i,vols in enumerate(man['folds'][p]) if v in vols)


def model(root,man,p,v,n,k='main',outer=None):
    f=group(man,p,v)
    fg=(f,) if outer is None else tuple(sorted([f,outer]))
    key=tag((p,fg,k,n,None))
    tr=Trees(root/'models'/(key+'.npz'))
    expected=sorted(i for j in fg for i in man['folds'][p][j])
    assert list(tr.excluded)==expected and v not in tr.training
    assert set(tr.training)==set(range(1,41))-set(expected)
    assert list(tr.ids)==man['panels'][PANELS[n]]
    return tr


def write_traces(path,rows):
    first=next(rows)
    tmp=path.with_suffix('.part')
    with gzip.open(tmp,'wt',compresslevel=3,newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(first))
        writer.writeheader()
        writer.writerow(first)
        writer.writerows(rows)
    tmp.replace(path)


def trace(r,v,p,fold,mode,n,scenario,cap=0,threshold=0):
    data=dict(volume=v,protocol=p,fold=fold,scenario=scenario,mode=mode,n=n,cap=cap,threshold=threshold)
    data.update(r.row())
    # One hex byte per signed lattice coordinate, offset by 16, followed by one role byte.
    data['trajectory']=bytes(q+16 for pos in r.track for q in pos).hex()
    data['roles']=''.join(str(KINDS.index(k)) for k in r.kinds)
    data['best_trace']=bytes(q+16 for pos in r.best for q in pos).hex()
    data['predictions']='|'.join(f'{a},'+','.join(f'{s:.6g}' for s in c) for a,_,c in r.events)
    return data


def compile_inputs(x,tr,sparse,plus=False):
    if sparse is None:return lookup(x,tr,plus)
    from .margin import Lazy
    return Lazy(sparse,tr,plus)


def run_inner(root,v,x,man,samples,sparse=None):
    env=Clean(x)
    rows=[]
    for p in ['official','session']:
        inner=group(man,p,v)
        for outer in range(5):
            if inner==outer:continue
            for n,panel in enumerate(PANELS):
                tr=model(root,man,p,v,n,'inner',outer)
                env.pred=compile_inputs(x,tr,sparse)
                for cap,threshold in OPTIONS:
                    trials=[Trial(env,start).run('fixed',cap,threshold) for start in samples['inner16']]
                    rows.append(dict(protocol=p,outer=outer,inner=inner,volume=v,n=len(tr.ids),cap=cap,threshold=threshold,
                                     d50=sum(dist(r.track[-1]) for r in trials)/len(trials),
                                     steps=sum(r.calls for r in trials)/len(trials)))
    write(root/'inner'/f'{v}.csv',rows)


def choose(root,man):
    full=[r for v in range(1,41) for r in read(root/'inner'/f'{v}.csv')]
    assert len(full)==40*2*4*4*12
    write(root/'tables'/'inner_validation.csv',full)
    index={}
    for r in full:
        key=(r['protocol'],int(r['outer']),int(r['n']),int(r['cap']),int(r['threshold']))
        index.setdefault(key,[]).append(r)
    rows=[]
    for (p,f,n,c,t),batch in index.items():
        train=set(range(1,41))-set(man['folds'][p][f])
        assert len(batch)==len(train) and {int(r['volume']) for r in batch}==train
        rows.append(dict(protocol=p,outer=f,n=n,cap=c,threshold=t,
                         d50=np.mean([float(r['d50']) for r in batch]),steps=np.mean([float(r['steps']) for r in batch])))
    selected=[]
    for p,f,n in itertools.product(['official','session'],range(5),[8,9,11,66]):
        subset=[r for r in rows if (r['protocol'],r['outer'],r['n'])==(p,f,n)]
        assert len(subset)==12
        selected.append(min(subset,key=lambda r:(r['d50'],r['steps'],r['cap'],r['threshold'])))
    write(root/'tables'/'inner_grid.csv',rows)
    write(root/'tables'/'choices.csv',selected)


def clean_rows(root,v,x,man,samples,sparse=None):
    env=Clean(x)
    points=samples['all']
    extra=sorted(set().union(*(samples[k] for k in ['s0','s1','s2','check64','stress16'])))
    choices={(r['protocol'],int(r['outer']),int(r['n'])):(int(r['cap']),int(r['threshold']))
             for r in read(root/'tables'/'choices.csv')}
    for mode in BASE:
        for start in points:
            yield trace(Trial(env,start).run(mode),v,'common',-1,mode,0,'clean')
    for p in ['official','session','setting']:
        f=group(man,p,v)
        for j,panel in enumerate(PANELS):
            n=len(man['panels'][panel])
            for variant in (['main'] if p=='setting' else ['main','plus','shuffle']):
                tr=model(root,man,p,v,j,variant)
                env.pred=compile_inputs(x,tr,sparse,variant=='plus')
                modes=([('fixed',3,3)] if variant=='main' else [(variant,3,3)])
                if variant=='main' and p!='setting':
                    modes.extend([('warm',3,3),('tuned',*choices[p,f,n]),('probe',8,1)])
                for mode,cap,threshold in modes:
                    for start in (points if mode=='fixed' else extra):
                        r=Trial(env,start).run(mode,cap,threshold)
                        yield trace(r,v,p,f,mode,n,'clean',cap,threshold)


def process(root,v,stage):
    man=load(root/'manifest.json')
    samples=starts(man)[v]
    bank=root/'bank'/f'vol_{v:02}.npy'
    if not bank.exists():
        for _ in range(120):
            time.sleep(5)
            if bank.exists():break
    x=np.load(bank)
    sparse=None
    if 'input_schema' in man:
        from .margin import Sparse
        sparse=Sparse(x,root,v)
    if stage=='inner':
        run_inner(root,v,x,man,samples,sparse)
    elif stage=='clean':
        write_traces(root/'clean'/f'{v}.csv.gz',clean_rows(root,v,x,man,samples,sparse))
    else:
        from .stress import stress_rows
        write_traces(root/stage/f'{v}.csv.gz',stress_rows(root,v,x,man,samples,stage=='extra',sparse))
    if sparse is not None:sparse.save(stage)
    return v


def execute(root,stage,workers):
    man=load(root/'manifest.json')
    (root/'tables').mkdir(exist_ok=True)
    (root/stage).mkdir(exist_ok=True)
    order=sorted(range(1,41),key=lambda v:(not (root/'bank'/f'vol_{v:02}.npy').exists(),-int(man['meta'][v-1]['grid_size'])))
    ext='.csv' if stage=='inner' else '.csv.gz'
    work=[v for v in order if not (root/stage/(str(v)+ext)).exists()]
    now=time.perf_counter()
    with ProcessPoolExecutor(workers) as pool:
        futures=[pool.submit(process,root,v,stage) for v in work]
        with (root/(stage+'.log')).open('a') as log:
            for n,f in enumerate(as_completed(futures),1):
                line=f'{n}/{len(futures)} {stage} {f.result()} {time.perf_counter()-now:.1f}s'
                print(line,file=log,flush=True)
                if n%8==0:print(line,flush=True)
    if stage=='inner':
        choose(root,man)
        write(root/'tables'/'starts.csv',(dict(volume=v,sample=k,z=z,x=x,y=y) for v,ss in starts(man).items()
                                           for k,points in ss.items() for z,x,y in points))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=RUN)
    parser.add_argument('--workers',type=int,default=10)
    parser.add_argument('--stages',nargs='+',default=['inner','clean','stress','extra'])
    a=parser.parse_args()
    for stage in a.stages:
        assert stage in ('inner','clean','stress','extra')
        execute(a.run,stage,a.workers)


if __name__=='__main__':main()
