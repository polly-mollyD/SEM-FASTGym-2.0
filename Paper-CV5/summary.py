"""Audit paired runs before aggregating. One row per fold, volume and controller."""
from setup_paper import *
from collections import Counter
import statistics as st
import numpy as np

def audit(dest,i,seed):
    attempt=dest.parent
    train=attempt/'train'
    m=read(dest/'source.json')
    t=read(attempt/'tracker.json')
    require(t['status']=='Completed' and t['run_id']==m['run_id'] and (m['fold'],m['seed'])==(i,seed),'Wrong run')
    require(m['transitions']==TARGET and m['model_sha256']==sha(train/WEIGHTS),'Wrong weights')
    require(m['reserve_sha256']==sha(KIT/'reserve.py') and m['hybrids_sha256']==sha(KIT/'hybrids.py'),'Changed decision rules')
    require(m['protocol']==dict(split='val',seed=17,deterministic=True,starts_per_volume=64,max_steps=50,open_world_margin=2),'Wrong protocol')
    split=read(train/'split_info.json')
    require(split['train']==fold(i)['train'] and split['val']==fold(i)['val'] and not split['test'],'Split differs')
    sc=read(dest/'scenarios.json')
    require(len(sc)==len({(v,*s) for v,s in sc})==512 and Counter(v for v,s in sc)==Counter({v:64 for v in fold(i)['val']}),'Bad starts')
    data={}
    for mode in MODES:
        result=read(dest/f'{mode}.json')
        rows=result['episodes']
        require(sc==[[e['volume_id'],e['start_offset']] for e in rows],'Not paired')
        outcomes=Counter(r['outcome'] for r in rows)
        require(set(outcomes)<={'success','wrong_stop','left_area','truncated'} and
            abs(result['exact_success']-outcomes['success']/512)<1e-10,'Inconsistent outcomes')
        require(all(1<=r['acquisitions']<=50 and r['max_steps']==50 and
            r['success']==(r['outcome']=='success') and (not r['success'] or not any(r['final_offset'])) for r in rows),'Bad frame/STOP')
        data[mode]=rows
    for p,k,c,r in zip(read(dest/'combined_paths.json'),data['check'],data['combined'],data['reserve'],strict=True):
        expected=c if (p['probe'] or {}).get('forced',False) else k
        require(all(r[f]==expected[f] for f in ('outcome','final_offset','steps','acquisitions')),'Reserve differs from expected branch')
    return data

def stats(name,i,vid,es,base):
    n=len(es)
    c=Counter(e['outcome'] for e in es)
    frames=[e['acquisitions'] for e in es]
    return dict(mode=name,fold=i,volume=vid,episodes=n,success=c['success'],exact_pct=100*c['success']/n,
        ge90=10*c['success']>=9*n,wrong_stop=c['wrong_stop'],truncated=c['truncated'],left_area=c['left_area'],
        mean_acq=st.mean(frames),median_acq=st.median(frames),
        gained=sum(e['success'] and not b['success'] for e,b in zip(es,base)),
        lost=sum(b['success'] and not e['success'] for e,b in zip(es,base)),
        hit_but_missed=sum(e['min_distance']==0 and not e['success'] for e in es),
        missed_by_one=sum(e['min_distance']==1 for e in es),never_close=sum(e['min_distance']>1 for e in es))

def write(path,rows):
    with path.open('x',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)

def summarize(dest,groups):
    byfold=[];byvol=[]
    for i,d in sorted(groups.items()):
        for m in MODES:
            r=stats(m,i,'all',d[m],d['base'])
            byfold.append(r)
            print(f"fold {i} {m:8} {r['success']}/512  {r['exact_pct']:.2f}%  frames {r['mean_acq']:.2f}")
            for vid in fold(i)['val']:
                def select(k):return [e for e in d[k] if e['volume_id']==vid]
                byvol.append(stats(m,i,vid,select(m),select('base')))
    write(dest/'folds.csv',byfold);write(dest/'volumes.csv',byvol)
    if set(groups)!=set(FOLDS):
        print('Partial results only.');return
    rows={m:[e for i in FOLDS for e in groups[i][m]] for m in MODES}
    rates={m:np.array([r['exact_pct'] for r in byvol if r['mode']==m]).reshape(4,8) for m in MODES}
    idx=np.random.default_rng(17).integers(8,size=(20000,4,8))
    def ci(a):
        return np.quantile(a[np.arange(4)[None,:,None],idx].mean(axis=(1,2)),[.025,.975])
    overview=[];pairs=[]
    for m in MODES:
        r=stats(m,'1-4','all',rows[m],rows['base'])
        fs=rates[m].mean(axis=1)
        lo,hi=ci(rates[m])
        r.update(worst_fold_pct=fs.min(),folds_ge90=(fs>=90).sum(),all_folds_ge90=bool(fs.min()>=90),
                 worst_volume_pct=rates[m].min(),volumes_ge90=(rates[m]>=90).sum(),ci_low=lo,ci_high=hi)
        overview.append(r)
        print(f"{m:8} {r['success']}/2048  {r['exact_pct']:.2f}%  min fold {fs.min():.2f}%  >=90% {r['folds_ge90']}/4")
    for a,b in [('base','check'),('base','combined'),('base','reserve'),('check','reserve'),('combined','reserve')]:
        diff=rates[b]-rates[a];lo,hi=ci(diff)
        pairs.append(dict(reference=a,candidate=b,delta_pp=diff.mean(),ci_low_pp=lo,ci_high_pp=hi,
            won=sum(y['success'] and not x['success'] for x,y in zip(rows[a],rows[b])),
            lost=sum(x['success'] and not y['success'] for x,y in zip(rows[a],rows[b])),
            extra_frames=st.mean(y['acquisitions']-x['acquisitions'] for x,y in zip(rows[a],rows[b]))))
    write(dest/'overview.csv',overview);write(dest/'paired.csv',pairs)

def report(root,seed):
    sources={}; data={}
    for i in FOLDS:
        d=root/f'fold{i}'
        if not (d/'done.json').is_file(): continue
        source=read(d/'done.json')
        path=d/source['validation']
        require(source['model_sha256']==read(path/'source.json')['model_sha256'] and
                source['run_id']==read(path/'source.json')['run_id'],'Corrupt completion flag')
        sources[i]=source
        data[i]=audit(path,i,seed)
    if not data:
        print('No completed folds yet.');return
    require(len(set(x['run_id'] for x in sources.values()))==len(data),'Duplicate run')
    dest=root/('report_'+stamp());dest.mkdir()
    summarize(dest,data)
    save(dest/'sources.json',dict(seed=seed,folds=sources))
    print('Report:',dest.resolve(),flush=True)
