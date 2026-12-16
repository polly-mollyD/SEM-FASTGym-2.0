"""Aggregate matched episodes. Paired inference resamples volumes, never individual frames."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from pathlib import Path
import argparse, csv, gzip, time
import numpy as np
from .bank import load,dump,write,read,RUN
from .runner import starts,group,BASE,SCENARIOS
from .control import dist

FIELDS='initial d20 d50 exact steps acquisitions best20 best50 paid20 paid50 landed moves probe_frames returns synthetic'.split()
METRICS=FIELDS+['wrong_stop','truncated','left_area','uses_synth','invalid_triplet','invalid_observations','jitter_events','synthetic_observed','early_stop']
SAMPLES=['s0','s1','s2','check64','stress16','all']
AGG='three_seeds'
COSTS=['d20','d50','best20','best50','paid20','paid50','acquisitions','steps']
COMPARISONS=COSTS+['exact','left_area','truncated']
COLS='scenario sample protocol mode n'.split()
LEVELS=('official','session','setting')


def validate_record(r,h,invalid):
    start=tuple(int(r[k]) for k in ['z','x','y'])
    pos=np.frombuffer(bytes.fromhex(r['trajectory']),dtype='u1').astype('i2').reshape(-1,3)-16
    best=np.frombuffer(bytes.fromhex(r['best_trace']),dtype='u1').astype('i2').reshape(-1,3)-16
    n=len(pos)
    assert 0<n<=50 and len(best)==n==len(r['roles'])==int(r['steps'])
    assert tuple(pos[0])==start and tuple(pos[-1])==tuple(int(r['end_'+a]) for a in 'zxy')
    d=abs(pos).sum(1)
    b=abs(best).sum(1)
    assert d[0]==int(r['initial']) and d[-1]==int(r['d50']) and d[min(n,20)-1]==int(r['d20'])
    assert b[-1]==int(r['best50']) and b[min(n,20)-1]==int(r['best20'])
    assert all(int(r['paid'+str(q)])==(d[-1] if n<q else b[q-2]) for q in (20,50))
    assert int(r['exact'])==int(r['status']=='success') and int(r['landed'])==int(d[-1]==0)
    if r['status'] in ['success','wrong_stop']:assert int(r['exact'])==int(d[-1]==0)
    if r['status']=='truncated':assert n==50
    assert (abs(pos[-1]).max()>h+2)==(r['status']=='left_area')
    assert int(r['acquisitions'])==n-int(r['status']=='left_area')
    assert len(r['roles'])==n and r['roles'][0]=='0'
    s=np.max(abs(pos),axis=1)
    assert (s[:-1]<=h+2).all() and int(r['synthetic'])==int(((s>h)&(s<=h+2)).sum())
    bad=False
    if invalid and int(r['synthetic']) and r['scenario']=='clean' and r['mode'] not in BASE:
        for record in r['predictions'].split('|') if r['predictions'] else []:
            k=int(record.split(',')[0])
            if any(tuple(row) in invalid for row in pos[k-(2 if r['mode']=='plus' else 3):k]):
                bad=True
                break
    vals=[int(r[k]) for k in FIELDS]+[int(r['status']==s) for s in ('wrong_stop','truncated','left_area')]
    vals.extend([int(int(r['synthetic'])>0),int(bad),int(r.get('invalid_observations',0)),
                 int(r.get('jitter_events',0)),int(r.get('synthetic_observed',r['synthetic'])),
                 int(n<=20 and r['status'] in ('success','wrong_stop'))])
    return start,vals,d,b


def aggregate_volume(root,v):
    man=load(root/'manifest.json')
    ss=starts(man)[v]
    h=int(man['meta'][v-1]['grid_size'])//2
    invalid={tuple(a[:3]) for a in load(root/'bank'/f'vol_{v:02}.invalid.json')}
    summaries=[]
    curves=[]
    count=0
    for stage in ['clean','stress','extra']:
        batches=defaultdict(dict)
        with gzip.open(root/stage/f'{v}.csv.gz','rt') as f:
            for r in csv.DictReader(f):
                p=r['protocol']
                assert int(r['fold'])==(-1 if p=='common' else group(man,p,v))
                key=(r['scenario'],p,r['mode'],int(r['n']))
                start,vals,d,b=validate_record(r,h,invalid)
                assert start not in batches[key]
                batches[key][start]=(vals,d,b)
                count+=1
        assert len(batches)=={'clean':55,'stress':40,'extra':96}[stage]
        for (scenario,p,mode,n),items in batches.items():
            meta=dict(volume=v,scenario=scenario,protocol=p,mode=mode,n=n,
                      fold=-1 if p=='common' else group(man,p,v),session=group(man,'session',v),setting=group(man,'setting',v))
            sets=(SAMPLES if mode in BASE+['fixed'] else SAMPLES[:-1]) if stage=='clean' else ['stress16']
            assert set(items)==set().union(*(ss[k] for k in sets))
            def row(sample,points):
                stats=np.array([items[q][0] for q in points],dtype='f8').mean(0)
                return dict(**meta,sample=sample,starts=len(points),**dict(zip(METRICS,stats)))
            for sample in sets:
                summaries.append(row(sample,ss[sample]))
            if stage=='clean':
                three=ss['s0']+ss['s1']+ss['s2']
                summaries.append(row(AGG,three))
                for label,test in [('near',lambda a:a<=2),('far',lambda a:a>2),('face',lambda a:a==h),('interior',lambda a:a<h)]:
                    pt=[q for q in three if test(max(map(abs,q)))]
                    if pt:summaries.append(row(label,pt))
                if p!='setting':
                    a=np.zeros((2,50))
                    for pt in three:
                        for i,c in enumerate(items[pt][1:]):
                            a[i,:len(c)]+=c
                            a[i,len(c):]+=c[-1]
                    for i,k in enumerate(['physical','recommended']):
                        curves.append(dict(**meta,metric=k,**{f't{j+1}':x/len(three) for j,x in enumerate(a[i])}))
    return summaries,curves,count


def weights(n):
    return np.random.default_rng(2026).multinomial(n,np.full(n,1/n),size=2000)/n


def ci(z,w):
    draws=w@z
    lo,hi=np.quantile(draws,[.025,.975],axis=0)
    return z.mean(0),lo,hi


def addci(row,names,z,w):
    for k,m,l,u in zip(names,*ci(z,w)):
        row[k]=m
        row[k+'_lo']=l
        row[k+'_hi']=u


def report(root):
    tab=root/'tables'
    source=read(tab/'by_volume.csv')
    man=load(root/'manifest.json')
    data=defaultdict(dict)
    for r in source:
        key=tuple(r[k] for k in COLS)
        data[key][int(r['volume'])]=np.array([float(r[k]) for k in METRICS])
    assert all(len(q)==40 for keys,q in data.items() if keys[1] not in ('near','far','face','interior'))
    assert all(len(q)==40 for keys,q in data.items() if keys[1]==AGG)
    subgroups={'overall':list(range(1,41)),**{f'session_{g[0]}_{g[-1]}':g for g in man['folds']['session']}}
    for p in LEVELS:
        for i,g in enumerate(man['folds'][p]):subgroups[f'{p}_fold_{i}']=g
    allw={n:weights(n) for n in range(1,41)}
    rows=[]
    diffs=[]
    collect=defaultdict(list)
    for keys,obs in sorted(data.items()):
        s,sample,p,mode,n=keys
        scopes=['overall']
        if sample in [AGG,'stress16','all']:
            scopes+=list(subgroups)[1:6]
            if sample==AGG and p!='common':
                scopes.extend([k for k in subgroups if k.startswith(p+'_fold_')])
        for scope in scopes:
            ids=[v for v in subgroups[scope] if v in obs]
            if not ids:continue
            y=np.stack([obs[v] for v in ids])
            w=allw[len(ids)]
            meta=dict(zip(COLS,keys),scope=scope,volumes=len(ids))
            row=dict(meta)
            addci(row,METRICS,y,w)
            rows.append(row)
            if mode=='ctf':continue
            refs=[('ctf','common','ctf','0')]
            if mode=='fixed':
                if n!='66':refs.append(('fixed66',p,'fixed','66'))
                if s=='clean' and p!='setting' and sample!= 'all':
                    refs.append(('shuffle',p,'shuffle',n))
            if mode in ('tuned','plus','warm','probe'):refs.append(('fixed',p,'fixed',n))
            if mode in ('tuned','plus','warm','probe') and n!='66':
                refs.append((mode+'66',p,mode,'66'))
            if mode=='ctf' or mode=='stay':continue
            for label,pr,mr,nr in refs:
                ref=data[s,sample,pr,mr,nr]
                b=np.stack([ref[v] for v in ids])
                d=dict(meta,reference=label)
                gains=[]
                for name in COMPARISONS:
                    j=METRICS.index(name)
                    gain=(y[:,j]-b[:,j])*100 if name=='exact' else (b[:,j]-y[:,j])*(1 if name in COSTS else 100)
                    gains.append(gain)
                gain=np.array(gains).T
                addci(d,COMPARISONS,gain,w)
                for k in ['d20','d50']:
                    g=gain[:,COMPARISONS.index(k)]
                    base=b[:,METRICS.index(k)]
                    d[k+'_wins']=int(sum(g>0))
                    d[k+'_ties']=int(sum(g==0))
                    d[k+'_ref']=float(base.mean())
                    den=w@base
                    rel=(w@g)*100/np.where(den>0,den,1)
                    d[k+'_rel']=100*g.mean()/base.mean() if base.mean()>0 else ''
                    d[k+'_rel_lo'],d[k+'_rel_hi']=np.quantile(rel,[.025,.975]) if (den>0).all() else ('','')
                    d[k+'_sim_lo']=d[k+'_sim_hi']=''
                diffs.append(d)
                if label=='ctf' and int(n)>0:
                    collect[s,sample,p,mode,scope].append((d,gain[:,:2],w))
    for block in collect.values():
        assert len(block)==4
        for j,k in enumerate(['d20','d50']):
            mat=np.stack([a[:,j] for _,a,_ in block],axis=1)
            width=np.quantile(np.max(abs(block[0][2]@mat-mat.mean(0)),axis=1),.95)
            for d,_,_ in block:d[k+'_sim_lo'],d[k+'_sim_hi']=d[k]-width,d[k]+width
    write(tab/'summary.csv',rows)
    write(tab/'paired.csv',diffs)
    index={(r['scenario'],r['sample'],r['protocol'],r['mode'],r['n'],r['scope']):r for r in rows}
    degradation=[]
    for keys,a in index.items():
        s,sample,p,m,n,scope=keys
        if s=='clean':continue
        vs=data['clean',sample,p,m,n]
        ids=subgroups[scope]
        z=np.stack([data[keys[:-1]][v]-vs[v] for v in ids])
        result=dict(zip(COLS,keys),scope=scope)
        addci(result,METRICS,z,allw[len(ids)])
        degradation.append(result)
    write(tab/'stress_minus_clean.csv',degradation)
    raw=read(tab/'curves_volume.csv')
    curves=defaultdict(list)
    for r in raw:
        k=(r['protocol'],r['mode'],r['n'],r['metric'])
        curves[k].append([float(r['t'+str(i)]) for i in range(1,51)])
    totals=[]
    for (p,m,n,metric),values in curves.items():
        assert len(values)==40
        avg,lo,hi=ci(np.array(values),allw[40])
        for a,b,c,i in zip(avg,lo,hi,range(1,51)):
            totals.append(dict(protocol=p,mode=m,n=n,metric=metric,budget=i,mean=a,lo=b,hi=c))
    write(tab/'curves.csv',totals)
    print('Summary',len(rows),'paired contrasts',len(diffs),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=RUN)
    parser.add_argument('--workers',type=int,default=6)
    parser.add_argument('--report-only',action='store_true')
    a=parser.parse_args()
    root=a.run
    if not a.report_only:
        rows=[]; curves=[]; count=0
        with ProcessPoolExecutor(a.workers) as pool:
            for z,c,n in pool.map(aggregate_volume,repeat(root),range(1,41)):
                rows.extend(z)
                curves.extend(c)
                count+=n
        write(root/'tables'/'by_volume.csv',rows)
        write(root/'tables'/'curves_volume.csv',curves)
        dump(root/'audit_counts.json',dict(trajectory_records=count,volume_rows=len(rows)))
        print('Trajectory checks',count,flush=True)
    report(root)


if __name__=='__main__':main()
