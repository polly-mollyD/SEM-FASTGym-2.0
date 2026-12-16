"""Cross-protocol feature evidence and compact, machine-readable panel definitions."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from sem_research.feature_research.ablation_report import Results, attach
from sem_research.feature_research.ablation_scores import P,M,A,R,read_json,save,group_ids
from sem_research.feature_research.direction_controls import plan


def records(path):
    with path.open(newline='',encoding='utf-8') as f:
        yield from csv.DictReader(f)


def predictors(ct,metadata):
    names=ct['names']
    rows=[]
    for k,idx in ct['sets'].items():
        rows.append(dict(panel=k,canonical=ct['aliases'][k],size=len(idx),
                         scalars='|'.join(names[i] for i in idx),
                         groups='|'.join(dict.fromkeys(metadata[i]['group'] for i in idx)),
                         combined_width=3*len(idx),arm1_width=len(idx),absolute_width=2*len(idx)))
    return rows


def seed_stability(s):
    keys=plan(s.ct,'seed43')[0]
    ids=[s.keys.index(k) for k in keys]
    report=[]
    for p,a in np.ndindex(2,3):
        v=np.stack([s.acc[p,a,1,0,ids],s.controls['seed43'][p,a,1],s.controls['seed44'][p,a,1]])
        delta=v-v[:,keys.index('full'):keys.index('full')+1]
        rows=[dict(protocol=P[p],axis=A[a],panel=k,scalars=len(s.ct['groups'][k])) for k in keys]
        attach(rows,'seed_mean',v.mean(0),s.w)
        attach(rows,'vs_full',delta.mean(0),s.w,True)
        for i,row in enumerate(rows):
            for seed in range(3):
                row['accuracy_'+str(42+seed)]=v[seed,i].mean()
                row['delta_'+str(42+seed)]=delta[seed,i].mean()
            row['seed_sd_pp']=v[:,i].mean(1).std(ddof=1)
            row['positive_seeds']=int(sum(delta[:,i].mean(-1)>0))
            row['mean_25_31']=v[:,i,24:31].mean()
        report.extend(rows)
    return report


def add_by_volume(s):
    keys=plan(s.ct,'legacy')[0]
    names=s.ct['names'][1:]
    ids=[s.keys.index('plus_'+n) for n in names]
    controls=[keys.index('plus_'+n) for n in names]
    for ix,meta in s.standard():
        p,a,r,m=ix
        plus=s.controls['legacy'][p,a,r,controls] if m==0 else s.acc[ix][ids]
        u=s.u01[ix]
        for j,n in enumerate(names):
            for v in range(40):
                yield dict(**meta,feature=n,volume=f'vol_{v+1:02}',u01=u[v],together=plus[j,v],
                           add_gain=plus[j,v]-u[v])


def correlate(root):
    pairs={}
    for row in records(root/'correlations'/'pairs.csv'):
        if row['method']!='spearman' or row['scope']=='all_raw':
            continue
        for i,j in [('left','right'),('right','left')]:
            pairs.setdefault((row[i],row[j]),{})[row['scope']]=float(row['median'])
    out={}
    for (n,j),r in pairs.items():
        strength=min(abs(r['matched_raw']),abs(r['change']))
        if n not in out or strength>out[n][0]:
            out[n]=strength,j,r['matched_raw'],r['change']
    return out


def evidence(root,s):
    scores={(r['protocol'],r['model'],r['arm'],r['axis'],r['feature']):r
            for r in records(s.dest/'importance.csv') if r['kind']=='scalar'}
    extra={(r['protocol'],r['model'],r['arm'],r['axis'],r['feature']):r
           for r in records(s.dest/'add_to_U01.csv')}
    corr=correlate(root)
    schema=read_json(root/'schema.json')['scalars']
    output=[]
    for m,r,a in np.ndindex(2,4,3):
        for j,n in enumerate(s.ct['names']):
            strength,peer,raw,change=corr[n]
            data=dict(model=M[m],arm=R[r],axis=A[a],group=schema[j]['group'],feature=n,
                      peer=peer,spearman_raw=raw,spearman_change=change,strong_peer=int(strength>=.9))
            small=True
            drop_supported=True
            plus_supported=j!=0
            for p,pname in enumerate(P):
                key=(pname,M[m],R[r],A[a],n)
                row=scores[key]
                pr=pname+'_'
                for k in ['standalone','drop','drop_lo','drop_hi','drop_sim_lo','drop_sim_hi',
                          'drop_positive_folds','permutation','permutation_lo','permutation_hi',
                          'perm_repeat_sd','drop_v25_31']:
                    data[pr+k]=row[k]
                added=extra.get(key,{})
                for k in ['together','add_gain','add_gain_lo','add_gain_hi','add_gain_sim_lo','positive_folds']:
                    data[pr+k]=added.get(k,'')
                small &= max(abs(float(row['drop_lo'])),abs(float(row['drop_hi'])))<1.
                drop_supported &= float(row['drop_sim_lo'])>0
                plus_supported &= bool(added) and float(added['add_gain_sim_lo'])>0
            data['near_zero_both_ci_1pp']=int(small)
            data['drop_supported_both']=int(drop_supported)
            data['add_supported_both']='' if j==0 else int(plus_supported)
            data['review_redundancy']=int(small and strength>=.9)
            # A ranking aid, not a feature selection or deployment rule.
            data['standalone_session_minus_official']=float(data['session_standalone'])-float(data['official_standalone'])
            output.append(data)
    return output


def threshold_screen(s):
    """Evaluate the proposed 3 pp sensitivity rule without assigning deployment labels."""
    for ix,meta in s.standard():
        p,a,r,m=ix
        x=s.acc[ix]
        folds=group_ids(s.cfg,p)
        plus=s.ct['names'][1:]
        keys=plan(s.ct,'legacy')[0]
        if m==0:
            aug=s.controls['legacy'][p,a,r][[keys.index('plus_'+k) for k in plus]]
        else:
            aug=x[[s.keys.index('plus_'+k) for k in plus]]
        remove=list(s.ct['remove'])
        without=x[[s.keys.index('minus_'+k) for k in remove]]
        for contrast,labels,diff in [
                ('solo_vs_majority',s.ct['names'],s.prior[ix][:66,0]-s.null[ix]),
                ('plus_vs_U01_21',plus,aug-s.u01[ix]),
                ('full_vs_without',remove,s.full[ix]-without)]:
            rows=[dict(**meta,contrast=contrast,feature=k,
                       kind='scalar' if k in s.ct['names'] else 'group') for k in labels]
            attach(rows,'gain',diff,s.w,True)
            for i,row in enumerate(rows):
                by_fold=[diff[i,j].mean() for j in folds]
                row.update({f'fold_{j}':v for j,v in enumerate(by_fold)})
                row['positive_folds']=sum(v>0 for v in by_fold)
                row['pass_3pp_all5']=int(row['gain_lo']>=3 and min(by_fold)>0)
                row['pass_sim_3pp_all5']=int(row['gain_sim_lo']>=3 and min(by_fold)>0)
                yield row


def joint_sign(s,root):
    """Intersection of nonzero targets only, across all three independent classifiers."""
    vol,pos,splits=[np.load(root/(k+'.npy')) for k in ('vol','pos','splits')]
    keys=list(s.ct['groups'])
    ids=np.flatnonzero((pos!=0).all(1))
    # Load held-out decisions, align by shared matched start index.
    paths=sorted((root/'jobs').glob('groups_*_combined_*.npz'))
    pred=np.full((2,2,len(keys),3,len(vol)),-1,dtype=np.int8)
    for path in paths:
        with np.load(path) as data:
            p,a,f=[int(data[k]) for k in ('p','a','f')]
            pred_ix=data['test']
            assert np.all(splits[p,pred_ix]==f)
            for i,k in enumerate(data['keys']):
                pred[p,:,keys.index(k),a][:,pred_ix]=data['pred'][i,:,0]
    pred=pred[...,ids]
    assert pred.min()>=0 and len(paths)==300
    success=(pred==(pos[ids]<0).T).all(axis=-2)
    by_volume=np.stack([100.*success[...,vol[ids]==v].mean(-1) for v in range(1,41)],axis=-1)
    output=[]
    for p,m in np.ndindex(2,2):
        data=[dict(protocol=P[p],model=M[m],panel=k,n_all_nonzero=len(ids)) for k in keys]
        x=by_volume[p,m]
        attach(data,'joint_sign',x,s.w)
        attach(data,'vs_full',x-x[keys.index('full')],s.w,True)
        for i,row in enumerate(data):
            row['v25_31']=x[i,24:31].mean()
        output.extend(data)
    return output


def main(root):
    s=Results(root)
    schema=read_json(root/'schema.json')
    save(s.dest/'feature_sets.csv',predictors(s.ct,schema['scalars']))
    save(s.dest/'seed_stability.csv',seed_stability(s))
    save(s.dest/'feature_evidence.csv',evidence(root,s))
    save(s.dest/'threshold_screen.csv',threshold_screen(s))
    save(s.dest/'add_by_volume.csv',add_by_volume(s))
    save(s.dest/'joint_sign.csv',joint_sign(s,root))
    cols={k:[s.ct['names'][i] for i in s.ct['groups'][k]] for k in s.ct['groups']}
    (s.dest/'panels.json').write_text(json.dumps(dict(
        scope='Initial direction only. No deployment selection.',panels=cols,
        combined_layout=['q0','q1','delta'],schema=schema['config'],
        transformations={s['name']:s['transform'] for s in schema['scalars']}),indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    main(parser.parse_args().run)
