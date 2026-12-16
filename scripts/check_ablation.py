"""Independent post-run checks on held-out predictions, provenance and exports."""
import argparse
import csv
from hashlib import sha256
from pathlib import Path
import json
import sqlite3

import numpy as np


def read(path):
    with path.open(newline='',encoding='utf-8') as f:
        yield from csv.DictReader(f)


def verify(root):
    cfg=json.loads((root/'config.json').read_text())
    ct=json.loads((root/'catalog.json').read_text())
    tab=root/'tables'
    dbpath=Path(cfg['input']['database'])/'features.sqlite'
    assert sha256(dbpath.read_bytes()).hexdigest()==cfg['input']['database_hash']
    db=sqlite3.connect(dbpath.resolve().as_uri()+'?mode=ro',uri=True)
    data=db.execute('''SELECT i.frame_id,j.frame_id,i.volume,i.iz,i.ix,i.iy
            FROM frame_index i INNER JOIN frame_index j
            ON i.volume=j.volume AND i.iz+1=j.iz AND i.ix=j.ix AND i.iy=j.iy
            ORDER BY i.frame_id''').fetchall()
    db.close()
    assert len(data)==22442
    vol=np.array([int(r[2][4:]) for r in data])
    pos=np.array([r[3:] for r in data])
    for key,ref in [('start_id',[r[0] for r in data]),('probe_id',[r[1] for r in data]),
                    ('vol',vol),('pos',pos)]:
        np.testing.assert_array_equal(np.load(root/(key+'.npy')),ref)
    panels=list(ct['sets'])
    groups=list(ct['groups'])
    assert len(groups)==37 and len(panels)==204
    assert len(set(tuple(ids) for ids in ct['sets'].values()))==189
    for target,indices in ct['remove'].items():
        assert sorted(ct['sets']['minus_'+target]+indices)==list(range(66))
    for k,j in ct['aliases'].items():
        assert ct['sets'][k]==ct['sets'][j]
    names=ct['names']
    for i,name in enumerate(names[1:],1):
        assert ct['sets']['plus_'+name]==[0,i]
    # Direct sums across each held-out subset. Evaluate independently of report code.
    protocols=['official','session']
    axes='ZXY'
    models=['ExtraTrees','Logistic']
    arms=['single','combined','change','absolute']
    key=lambda r:(r['protocol'],r['axis'],r['model'],r['arm'])
    counts=np.load(tab/'counts.npz')
    hits=counts['hits'][...,0]
    totals=counts['totals'][:,:,0]
    assert list(counts['panels'])==panels
    correct=100.*hits/totals[None,:,None,None,None,:]
    alias_indices=[panels.index(ct['aliases'][s]) for s in panels]
    np.testing.assert_array_equal(hits,hits[:,:,:,:,alias_indices,:])
    for a in range(3):
        np.testing.assert_array_equal(totals[a],np.bincount(vol[pos[:,a]!=0])[1:])
    splits=np.load(root/'splits.npy')
    files=list((root/'jobs').glob('*.npz'))
    assert len(files)==7320
    # Deterministic audit of every primary test start across both models.
    seen=set()
    files=[f for f in files if '_combined_' in f.name or '_single_' in f.name]
    for path in files:
        with np.load(path) as s:
            p,f,a=(int(s[c]) for c in ('p','f','a'))
            r=arms.index(str(s['arm']))
            te=s['test']
            keys=list(s['keys'])
            predicted=s['pred'][:,:,0]
            tests=cfg['input']['groups'][p][f]
            np.testing.assert_array_equal(te,np.flatnonzero(np.isin(vol,tests)&(pos[:,a]!=0)))
            assert np.all(splits[p,te]==f)
            ids=[panels.index(k) for k in keys]
            for k in keys:
                seen.add((p,f,a,r,k))
            for v in tests:
                mask=vol[te]==v
                tally=(predicted[:,:,mask]==(pos[te[mask],a]<0)).sum(-1)
                if not np.array_equal(tally,hits[p,a,r,:,ids,v-1]):
                    raise ValueError(f'Bad tally for {path.name}, volume {v}')
    assert len(seen)==2*5*3*2*189
    print(len(seen),'primary panel/fold/axis cells verified')
    group_rows=list(read(tab/'groups.csv'))
    assert len(group_rows)==37*48
    for row in group_rows:
        p,a,r,m=protocols.index(row['protocol']),axes.index(row['axis']),arms.index(row['arm']),models.index(row['model'])
        x=correct[p,a,r,m,panels.index(row['panel'])]
        assert abs(float(row['accuracy'])-x.mean())<1.e-9
        assert abs(float(row['v25_31'])-x[24:31].mean())<1.e-9
        assert abs(float(row['vs_full'])-x.mean()+correct[p,a,r,m,panels.index('full')].mean())<1.e-9
    importance=list(read(tab/'importance.csv'))
    assert len(importance)==102*48
    diag=np.load(tab/'diagnostics.npz')
    perm=diag['permuted']
    for row in importance:
        p,a,r,m=protocols.index(row['protocol']),axes.index(row['axis']),arms.index(row['arm']),models.index(row['model'])
        x=correct[p,a,r,m]
        full=x[panels.index('full')]
        removed=x[panels.index('minus_'+row['feature'])]
        permuted=perm[p,a,r,m,list(ct['remove']).index(row['feature'])]
        assert abs(float(row['drop'])-(full-removed).mean())<1.e-9
        assert abs(float(row['permutation'])-(full-100.*permuted/totals[a]).mean())<1.e-9
    for file in ['groups','importance','add_to_U01','shapley_UTF','axis_macro','seed_stability','joint_sign']:
        for row in read(tab/(file+'.csv')):
            for k in row:
                if k.endswith('_lo'):
                    stem=k[:-3]
                    mid=stem.removesuffix('_sim')
                    assert float(row[k])<=float(row[mid])+1.e-8 and float(row[stem+'_hi'])>=float(row[mid])-1.e-8
    for row in read(tab/'shapley_by_volume.csv'):
        assert abs(sum(float(row[k]) for k in 'UTF')-float(row['full'])+float(row['majority']))<1e-8
    add={(key(row),row['feature']):row for row in read(tab/'add_to_U01.csv')}
    assert len(add)==65*48
    lookup={}
    for row in read(tab/'add_by_volume.csv'):
        lookup.setdefault((key(row),row['feature']),[]).append(float(row['together'])-float(row['u01']))
    assert all(len(v)==40 and abs(np.mean(v)-float(add[k]['add_gain']))<1.e-9 for k,v in lookup.items())
    drop={(key(row),row['feature']):row for row in importance}
    prior_values=counts['prior']
    screen=list(read(tab/'threshold_screen.csv'))
    assert len(screen)==48*(66+65+102)
    for row in screen:
        ix=(key(row),row['feature'])
        if row['contrast']=='full_vs_without':
            assert abs(float(row['gain'])-float(drop[ix]['drop']))<1.e-9
        elif row['contrast']=='plus_vs_U01_21':
            assert abs(float(row['gain'])-float(add[ix]['add_gain']))<1.e-9
        else:
            p,a,r,m=protocols.index(row['protocol']),axes.index(row['axis']),arms.index(row['arm']),models.index(row['model'])
            ref=prior_values[p,a,r,m]
            assert abs((ref[names.index(row['feature']),0]-ref[67,0]).mean()-float(row['gain']))<1.e-9
        wins=sum(float(row['fold_'+str(i)])>0 for i in range(5))
        assert int(row['positive_folds'])==wins
        for prefix in ('','sim_'):
            assert int(row['pass_'+prefix+'3pp_all5'])==int(wins==5 and float(row['gain_'+prefix+'lo'])>=3)
    # Reconstruct the inner selection rule directly from the exported inner scores.
    inner={}
    for row in read(root/'selection'/'inner_scores.csv'):
        inner.setdefault((row['protocol'],row['model'],row['outer']),{})[row['panel']]=np.array([float(row[a]) for a in axes])
    count=0
    for row in read(root/'selection'/'choices.csv'):
        rows=inner[(row['protocol'],row['model'],row['outer'])]
        n=float(row['margin'])
        candidates=[(len(ct['groups'][k]),-min(v-rows['full']),-v.mean(),k) for k,v in rows.items()
                    if np.all(v>=rows['full']-n)]
        assert row['panel']==min(candidates)[-1]
        ids=np.array(list(map(int,row['held_out'].split('|'))))-1
        x=correct[protocols.index(row['protocol']),:,1,models.index(row['model']),panels.index(row['panel'])]
        np.testing.assert_allclose(x[:,ids].mean(-1),[float(row[a]) for a in ['outer_Z','outer_X','outer_Y']])
        count+=1
    assert count==60
    assert len(list(read(root/'correlations'/'pairs.csv')))==6*2145
    print('Matched inputs, all panel contrasts, permutations, intervals, Shapley and nested choices verified.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    verify(parser.parse_args().run)
