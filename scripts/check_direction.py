"""Independent check of the Experiment 2.1 pairs, input matrices and row-level reports."""
import argparse
import csv
import json
from pathlib import Path
import sqlite3

import numpy as np


def verify(root):
    cfg=json.loads((root/'config.json').read_text())
    db=sqlite3.connect((Path(cfg['database'])/'features.sqlite').resolve().as_uri()+'?mode=ro',uri=True)
    records=db.execute("""SELECT a.frame_id,b.frame_id,a.volume,a.iz,a.ix,a.iy
        FROM frame_index a JOIN frame_index b
        ON a.volume=b.volume AND b.iz=a.iz+1 AND b.ix=a.ix AND b.iy=a.iy
        ORDER BY a.frame_id""").fetchall()
    def load(name):
        return np.load(root/(name+'.npy'))
    starts,probes=load('start_id'),load('probe_id')
    positions=load('pos')
    volumes=load('vol')
    assert len(records)==len(set(starts))==22442
    np.testing.assert_array_equal(np.array([[i,j,int(v[4:]),z,x,y] for i,j,v,z,x,y in records]),
                                  np.column_stack((starts,probes,volumes,positions)))
    values=db.execute("SELECT * FROM features ORDER BY frame_id").fetchall()
    assert [r[0] for r in values]==list(range(1,25347))
    values=np.asarray(values)[:,1:]
    init,after=values[starts-1],values[probes-1]
    np.testing.assert_array_equal(load('q0').T,init)
    np.testing.assert_array_equal(load('q1').T,after)
    schema=list(db.execute("SELECT name,transform FROM schema_info ORDER BY ordinal"))
    db.close()
    changes=after-init
    for i,(_,transform) in enumerate(schema):
        if transform=='log_ratio':
            changes[:,i]=np.log((np.maximum(0,after[:,i])+1e-12)/(np.maximum(0,init[:,i])+1e-12))
    np.testing.assert_allclose(load('delta').T,changes,atol=1e-13)
    official=json.loads(Path('configs/folds_cv5.json').read_text())['folds']
    folds=load('splits')
    for i,f in enumerate(official):
        vals={f'vol_{v:02}' for v in volumes[folds[0]==i]}
        assert vals==set(f['val']) and not vals.intersection(f['train'])
    np.testing.assert_array_equal(folds[1],np.searchsorted([13,17,24,31,40],volumes))
    names=[r[0] for r in schema]+['all_66']
    key=lambda r:(r['protocol'],r['axis'],r['model'],r['feature'],r['arm'])
    with (root/'summary.csv').open() as fh:
        reported={key(r):r for r in csv.DictReader(fh)}
    assert len(reported)==3264
    stats={}
    jobs=list((root/'jobs').glob('*.npz'))
    assert len(jobs)==720
    for job in jobs:
        with np.load(job) as t:
            p,ax,f=(int(t[k]) for k in ['protocol','axis','fold'])
            idx=t['idx']
            assert np.all(folds[p,idx]==f) and np.all(positions[idx,ax]!=0)
            pred=t['pred']
            vl=volumes[idx]
            for v in set(vl):
                mask=vl==v
                correction=-positions[idx[mask],ax]
                rate=(pred[...,mask]==(correction>0)).mean(axis=-1)*100
                for u,j in enumerate(t['js']):
                    for a,arm in enumerate(t['arms']):
                        for m,model in enumerate(['ExtraTrees','Logistic']):
                            k=(['official','session'][p],'ZXY'[ax],model,names[j],arm)
                            by_vol=stats.setdefault(k,{})
                            assert v not in by_vol
                            by_vol[v]=rate[u,a,m]
    for k,rows in stats.items():
        assert len(rows)==40
        means=np.mean(list(rows.values()),axis=0)
        np.testing.assert_allclose(means,[float(reported[k][s]) for s in ('accuracy','shuffled')])
    for k,r in reported.items():
        one=reported[(*k[:-1],'single')]
        assert abs(float(r['gain'])-(float(r['accuracy'])-float(one['accuracy'])))<1e-8
        if k[3]=='no_image':
            ok=positions[:,'ZXY'.index(k[1])]!=0
            rates=[np.mean(positions[ok & (volumes==v),'ZXY'.index(k[1])]<0) for v in range(1,41)]
            assert abs(float(r['accuracy'])-np.mean(rates)*100)<1e-8
        for label in ('accuracy','gain'):
            assert float(r[label+'_lo'])-1e-8<=float(r[label])<=float(r[label+'_hi'])+1e-8
    print(f'Checked {len(records)} SQLite pairs, {len(jobs)} job archives, {len(reported)} rows.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    verify(parser.parse_args().run)
