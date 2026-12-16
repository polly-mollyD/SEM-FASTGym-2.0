"""Descriptive redundancy audit on recorded grids and matched one-step changes."""
import argparse
import csv
import json
from pathlib import Path
import sqlite3

import numpy as np
from scipy.stats import rankdata
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform


def corr(x,method):
    v=rankdata(x,axis=0) if method=='spearman' else x
    z=v-v.mean(axis=0)
    lengths=np.linalg.norm(z,axis=0)
    z=np.divide(z,lengths,out=np.full_like(z,np.nan),where=lengths>0)
    return np.clip(z.T@z,-1,1)


def tensor_checks(raw,names,eps):
    """Residuals use the stored float32 inputs promoted to float64."""
    x=dict(zip(names,raw.T))
    e=x['gradient_energy']
    qx=x['qx']
    qy=x['qy']
    cells=np.array([[x[f'power_b{b}_a{i}'] for i in range(8)] for b in range(4)])
    deriv={
        'trace_from_eigenvalues':(e,x['lambda_min']+x['lambda_max']),
        'trace_from_orthogonal_projections':(e,x['energy_a0']+x['energy_a4']),
        'coherence_from_Q':(x['coherence'],np.hypot(qx,qy)),
        'gap_from_Q':(x['lambda_max']-x['lambda_min'],(e+eps)*np.hypot(qx,qy)),
        'ratio_from_radial':(x['high_mid_ratio'],x['power_b3']/x['power_b2']),
        'angular_closure':(np.ones(len(raw)),sum(x[f'share_a{i}'] for i in range(8)))}
    for b in range(4):
        deriv[f'radial_b{b}_from_cells']=(x[f'power_b{b}'],cells[b].sum(0))
    for i,angle in enumerate(np.arange(8)*np.pi/8):
        projection=.5*(e+(e+eps)*(qx*np.cos(2*angle)+qy*np.sin(2*angle)))
        deriv[f'energy_a{i}_from_trace_Q']=(x[f'energy_a{i}'],projection)
        deriv[f'share_a{i}_from_cells']=(x[f'share_a{i}'],cells[:,i].sum(0)/cells.sum((0,1)))
    checks=[]
    for name,(target,pred) in deriv.items():
        err=abs(target-pred)
        rel_l2=np.linalg.norm(err)/np.linalg.norm(target)
        checks.append((name,len(err),err.max(),np.median(err),rel_l2))
        if not np.isfinite(rel_l2) or rel_l2>=1e-5:
            raise ValueError(f'Unexpected identity residual for {name}: {rel_l2}')
    return checks


def matrix_csv(path,names,m):
    with path.open('w',newline='') as f:
        out=csv.writer(f)
        out.writerow(['feature',*names])
        out.writerows([name,*r] for name,r in zip(names,m))


def run(root):
    cfg=json.loads((root/'config.json').read_text())
    out=root/'correlations'
    out.mkdir(exist_ok=True)
    names=json.loads((root/'catalog.json').read_text())['names']
    db=sqlite3.connect((Path(cfg['input']['database'])/'features.sqlite').resolve().as_uri()+'?mode=ro',uri=True)
    arr=db.execute('SELECT i.volume,f.* FROM features f JOIN frame_index i USING(frame_id) ORDER BY i.frame_id').fetchall()
    db.close()
    vol=np.array([int(r[0][4:]) for r in arr])
    raw=np.array([r[2:] for r in arr])
    paired=np.load(root/'vol.npy')
    starts=np.load(root/'q0.npy').T
    delta=np.load(root/'delta.npy').T
    np.testing.assert_array_equal(raw[np.load(root/'start_id.npy')-1],starts)
    eps=json.loads((root/'schema.json').read_text())['config']['epsilon']
    checks=tensor_checks(raw,names,eps)
    with (out/'identities.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['identity','frames','max_abs_error','median_abs_error','relative_l2'])
        w.writerows(checks)
    tri=np.triu_indices(66,1)
    archive={}
    rows=[]
    for label,x,v in [('all_raw',raw,vol),('matched_raw',starts,paired),('change',delta,paired)]:
        for method in ('pearson','spearman'):
            key=label+'_'+method
            pooled=corr(x,method)
            within=np.array([corr(x[v==i],method) for i in range(1,41)])
            mid=np.nanmedian(within,axis=0)
            archive[key]=within
            matrix_csv(out/(key+'_pooled.csv'),names,pooled)
            matrix_csv(out/(key+'_median.csv'),names,mid)
            q1,q3=np.nanquantile(within,[.25,.75],axis=0)
            strength=np.nanmedian(abs(within),axis=0)
            for i,j in zip(*tri):
                a=within[:,i,j]
                rows.append([label,method,names[i],names[j],pooled[i,j],mid[i,j],
                             strength[i,j],q1[i,j],q3[i,j],np.nanmedian(a[24:31]),
                             int(np.sum(np.isfinite(a))),int((abs(a)>=.9).sum()),
                             int((a>0).sum()),int((a<0).sum())])
    np.savez_compressed(out/'within_volume.npz',names=names,**archive)
    with (out/'pairs.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['scope','method','left','right','pooled','median','median_abs','q25','q75',
                    'median_25_31','valid_volumes','abs_ge_090','positive','negative'])
        w.writerows(rows)
    with (out/'within_volume.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['scope','volume','left','right','pearson','spearman'])
        for scope in ('all_raw','matched_raw','change'):
            for v,(p,s) in enumerate(zip(archive[scope+'_pearson'],archive[scope+'_spearman']),1):
                w.writerows([scope,f'vol_{v:02}',names[i],names[j],p[i,j],s[i,j]] for i,j in zip(*tri))
    # Clustering is descriptive and never defines a cross-validation input.
    rs=[abs(np.nanmedian(archive[key+'_spearman'],axis=0)) for key in ('matched_raw','change')]
    strength=np.minimum(*rs)
    dist=1-np.nan_to_num(strength)
    dist=(dist+dist.T)*.5
    np.fill_diagonal(dist,0)
    h=linkage(squareform(dist),method='complete',optimal_ordering=True)
    cl=fcluster(h,t=.1,criterion='distance')
    np.save(out/'linkage.npy',h)
    with (out/'clusters.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['cluster','size','min_abs_median_spearman_both','members'])
        for k in sorted(set(cl)):
            g=np.flatnonzero(cl==k)
            minimum=strength[np.ix_(g,g)].min()
            assert minimum>=.9-1e-10
            w.writerow([k,len(g),minimum,'|'.join(names[i] for i in g)])
    print('Identity checks',len(checks),'worst relative L2',max(row[-1] for row in checks))
    print('High correlation pairs, raw / changes / both',
          [int((m[tri]>=.9).sum()) for m in rs+[strength]],'clusters',len(set(cl)))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('run',type=Path)
    run(cli.parse_args().run)
