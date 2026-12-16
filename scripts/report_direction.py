"""Pool matched out-of-fold decisions by volume and report paired bootstrap intervals."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from sem_research.feature_research import direction as exp


def write_csv(path, rows):
    with path.open('w', encoding='utf-8', newline='') as f:
        table=csv.DictWriter(f, fieldnames=rows[0].keys())
        table.writeheader()
        table.writerows(rows)


def aggregate(root):
    cfg=json.loads((root/'config.json').read_text())
    if exp.digest(Path(exp.__file__)) != cfg['code_hash']:
        raise ValueError('Run differs from analysis source')
    meta=json.loads((root/'schema.json').read_text())['scalars']
    meta.extend([dict(group='Reference',name='all_66'),dict(group='Reference',name='no_image')])
    vol,pos,splits=[np.load(root/(k+'.npy')) for k in ('vol','pos','splits')]
    # Protocol, axis, model, input, representation, label control, volume, confusion counts.
    counts=np.full((2,3,2,68,4,2,40,4),-1,dtype=np.int32)
    for path in sorted((root/'jobs').glob('*.npz')):
        with np.load(path) as data:
            p,a,f=map(int,[data['protocol'],data['axis'],data['fold']])
            js,idx,pr=data['js'],data['idx'],data['pred']
            arms=[exp.ARMS.index(name) for name in data['arms']]
            ok,y=exp.targets(pos,a)
            assert np.array_equal(idx,np.flatnonzero(ok & (splits[p]==f)))
            majority=bool(np.mean(y[ok & (splits[p]!=f)])>.5)
            assert majority==bool(data['majority']) and pr.dtype==bool
            for v in cfg['groups'][p][f]:
                take=vol[idx]==v
                actual=y[idx[take]]
                guess=pr[...,take]
                tp=(guess & actual).sum(axis=-1)
                fp=(guess & ~actual).sum(axis=-1)
                block=np.stack([tp,fp,actual.sum()-tp,(~actual).sum()-fp],axis=-1)
                for k,arm in enumerate(arms):
                    assert (counts[p,a,:,js,arm,:,v-1,:]==-1).all()
                    counts[p,a,:,js,arm,:,v-1,:]=block[:,k]
                    counts[p,a,:,67,arm,:,v-1,:]=[actual.sum()*majority,(~actual).sum()*majority,
                                                  actual.sum()*(not majority),(~actual).sum()*(not majority)]
    if (counts<0).any():
        raise ValueError('Some out-of-fold predictions missing')
    np.save(root/'confusion.npy',counts)
    tp,fp,fn,tn=np.moveaxis(counts,-1,0)
    n=tp+fp+fn+tn
    assert (n==n[:,:,0:1,0:1,0:1,0:1,:]).all()
    assert (n[0,:,0,0,0,0,:].sum(-1)==np.count_nonzero(pos,axis=0)).all()
    acc=100*(tp+tn)/n
    balanced=50*(tp/(tp+fn)+tn/(tn+fp))
    assert np.allclose(balanced[:,:,:,67],50)
    # One common resampling matrix preserves the pairing across every condition.
    rng=np.random.default_rng(cfg['bootstrap_seed'])
    w=rng.multinomial(40,np.full(40,1/40),size=cfg['bootstrap'])/40
    def interval(x):
        return np.quantile(w@x,[.025,.975])
    rows,details,folds=[],[],[]
    for p,a,m,j,r in np.ndindex(2,3,2,len(meta),4):
        base=dict(protocol=exp.PROTOCOLS[p],axis=exp.AXES[a],model=exp.MODELS[m],
                  group=meta[j]['group'],feature=meta[j]['name'],arm=exp.ARMS[r])
        block=acc[p,a,m,j,r]
        x=block[0]
        single=acc[p,a,m,j,0,0]
        null=acc[p,a,m,67,r,0]
        u01=acc[p,a,m,0,r,0]
        bal=balanced[p,a,m,j,r,0]
        row=dict(**base,starts=int(n[p,a,m,j,r,0].sum()),volumes=len(x),
                 shuffled=block[1].mean(),session_25_31=x[24:31].mean())
        for label,vec in [('accuracy',x),('gain',x-single),('vs_no_image',x-null),
                          ('vs_u01',x-u01),('balanced',bal),
                          ('balanced_gain',bal-balanced[p,a,m,j,0,0])]:
            lo,hi=interval(vec)
            row.update({label:vec.mean(),label+'_lo':lo,label+'_hi':hi})
        rows.append(row)
        for f,group in enumerate(cfg['groups'][p]):
            ids=np.array(group)-1
            folds.append(dict(**base,fold=f,volumes=len(ids),accuracy=x[ids].mean(),
                              gain=(x-single)[ids].mean(),balanced=bal[ids].mean(),
                              shuffled=block[1,ids].mean(),vs_no_image=(x-null)[ids].mean()))
            for i in ids:
                t,b,c,d=counts[p,a,m,j,r,0,i]
                details.append(dict(**base,fold=f,volume=f'vol_{i+1:02}',n=t+b+c+d,
                                    tp=t,fp=b,fn=c,tn=d,accuracy=x[i],gain=x[i]-single[i],
                                    balanced=bal[i],shuffled=block[1,i]))
    write_csv(root/'summary.csv',rows)
    write_csv(root/'by_volume.csv',details)
    write_csv(root/'by_fold.csv',folds)
    print(f'{len(rows)} summary rows, {len(details)} volume rows, {len(folds)} fold rows')
    return rows


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('run',type=Path)
    aggregate(cli.parse_args().run)
