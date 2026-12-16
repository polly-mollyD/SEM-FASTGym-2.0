"""Paired v2 versus legacy, with the original start schedule and non-spectral controls locked."""
from pathlib import Path
import argparse
import numpy as np
from .aligned import NEW
from .bank import RUN,read,write,load,dump,sha
from .scores import weights,addci,COLS


def merge(root):
    counts=[]
    for v in range(1,41):
        path=root/'bank'/f'vol_{v:02}.npy'
        a=np.load(path)
        for stage in ['inner','clean','stress','extra']:
            add=root/'supplement'/stage/f'{v}.npz'
            if not add.exists():continue
            with np.load(add) as s:
                idx=tuple(s['indices'].T)
                old=a[idx][:,18:]
                new=s['values']
                known=np.isfinite(old)
                np.testing.assert_array_equal(old[known],new[known])
                a[idx+(slice(18,None),)]=new
        assert np.isfinite(a[...,:18]).all()
        assert np.array_equal(np.isnan(a[...,18:]).all(-1),np.isnan(a[...,18:]).any(-1))
        counts.append(dict(volume=v,stored_full=int(np.isfinite(a[...,18]).sum()),unqueried=int(np.isnan(a[...,18]).sum())))
        tmp=path.with_suffix('.merged.npy')
        np.save(tmp,a)
        tmp.replace(path)
    dump(root/'bank_hashes.json',{p.name:sha(p) for p in (root/'bank').glob('*.npy')})
    write(root/'tables'/'sparse_coverage.csv',counts)


def compare(root):
    tab=root/'tables'
    assert sha(tab/'starts.csv')==sha(RUN/'tables/starts.csv')
    keys=['d20','d50','exact','acquisitions','best20','best50','paid20','paid50','left_area','truncated']
    def parse(path):
        source=read(path)
        grouped={}
        for r in source:
            ident=tuple(r[k] for k in COLS)
            grouped.setdefault(ident,{})[int(r['volume'])]=[float(r[k]) for k in keys]
        return grouped
    before=parse(RUN/'tables/by_volume.csv')
    after=parse(tab/'by_volume.csv')
    assert set(before)==set(after)
    out=[]
    for k in sorted(before):
        assert set(before[k])==set(after[k])
        for scope,vols in [('overall',sorted(before[k])),('session_25_31',list(range(25,32)))]:
            if scope!='overall' and k[1] not in ('three_seeds','stress16','all'):continue
            old,new=[np.array([values[k][v] for v in vols]) for values in (before,after)]
            if k[2]=='common':np.testing.assert_array_equal(old,new)
            diff=old-new
            diff[:,2]*=-100
            diff[:,8:]*=100
            row=dict(zip(COLS,k),scope=scope,volumes=len(vols))
            addci(row,keys,diff,weights(len(vols)))
            for j,name in enumerate(keys):
                row[name+'_old']=old[:,j].mean()
                row[name+'_new']=new[:,j].mean()
            out.append(row)
    write(tab/'paired_versions.csv',out)
    print('Identical starts and all U01 controls matched. Paired comparisons',len(out))


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--run',type=Path,default=NEW)
    a=cli.parse_args()
    merge(a.run)
    compare(a.run)
