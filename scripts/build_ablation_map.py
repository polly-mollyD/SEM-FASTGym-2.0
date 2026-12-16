"""Turn the scored run into a single local dashboard. No network assets."""
from pathlib import Path
import argparse
import csv
import json
import numpy as np
from scipy.cluster.hierarchy import leaves_list


def rows(path):
    with path.open(encoding='utf-8',newline='') as f:
        yield from csv.DictReader(f)


def number(x):
    v=float(x)
    return int(v) if v.is_integer() else round(v,5)


def values(r,fields):
    return {f:number(r[f]) for f in fields.split()}


def build(root):
    t=root/'tables'
    c=root/'correlations'
    cat=json.loads((root/'catalog.json').read_text())
    payload=dict(main=cat['main'],sets={k:[cat['names'][i] for i in v] for k,v in cat['groups'].items()},
                 labels={'U':'U · U01 + U02','T':'T · Градиенты и тензор','F':'F · Спектр',
                         'TF':'T + F','UF':'U + F','UT':'U + T','full':'Все 66',
                         'grad':'T01–T03 · Градиенты','tensor':'T04–T07 · Тензор',
                         'F03':'F03 · 32 сектора','F06':'F06 · cos2 + sin2',
                         'F01':'F01 · 4 полосы','F02':'F02 · 8 направлений',
                         'U01_Q':'U01 + qx, qy','U01_moments':'U01 + cos2, sin2',
                         'U01_b0':'U01 + b0','U01_F03':'U01 + F03',
                         'U01_b0_Q':'U01 + b0 + Q','U01_Q_moments':'U01 + Q + moments',
                         'U01_b0_moments':'U01 + b0 + moments',
                         'U01_b0_Q_moments':'U01 + b0 + Q + moments',
                         'U01_b0_Q_moments_U02':'U + b0 + Q + moments'},
                 names=cat['names'],blocks={},joint={},matrices={},corrTitles={},selection={})
    tables=[
        ('groups','groups','panel','accuracy balanced near far face interior v25_31 vs_full_lo vs_full_hi vs_full_sim_lo vs_full_sim_hi shuffled majority u01_21'),
        ('importance','importance','feature','standalone full without drop drop_lo drop_hi drop_sim_lo drop_sim_hi permutation permutation_lo permutation_hi drop_v25_31 perm_repeat_sd drop_positive_folds'),
        ('add','add_to_U01','feature','standalone u01 together add_gain add_gain_lo add_gain_hi add_gain_sim_lo add_gain_sim_hi positive_folds u01_default together_default v25_31'),
        ('shap','shapley_UTF','family','contribution contribution_lo contribution_hi')]
    for group,file,key,fields in tables:
        for r in rows(t/(file+'.csv')):
            b=payload['blocks'].setdefault('/'.join(r[k] for k in ['protocol','model','arm']),{})
            k=r[key]
            a=r['axis']
            u,v=(k,a) if group=='groups' else (a,k)
            b.setdefault(group,{}).setdefault(u,{})[v]=values(r,fields)
    for r in rows(t/'joint_sign.csv'):
        payload['joint'].setdefault(r['protocol']+'/'+r['model'],{})[r['panel']]=number(r['joint_sign'])
    for file in ('choices','summary'):
        for r in rows(root/'selection'/(file+'.csv')):
            k='/'.join([r['protocol'],r['model'],str(int(float(r['margin'])))])
            b=payload['selection'].setdefault(k,dict(choices=[],summary={}))
            if file=='choices':
                b['choices'].append(dict(panel=r['panel'],held_out=r['held_out'],
                                         **values(r,'scalars outer outer_Z outer_X outer_Y')))
            else:
                b['summary'][r['axis']]=values(r,'accuracy vs_full_lo vs_full_hi')
    payload['order']=leaves_list(np.load(c/'linkage.npy')).tolist()
    for scope,title in [('matched_raw','Первый кадр'),('change','Изменение'),('all_raw','Все кадры')]:
        for m,method in [('spearman','ρ'),('pearson','r')]:
            for stat,desc in [('median','мед.'),('pooled','общ.')]:
                k='_'.join([scope,m,stat])
                matrix=list(rows(c/(k+'.csv')))
                assert [r['feature'] for r in matrix]==cat['names']
                payload['matrices'][k]=[[number(r[n]) for n in cat['names']] for r in matrix]
                payload['corrTitles'][k]=f'{title} · {method} {desc}'
    assert len(payload['blocks'])==16
    for b in payload['blocks'].values():
        assert len(b['groups'])==37
        for axis in 'ZXY':
            assert len(b['importance'][axis])==102 and len(b['add'][axis])==65
    content=json.dumps(payload,ensure_ascii=False,allow_nan=False,separators=(',',':'))
    page=Path(__file__).with_name('ablation_map.html').read_text(encoding='utf-8')
    (root/'index.html').write_text(page.replace('__PAYLOAD__',content),encoding='utf-8')
    print('Offline dashboard ready',len(content))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('run',type=Path)
    build(cli.parse_args().run)
