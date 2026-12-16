"""Build the offline report, direct lookup tables and handoff from the scored run."""
import argparse, csv
from pathlib import Path
import numpy as np
from .bank import load,dump,read,write,sha,RUN
from .scores import COLS,METRICS,AGG
from .fit import jobs,tag,Trees

def numeric(r,keys):
    return {k:round(float(r[k]),7) for k in keys.split() if r[k]!=''}


def key(r):
    return tuple(r[k] for k in (*COLS,'scope'))


def build(root):
    import json
    tab=root/'tables'
    man=load(root/'manifest.json')
    names=[s['name'] for s in load(root/'schema.json')['scalars']]
    panels={str(len(idx)):[names[i] for i in idx] for idx in man['panels'].values()}
    model_hashes=load(root/'model_hashes.json')
    assert len(model_hashes)==284
    audit=[]
    for job in jobs(man):
        path=root/'models'/(tag(job)+'.npz')
        assert model_hashes[path.name]==sha(path)
        tr=Trees(path)
        assert sorted(tr.training)==sorted(set(range(1,41))-set(job[-1]))
        assert list(tr.excluded)==sorted(job[-1])
        audit.append(dict(id=tag(job),protocol=job[0],n=len(tr.ids),variant=job[2],train_n=int(tr.train_n),
                          train_volumes='|'.join(map(str,tr.training)),excluded='|'.join(map(str,tr.excluded))))
    write(tab/'models.csv',audit)
    bank_hashes=load(root/'bank_hashes.json')
    frames=0
    sigmas=[]
    margin=[]
    for v in range(1,41):
        path=root/'bank'/f'vol_{v:02}.npy'
        assert bank_hashes[path.name]==sha(path)
        side=len(np.load(path))
        assert side-4==int(man['meta'][v-1]['grid_size'])
        frames+=(side-4)**3
        inv=load(path.with_suffix('.invalid.json'))
        with np.load(root/'perturbed'/f'{v}.npz') as c:
            sigma=c['sigma']
            sigmas.extend(sigma)
            margin.append(dict(volume=v,real=(side-4)**3,synthetic=side**3-(side-4)**3,
                invalid_frames=len(inv),invalid_cells=sum(len(r[3]) for r in inv),
                sigma_positions=len(sigma),median_sigma=np.median(sigma),cached_draws=len(c['keys'])))
    assert frames==25346
    write(tab/'rendering.csv',margin)
    allrows=read(tab/'summary.csv')
    scores={key(r):r for r in allrows}
    pairs={key(r):r for r in read(tab/'paired.csv') if r['reference']=='ctf'}
    slim=[]
    gains=[]
    primary=[]
    display={}
    for k,r in scores.items():
        s,sample,p,m,n,scope=k
        assert abs(sum(float(r[t]) for t in ('exact','wrong_stop','truncated','left_area'))-1)<1e-10
        b=scores[s,sample,'common','ctf','0',scope if '_fold_' not in scope else 'overall']
        ref=pairs.get(k)
        if ref and '_fold_' not in scope:
            for field in ('d20','d50','acquisitions','paid20','best50'):
                assert abs(float(ref[field])-float(b[field])+float(r[field]))<1e-9
            assert abs(float(ref['exact'])-100*(float(r['exact'])-float(b['exact'])))<1e-9
        if scope in ('overall','session_25_31') and sample in (AGG,'stress16','all','check64','near','far','face','interior'):
            detail=numeric(r,'d20 d50 exact acquisitions paid20 paid50 best20 best50 truncated left_area')
            if ref:
                detail.update({'g_'+a:b for a,b in numeric(ref,'d20 d20_lo d20_hi d50 d50_lo d50_hi paid20 paid20_lo paid20_hi paid50 paid50_lo paid50_hi best20 best20_lo best20_hi best50 best50_lo best50_hi').items()})
            display['/'.join(k)]=detail
        if scope in ('overall','session_25_31') and sample in (AGG,'stress16','check64','all'):
            row=dict(zip((*COLS,'scope'),k))
            row.update(numeric(r,'initial d20 d50 exact acquisitions best20 best50 paid20 paid50 truncated left_area moves'))
            for field in ('d20','d20_lo','d20_hi','d50','d50_lo','d50_hi','d50_rel','exact','acquisitions'):
                row['gain_'+field]=float(ref[field]) if ref and ref[field] else ''
            slim.append(row)
            if sample==AGG and scope=='overall':
                primary.append(row)
                if ref and int(n)>0:
                    gains.append(dict(protocol=p,mode=m,n=int(n),
                               **numeric(ref,'d50 d50_lo d50_hi d50_rel d50_rel_lo d50_rel_hi d50_sim_lo d50_sim_hi d50_wins exact acquisitions'),
                               meets_distance_gate=bool(float(ref['d50_rel'])>=10 and float(ref['d50_lo'])>0)))
    write(tab/'leaderboard.csv',slim)
    write(tab/'decision.csv',gains)
    assert not any(r['meets_distance_gate'] for r in gains if r['mode']=='fixed')
    curves={}
    for r in read(tab/'curves.csv'):
        p,m,n=r['protocol'],r['mode'],r['n']
        k='/'.join([p,m,n,r['metric']])
        curves.setdefault(k,[]).append(round(float(r['mean']),6))
        if r['budget'] in ('20','50'):
            ref=scores['clean',AGG,p,m,n,'overall']
            assert abs(float(ref[('d' if r['metric']=='physical' else 'best')+r['budget']])-float(r['mean']))<1e-9
    assert all(len(q)==50 for q in curves.values())
    data=json.dumps(dict(items=display,curves=curves,panels=panels),ensure_ascii=False,allow_nan=False,separators=(',',':'))
    page=Path(__file__).with_name('dashboard.html').read_text(encoding='utf-8')
    if 'input_schema' in man:
        page=page.replace('</header>', '<p><b>Polar v2</b> · 0.02 / 0.06 / 0.12 / 0.24 / 0.45 циклов на пиксель · 8 секторов · без порога мощности</p></header>')
        page=page.replace('<footer>', '<footer><a href="tables/paired_versions.csv">До и после исправления</a> · <a href="tables/direction_before_after.csv">Направления</a> · ')
    (root/'index.html').write_text(page.replace('__DATA__',data),encoding='utf-8')
    inventory={}
    for path in sorted(tab.glob('*.csv')):
        with path.open(newline='',encoding='utf-8') as f:
            it=csv.reader(f)
            inventory[path.name]=dict(columns=next(it),rows=sum(1 for _ in it))
    checks=read(tab/'simulator_parity.csv')
    assert len(checks)==120 and all(int(r['matched']) for r in checks)
    summary=dict(experiment='2.4',status='exploratory reconstruction',date='2026-12-16',
        source='Zhang et al., SEM-FASTGym v1.0, DOI 10.5281/zenodo.25042491, CC BY 4.0',
        reference='U01 coarse-to-fine (2,1)',primary='official | clean | three_seeds | overall | fixed',
        unit='Mean over 40 held-out volumes. All 32 starts in each of 3 samples enter the volume mean.',
        definitions=dict(d20='Physical Manhattan distance at 20, frozen after termination',
            d50='Physical final L1 including truncated and left_area trials',best='Distance to highest observed U01, return excluded',
            paid='Reserve the last observation to return to the highest U01 seen through the previous request, unless already done',
            exact='Successful STOP fraction. Paired difference expressed in percentage points.',
            gain='Positive favors candidate, reference minus candidate for L1 and acquisition count, candidate minus reference for exact',
            bootstrap='2000 paired volume draws. Simultaneous width within four panels. No global selection adjustment.',
            gate='Observed relative reduction in mean final L1 at least 10% and paired lower bound above 0'),
        controls=dict(fixed='central Z, cap 3 threshold 3, then step 1',tuned='inner folds choose handover, then step 1',
            warm='central Z, cap 3 threshold 3, then steps 2,1',plus='positive Z only, then step 1',
            probe='no search tail, cap 8 threshold 1',shuffle='within-volume target permutation, fixed handover'),
        counts=load(root/'audit_counts.json'),simulator_checks=len(checks),measured_frames=frames,
        margin_frames=sum(q['synthetic'] for q in margin),invalid_margin_frames=sum(q['invalid_frames'] for q in margin),
        stress_sigma_median=float(np.median(sigmas)),features=panels,results=primary,decision=gains,
        limits=['No exact H2 source or start list. New regression and handover implementation.',
                'Earlier work inspected the same volumes. Specimen identities unknown.',
                'Seeds resample starts. Volume uncertainty may understate session dependence.',
                'Synthetic margin and stress images, no physical instrument validation.',
                'Eight features describe the estimator. All search tails require U01.'],
        tables=inventory)
    if 'input_schema' in man:
        summary.update(experiment='2.4 aligned',polar=dict(edges=[.02,.06,.12,.24,.45],
            convention='centered on k*pi/8, no noise threshold, F03 checked against sem_agent.Polar',
            schema=man['input_schema']),comparison='tables/paired_versions.csv',
            direction_update='tables/direction_before_after.csv',
            sparse_margin='U and T available everywhere. Fourier computed for charged probe windows. Unused synthetic cells may contain NaNs.',
            original_database_sha256=man['database_sha256'],
            aligned_database_sha256=load(root/'database'/'run.json')['checksums']['features.sqlite'])
        summary['limits'].append('Band edges, sector centering and spectral threshold changed together. No single-factor attribution.')
    dump(root/'agent_handoff.json',summary)
    print('Checked all summaries, curve endpoints, paired gains, model partitions and hashes.')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--run',type=Path,default=RUN)
    build(cli.parse_args().run)
