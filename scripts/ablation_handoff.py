"""Build a compact machine-readable index from the verified direction tables."""
import argparse
import csv
import json
from pathlib import Path


def rows(path):
    with path.open(encoding='utf-8', newline='') as stream:
        yield from csv.DictReader(stream)


def numeric(row, fields):
    return {col:round(float(row[col]), 6) for col in fields.split()}


def build(root):
    t = root/'tables'
    config = json.loads((root/'config.json').read_text())
    panels = json.loads((t/'panels.json').read_text())['panels']
    files = sorted([*t.glob('*.csv'),*root.glob('selection/*.csv'),*root.glob('correlations/*.csv')])
    tables = {}
    for path in files:
        with path.open(encoding='utf-8', newline='') as f:
            reader = csv.reader(f)
            tables[path.relative_to(root).as_posix()] = dict(columns=next(reader), rows=sum(1 for _ in reader))
    def select(file):
        for row in rows(t/(file+'.csv')):
            if row.get('model','ExtraTrees')=='ExtraTrees' and row.get('arm','combined')=='combined':
                yield row

    focus = ('full','b0','U01_b0','U01_b0_Q','U01_b0_moments','U01_b0_Q_moments','F','T','TF','UF','UT')
    results = {}
    for p in ('official','session'):
        data = results[p] = dict(panels={k:{} for k in focus}, contrasts={}, nested={})
        for row in select('groups'):
            k = row['panel']
            if row['protocol']==p and k in focus:
                data['panels'][k][row['axis']] = numeric(row,
                    'accuracy vs_full vs_full_lo vs_full_hi vs_full_sim_lo vs_full_sim_hi u01_21 majority shuffled v25_31')
        for row in select('joint_sign'):
            k = row['panel']
            if row['protocol']==p and k in focus:
                data['panels'][k]['joint'] = numeric(row,
                    'joint_sign vs_full vs_full_lo vs_full_hi vs_full_sim_lo vs_full_sim_hi v25_31')
        for row in select('seed_stability'):
            k = row['panel']
            if row['protocol']==p and k in focus:
                data['panels'][k][row['axis']]['seeds'] = numeric(row,'seed_mean seed_sd_pp vs_full delta_42 delta_43 delta_44')
        for row in rows(root/'selection'/'summary.csv'):
            if row['protocol']==p and row['model']=='ExtraTrees':
                entry = data['nested'].setdefault(row['margin'],dict(choices=[]))
                entry[row['axis']] = numeric(row,'mean_dimension min_dimension max_dimension accuracy vs_full vs_full_lo vs_full_hi')
        for row in rows(root/'selection'/'choices.csv'):
            if row['protocol']==p and row['model']=='ExtraTrees':
                data['nested'][row['margin']]['choices'].append(row['panel'])
        for axis in 'ZXY':
            def subset(file):
                return [r for r in select(file) if r['protocol']==p and r['axis']==axis]
            def top(records, key, fields):
                return [dict(feature=r['feature'],**numeric(r,fields)) for r in
                        sorted(records,key=lambda r:-float(r[key]))[:5]]
            imp = subset('importance')
            individual = [r for r in imp if r['kind']=='scalar']
            screens = {}
            for r in subset('threshold_screen'):
                key = r['contrast']+'_'+r['kind']
                b = screens.setdefault(key,dict(n=0,passed=[],passed_simultaneous=[]))
                b['n']+=1
                if int(r['pass_3pp_all5']):
                    b['passed'].append(r['feature'])
                if int(r['pass_sim_3pp_all5']):
                    b['passed_simultaneous'].append(r['feature'])
            data['contrasts'][axis] = dict(
                lower_3pp_positive_all_five=screens,
                session_shuffle_control={r['panel']:numeric(r,'real mean_null sd_null min_null max_null')
                                         for r in subset('shuffle_sensitivity') if r['draw']=='0'},
                top5_drop=top(individual,'drop','drop drop_lo drop_hi drop_sim_lo drop_sim_hi drop_positive_folds permutation'),
                top5_add=top(subset('add_to_U01'),'add_gain',
                             'add_gain add_gain_lo add_gain_hi add_gain_sim_lo add_gain_sim_hi positive_folds'),
                groups={r['feature']:numeric(r,'drop drop_lo drop_hi drop_sim_lo drop_sim_hi permutation drop_v25_31')
                        for r in imp if r['feature'] in ('b0','U','T','F','F03','F06','U01_b0_moments')},
                fixed_split_budget={r['feature']:numeric(r,'fixed_k_drop fixed_k_drop_lo fixed_k_drop_hi k_full k_reduced')
                                   for r in subset('drop_fixed_k') if r['feature'] in ('b0','U01_b0_moments')},
                shapley={r['family']:numeric(r,'contribution contribution_lo contribution_hi') for r in subset('shapley_UTF')})
    pairs = {}
    for row in rows(root/'correlations'/'pairs.csv'):
        if row['method']=='spearman' and row['scope']!='all_raw':
            pairs.setdefault(row['scope'],set())
            if abs(float(row['median']))>=.9:
                pairs[row['scope']].add((row['left'],row['right']))
    checks = list(rows(root/'correlations'/'identities.csv'))
    data = dict(
        experiment='SEM direction 2.2 + 2.3', status='exploratory', data_source='SEM-FASTGym v1.0, Zhang et al., DOI 10.5281/zenodo.25042491, CC BY 4.0',
        data_sha256=config['input']['database_hash'],
        target='sign of negative initial coordinate, per axis, conditional on nonzero and an available +1 Z frame',
        frames=25346, volumes=40, starts=dict(matched=22442,Z=19538,X=19876,Y=19876,joint=15340),
        unit='Accuracy in percent, contrasts in percentage points, equal weights for volumes',
        primary_summary=dict(model='ExtraTrees',arm='combined',seed=42,settings=config['trees']),
        available=dict(models=['ExtraTrees','Logistic'],arms=config['arms'],splits=config['input']['groups'],
                       split_order=['official','session'],fold_index_base=0),
        conventions=dict(drop='full minus retrained subset',permutation='full minus shuffled held-out values within volume',
                         add_gain='U01 with one more scalar minus U01, matched 2.1 settings',vs_full='panel minus full',
                         marginal='paired percentile bootstrap over 40 volumes, 2000 draws, no refitting',
                         simultaneous='max absolute centered deviations within one contrast family, no global selection control'),
        dependencies=dict(abs_median_spearman_090={k:len(v) for k,v in pairs.items()},
                          both=len(set.intersection(*pairs.values())), pairs=2145, identities=len(checks),
                          max_relative_l2=max(float(r['relative_l2']) for r in checks)),
        suggested_follow_up=['b0','U01_b0','U01_b0_moments','full'],
        next_test='Freeze panels and compare against U01 coarse-to-fine (2,1) under matched budgets, including STOP and the cost of the probe.',
        limits=['Selected after inspecting this dataset. No confirmation on new specimens.',
                'Column removal can leave proxies. A small drop does not justify joint removal.',
                'Initial sign accuracy does not establish a controller gain or noninferiority.',
                'A session group can contain related volumes. Volume bootstrap does not quantify new-session uncertainty.',
                'Do not compare default ExtraTrees U01 directly with the 2.1 single-scalar reference without checking tree_controls.csv.'],
        panels={k:panels[k] for k in focus}, results=results, tables=tables)
    assert tables['tables/feature_evidence.csv']['rows']==1584
    (root/'agent_handoff.json').write_text(json.dumps(data,indent=2,allow_nan=False),encoding='utf-8')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('run',type=Path)
    build(cli.parse_args().run)
