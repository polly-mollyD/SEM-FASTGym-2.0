"""Describe the first decision and verify matched seed samples, including timeouts."""
import csv,gzip,argparse
from pathlib import Path
from collections import defaultdict, Counter
import numpy as np
from .runner import starts, BASE
from .bank import load,write,RUN
from .control import dist


def summarize(root):
    ss=starts(load(root/'manifest.json'))
    rows=[]
    for v in range(1,41):
        weights=Counter(ss[v]['s0']+ss[v]['s1']+ss[v]['s2'])
        groups=defaultdict(list)
        with gzip.open(root/'clean'/f'{v}.csv.gz','rt') as f:
            for r in csv.DictReader(f):
                start=tuple(int(r[k]) for k in ['z','x','y'])
                if r['mode'] in BASE or start not in weights:continue
                dec=r['predictions'].split('|')[0].split(',')
                assert len(dec)==4
                pred=np.array(list(map(float,dec[1:])))
                action=np.sign(pred)*(abs(pred)>=.5)
                move=int(r['moves'])>0
                effect=dist(start)-dist(start+action) if move else 0
                vals=[dist(start),dist(pred),dist(pred+start),int(move),effect,int(move and effect>0),
                      int(move and effect<0),int(int(r['tail_at'])==4),int(r['status']=='truncated'),int(r['moves'])]
                groups[r['protocol'],r['mode'],r['n']].extend([vals]*weights[start])
        for (p,m,n),z in groups.items():
            assert len(z)==96
            rows.append(dict(volume=v,protocol=p,mode=m,n=n,**dict(zip(
                'initial predicted_l1 error_l1 first_move first_gain improved worsened tail_at_4 timeout moves'.split(),np.mean(z,axis=0)))))
    write(root/'tables'/'first_decision_by_volume.csv',rows)
    summary=[]
    for p,m,n in sorted({(x['protocol'],x['mode'],x['n']) for x in rows}):
        batch=[x for x in rows if (x['protocol'],x['mode'],x['n'])==(p,m,n)]
        assert len(batch)==40
        summary.append(dict(protocol=p,mode=m,n=n,**{k:np.mean([x[k] for x in batch]) for k in list(rows[0])[4:]}))
    write(root/'tables'/'first_decision.csv',summary)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--run',type=Path,default=RUN)
    summarize(cli.parse_args().run)
