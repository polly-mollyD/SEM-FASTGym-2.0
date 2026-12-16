"""Create three fixed scale heatmaps and a compact interactive data export."""
import argparse
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.colors import LinearSegmentedColormap

INK='#142b43'
MUTED='#455d73'
SCALE=LinearSegmentedColormap.from_list('rate',['#f0f3f6','#b9dee6','#63b8ca','#20799d','#0c395e'])
GAIN=LinearSegmentedColormap.from_list('gain',[(0,'#a5323a'),(1/6,'#f7dad2'),(1/3,'#f4f4f1'),(.5,'#ceeddd'),(.8,'#47ad91'),(1,'#006754')])
def pct(v):
    return f'{v:.1f}'.replace('.',',')


def plot(axis,rows,out):
    base={k[-1]:r for k,r in rows.items() if k[:4]==('official',axis,'ExtraTrees','single')}
    pair={k[-1]:r for k,r in rows.items() if k[:4]==('official',axis,'ExtraTrees','combined')}
    names=sorted((n for n in pair if pair[n]['group']!='Reference'),key=lambda n:-float(pair[n]['accuracy']))
    assert len(names)==66
    rate=lambda n:float(pair[n]['accuracy'])
    floor=rate('no_image')
    fig=plt.figure(figsize=(16,14.4),facecolor='white')
    ax=fig.add_axes((0,0,1,1))
    ax.set(xlim=(0,1600),ylim=(1440,0))
    ax.axis('off')
    def label(x,y,t,size=11,weight='normal',color=INK,align='left',**kw):
        ax.text(x,y,t,fontsize=size,weight=weight,ha=align,va='center',color=color,**kw)
    label(44,34,'SEM   /   ЭКСПЕРИМЕНТ 2.1      •      EXTRA TREES      /      5 ОФИЦИАЛЬНЫХ РАЗБИЕНИЙ',10,'bold','#1c7584')
    target={'Z':'фокус','X':'стигматор X','Y':'стигматор Y'}[axis]
    label(44,83,f'Ось {axis}   /   {target}.  Точность выбора направления',23,'bold')
    n=int(pair['no_image']['starts'])
    label(45,128,f'По одному признаку на модель. Сравнение на {n:,} стартах с ненулевой ошибкой по {axis}. Все 40 томов имеют равный вес.'.replace(',',' '),12,color=MUTED)
    for k,name in enumerate(['no_image','all_66']):
        x=44+k*770
        ax.add_patch(Rectangle((x,155),740,57,fc='#ebf3f7',ec='none'))
        label(x+16,184,['Без снимка','Все 66 вместе'][k],12,'bold')
        s=float(base[name]['accuracy'])
        e=rate(name)
        label(x+253,184,f'1 кадр   {pct(s)}%',11)
        label(x+437,184,f'2 кадра   {pct(e)}%',11,'bold')
        label(x+714,184,f'{e-s:+.1f} п.п.'.replace('.',','),11,'bold',align='right')
    for section in range(2):
        x=44+770*section
        for off,txt in [(0,'№'),(46,'Группа'),(127,'Признак')]:
            label(x+off,248,txt,10,'bold',MUTED)
        for i,col in enumerate(('1 кадр, %','2 кадра, %','Δ, п.п.')):
            label(x+429+124*i,248,col,10,'bold',MUTED,'center')
        for j in range(33):
            rank=33*section+j
            n=names[rank]
            y=284+31.25*j
            if j%2==0:
                ax.add_patch(Rectangle((x-3,y-15),366,30,fc='#f5f7fa',ec='none'))
            label(x+2,y,str(rank+1),9,color=MUTED)
            label(x+48,y,pair[n]['group'],9,color=MUTED)
            label(x+127,y,n,10,'bold' if rank<3 else 'normal',fontfamily='DejaVu Sans Mono')
            vals=(float(base[n]['accuracy']),rate(n),float(pair[n]['gain']))
            for i,v in enumerate(vals):
                u=x+429+124*i
                if i<2:
                    color=SCALE((v-40)/60)
                    txt=pct(v)
                else:
                    color=GAIN(1/3+v/60)
                    txt=f'{v:+.1f}'.replace('.',',')
                ax.add_patch(Rectangle((u-61,y-15),122,30,fc=color,ec='none'))
                label(u,y,txt,11,'bold' if i==1 else 'normal',
                      'white' if sum(c*w for c,w in zip(color,(.2126,.7152,.0722)))<.49 else INK,'center')
    label(45,1328,'Точность',11,'bold')
    for i,r in enumerate(range(40,101,10)):
        x=166+i*69
        ax.add_patch(Rectangle((x,1311),68,31,fc=SCALE((r-40)/60),ec='none'))
        label(x+34,1327,str(r)+'%',9,color='white' if r>=80 else INK,align='center')
    label(814,1328,'Δ = два кадра минус один',11,'bold')
    for i,d in enumerate([-10,0,10,20,30,40]):
        x=1130+i*75
        ax.add_patch(Rectangle((x,1311),74,31,fc=GAIN(1/3+d/60),ec='none'))
        label(x+37,1327,f'{d:+d}',9,color='white' if d>=30 else INK,align='center')
    label(45,1374,'Второй кадр снят после шага +1 по Z. Модели доступны оба значения и их изменение. Цель — знак коррекции начального положения.',10,color=MUTED)
    label(45,1404,'Строки отсортированы по двум кадрам. Разность вычислена до округления.  SEM-FASTGym v1.0 · Zhang et al. · CC BY 4.0',10,color=MUTED)
    fig.savefig(out/f'{axis}.png',dpi=145)
    plt.close(fig)


def export(run):
    with (run/'summary.csv').open(encoding='utf-8') as f:
        rows={(r['protocol'],r['axis'],r['model'],r['arm'],r['feature']):r for r in csv.DictReader(f)}
    assert len(rows)==3264
    for axis in 'ZXY':
        plot(axis,rows,run)
    fields=['accuracy','accuracy_lo','accuracy_hi','gain','gain_lo','gain_hi','shuffled','balanced',
            'balanced_gain','balanced_gain_lo','balanced_gain_hi','session_25_31']
    names=list(dict.fromkeys(k[-1] for k in rows))
    data=dict(names=names,groups=[rows['official','Z','ExtraTrees','single',k]['group'] for k in names],
              n=[int(rows['official',axis,'ExtraTrees','single','all_66']['starts']) for axis in 'ZXY'],
              fields=fields,scores={})
    for key,r in rows.items():
        series=data['scores'].setdefault('_'.join(key[:4]),[])
        assert names[len(series)]==r['feature']
        series.append([round(float(r[s]),6) for s in fields])
    assert all(len(v)==68 for v in data['scores'].values())
    payload=json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(',',':'))
    source=Path(__file__).with_name('direction_map.html').read_text(encoding='utf-8')
    fragment=source.replace('__MEASUREMENTS__',payload)
    shell=Path(__file__).with_name('direction_shell.html').read_text(encoding='utf-8')
    (run/'index.html').write_text(shell.replace('__MAP__',fragment),encoding='utf-8')
    return fragment


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('run', type=Path)
    cli.add_argument('--inline', type=Path)
    args=cli.parse_args()
    fragment=export(args.run)
    if args.inline:
        args.inline.write_text(fragment,encoding='utf-8')
