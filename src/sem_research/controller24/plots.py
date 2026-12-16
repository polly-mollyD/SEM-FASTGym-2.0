"""Static scientific graphics for comparison and review."""
import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from .bank import read,RUN

ink='#132e46'
sea='#007568'
blue='#306b9e'
hot='#be5228'
grey='#526b7a'
plt.rcParams.update({'font.family':'DejaVu Sans','text.color':ink,'axes.labelcolor':ink,
    'ytick.color':ink,'xtick.color':grey,'axes.titleweight':'bold','axes.titlecolor':ink,
    'axes.spines.right':False,'axes.spines.left':False,'axes.spines.top':False,
    'axes.spines.bottom':False,'xtick.major.size':0,'ytick.major.size':0,'pdf.fonttype':42})


def page(title,desc,footer):
    fig=plt.figure(figsize=(13,8.4))
    fig.text(.055,.939,'SEM–FASTGym     /     CONTROLLER STUDY     /     2.4',color=sea,weight='bold',size=10)
    fig.text(.055,.873,title,size=21,weight='bold')
    fig.text(.055,.825,desc,size=11,color=grey)
    fig.text(.055,.074,footer,size=10,color=grey)
    fig.text(.055,.032,'Zhang et al.  ·  SEM-FASTGym v1.0  ·  CC BY 4.0      /      Measured lattice + simulator margin of 2',size=9,color=grey)
    return fig


def grid(ax,axis):
    ax.set_axisbelow(True)
    ax.grid(axis=axis,color='#dbe4eb',linewidth=.75)


def build(root):
    tab=root/'tables'
    scores={(r['scenario'],r['sample'],r['protocol'],r['mode'],int(r['n']),r['scope']):r for r in read(tab/'summary.csv')}
    def get(m,n,p='official',s='clean',sample='three_seeds',scope='overall'):
        return scores[s,sample,p if n else 'common',m,n,scope]
    variants=[('ctf',0),('ascent',0),('fixed',8),('fixed',9),('fixed',11),('fixed',66),
              ('tuned',11),('warm',11),('probe',11)]
    labels=['U01  ·  2 → 1','U01  ·  step 1','Fixed  ·  8','Fixed  ·  9','Fixed  ·  11','Fixed  ·  66',
            'Tuned  ·  11','Probe + 2 → 1  ·  11','Probe only  ·  11']
    colors=[sea,grey,blue,blue,blue,blue,hot,'#8057a5','#996000']
    fig=page('Final distance and exact STOP across controller variants',
             'Official folds   /   32 starts per volume × 3 seeds   /   40 equally weighted volumes   /   Physical position',
             'Whiskers show marginal 95% volume intervals. Exact STOP requires the zero offset and an explicit stop before truncation.')
    for j,(k,title) in enumerate([('d20','L1 at 20 ↓'),('d50','Final L1 ↓'),('exact','Exact STOP % ↑'),('acquisitions','Acquisitions ↓')]):
        ax=fig.add_axes([.19+.198*j,.18,.145,.55])
        scale=100 if k=='exact' else 1
        val,lo,hi=np.array([[scale*float(get(m,n)[k+s]) for m,n in variants] for s in ('','_lo','_hi')])
        limit=max(hi)*1.12
        for i,v in enumerate(val):
            ax.barh(i,v,color=colors[i],height=.53,alpha=.89)
            ax.plot([lo[i],hi[i]],[i,i],color=ink,lw=1.6)
            ax.text(limit*1.03,i,f'{v:.2f}' if j<2 else f'{v:.1f}',va='center',size=10,weight='bold')
        ax.set_yticks(range(len(labels)),labels if j==0 else ['']*len(labels))
        ax.set_ylim(len(labels)-.5,-.5)
        ax.set_xlim(0,limit)
        ax.set_title(title,pad=14)
        grid(ax,'x')
    yield 'overview',fig
    fig=page('Measured position and best recommendation diverge',
             'Official folds   /   Curves freeze after termination   /   The initial image costs one acquisition',
             'The right side uses the highest U01 seen through the current budget. Moving back to it can cost an extra acquisition.')
    rows=read(tab/'curves.csv')
    for j,(metric,title) in enumerate([('physical','Current setpoint'),('recommended','Highest U01 observed')]):
        ax=fig.add_axes([.089+.478*j,.235,.39,.486])
        for i in [0,4,6,7,8]:
            m,n=variants[i]
            series=[float(r['mean']) for r in rows if r['metric']==metric and r['mode']==m and int(r['n'])==n
                    and r['protocol']==('official' if n else 'common')]
            ax.plot(range(1,51),series,label=labels[i],c=colors[i],lw=2 if i in (0,6) else 1.65,
                    linestyle='--' if i in (7,8) else '-')
        ax.set_title(title,pad=13)
        ax.set(xlim=(1,50),ylim=(0,7.5),xlabel='Acquisition budget',ylabel='Mean L1 distance')
        ax.axvline(20,color=grey,ls=':',lw=1)
        grid(ax,'both')
    fig.legend(*ax.get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,.111),ncol=5,frameon=False)
    yield 'curves',fig
    fig=page('Stress tests on identical starts',
             'Official folds   /   16 starts per volume   /   Seed 0   /   Image perturbations are synthetic',
             'Noise is scaled by a per-frame estimate. Jitter replaces 10% of observations in expectation with a neighboring image.')
    for j,(k,title) in enumerate([('d50','Physical final L1'),('exact','Exact STOP (%)')]):
        ax=fig.add_axes([.17+j*.406,.236,.34,.49])
        for i in [0,4,6,7,8]:
            m,n=variants[i]
            vals=[float(get(m,n,s=s,sample='stress16')[k])*(100 if j else 1)
                  for s in ['clean','noise1','noise2','jitter','noise2_jitter']]
            ax.plot(vals,np.arange(5)+([0,4,6,7,8].index(i)-2)*.11,color=colors[i],
                    linestyle='',marker=['o','s','D','^','v'][[0,4,6,7,8].index(i)],ms=7,label=labels[i])
        grid(ax,'x')
        ax.set_title(title,pad=14)
        ax.set_ylim(4.5,-.5)
        ax.set_xlim(left=0)
        ax.set_yticks(range(5),['Clean','Noise ×1','Noise ×2','Jitter','Noise ×2 + jitter'] if j==0 else ['']*5)
    fig.legend(*ax.get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,.111),ncol=5,frameon=False)
    yield 'stress',fig
    fig=page('Transfer varies across acquisition sessions',
             'Held-out session groups   /   11-feature probe estimators   /   Group means over held-out volumes',
             'The five groups share an instrument. The settings and grid sizes can vary with the session. Specimen identities are unknown.')
    for j,(k,title) in enumerate([('d50','Physical final L1'),('exact','Exact STOP (%)')]):
        ax=fig.add_axes([.132+j*.456,.225,.355,.50])
        for ii,i in enumerate([0,4,6,7,8]):
            m,n=variants[i]
            vals=[float(get(m,n,p='session',scope='session_'+s)[k])*(100 if j else 1)
                  for s in ['1_13','14_17','18_24','25_31','32_40']]
            ax.barh(np.arange(5)+(ii-2)*.145,vals,height=.132,color=colors[i],label=labels[i])
        ax.set_yticks(range(5),['1–13','14–17','18–24','25–31','32–40'] if j==0 else ['']*5)
        ax.set_ylim(4.5,-.5)
        ax.set_title(title,pad=13)
        grid(ax,'x')
    fig.legend(*ax.get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,.111),ncol=5,frameon=False)
    yield 'sessions',fig


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--run',type=Path,default=RUN)
    r=cli.parse_args().run
    dest=r/'figures'
    dest.mkdir(exist_ok=True)
    with PdfPages(dest/'controller24.pdf') as pdf:
        for name,fig in build(r):
            pdf.savefig(fig)
            fig.savefig(dest/(name+'.png'),dpi=152)
            plt.close(fig)
