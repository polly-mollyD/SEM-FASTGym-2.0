"""Publication figures for the direction screen. Render directly from scored CSVs."""
import argparse
import csv
from pathlib import Path
import numpy as np
from scipy.cluster.hierarchy import leaves_list
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import MaxNLocator
import json

INK='#142b43'
OCEAN='#007671'
BLUE='#216394'
GRAY='#425b71'
OCHRE='#b45427'
SOURCE='Zhang et al. · SEM-FASTGym v1.0 · CC BY 4.0    /    Initial correction sign · 40 volumes · +1 Z pairs'
SEQUENTIAL=LinearSegmentedColormap.from_list('sea',['#f0f3f6','#b9dee6','#63b8ca','#20799d','#0c395e'])
DIVERGE=LinearSegmentedColormap.from_list('signed',['#9e3524','#f8c3a2','#f8f8f6','#a4dbcf','#00655b'])
plt.rcParams.update({'text.color':INK,'font.family':'DejaVu Sans','axes.labelcolor':INK,
                     'xtick.color':GRAY,'ytick.color':INK,'axes.spines.top':False,
                     'axes.spines.right':False,'axes.spines.bottom':False,'axes.spines.left':False,
                     'axes.titleweight':'bold','axes.titlecolor':INK,'xtick.major.size':0,
                     'ytick.major.size':0,'pdf.fonttype':42})


def rows(path):
    with path.open(newline='',encoding='utf-8') as f:
        yield from csv.DictReader(f)


def title(fig,t,s):
    fig.text(.04,.96,'SEM   /   2.2–2.3     •     DIRECTION ANALYSIS',fontsize=10,color=OCEAN,weight='bold')
    fig.text(.04,.915,t,fontsize=20,weight='bold')
    fig.text(.04,.878,s,fontsize=11,color=GRAY)
    fig.text(.04,.025,SOURCE,fontsize=9,color=GRAY)


def heat(ax,x,ylabels,cols,scale=SEQUENTIAL,lo=45,hi=95,font=9,signed=False):
    ax.imshow(x,cmap=scale,vmin=lo,vmax=hi,aspect='auto',interpolation='nearest')
    ax.set_xticks(range(len(cols)),cols,fontsize=10,weight='bold')
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(x)),ylabels,fontsize=font)
    for (i,j),v in np.ndenumerate(x):
        rgb=scale(float(np.clip((v-lo)/(hi-lo),0,1)))
        ink='white' if np.dot(rgb[:3],[.21,.72,.07])<.51 else INK
        ax.text(j,i,f'{v:+.1f}' if signed else f'{v:.1f}',ha='center',va='center',fontsize=font,color=ink)
    ax.set_xticks(np.arange(len(cols)+1)-.5,minor=True)
    ax.set_yticks(np.arange(len(x)+1)-.5,minor=True)
    ax.tick_params(which='minor',length=0)
    ax.grid(which='minor',color='white',linewidth=1.6)


def panels(root):
    data={(r['protocol'],r['panel'],r['axis']):r for r in rows(root/'tables/groups.csv')
          if r['model']=='ExtraTrees' and r['arm']=='combined'}
    cat=json.loads((root/'catalog.json').read_text())
    ids=['U01_21']+cat['main'][:-1]+['U01_b0_Q','U01_b0_moments','U01_b0_Q_moments','U01_b0_Q_moments_U02','full']
    fig=plt.figure(figsize=(14,11.8))
    title(fig,'Direction accuracy for compact and full panels','Extra Trees  ·  Both raw values and their change  ·  Accuracy in %  ·  Equal weight per volume')
    for j,(p,field,desc) in enumerate([('official','accuracy','Official folds'),
                                ('session','accuracy','Held-out session groups'),
                                ('session','v25_31','Volumes 25–31 held out')]):
        ax=fig.add_axes([.277+j*.231,.113,.218,.68])
        scores=np.array([[float(data[p,'U01' if k=='U01_21' else k,a]['u01_21' if k=='U01_21' else field])
                           for a in 'ZXY'] for k in ids])
        if j==2:
            with np.load(root/'tables/counts.npz') as z:
                scores[0]=z['prior'][1,:,1,0,0,0,24:31].mean(1)
        labels=[]
        for k in ids:
            if k=='U01_21':labels.append('U01 · 2.1 reference    (1)')
            else: labels.append(k.replace('U01_b0_Q_moments_U02','U_b0_Q_moments')+f"    ({len(cat['groups'][k])})")
        heat(ax,scores,labels if j==0 else ['']*len(ids),list('ZXY'),font=10)
        ax.set_title(desc,pad=30,fontsize=12)
        for t,k in zip(ax.get_yticklabels(),ids):
            if k in ('full','U01_b0_moments','b0','U01_21'):
                t.set_weight('bold')
                t.set_color(OCEAN)
    fig.text(.04,.069,'U01 · 2.1 uses all 3 inputs per split (32 trees). Other rows use √p inputs per split (64 trees). Numbers in parentheses count raw features.',fontsize=10,color=GRAY)
    return fig


def redundancy(root):
    fig=plt.figure(figsize=(17,12))
    title(fig,'Which correlations survive the focus probe?','Median within-volume Spearman correlation  ·  Same 22,442 starts on both sides  ·  Complete-linkage order shared across matrices')
    order=leaves_list(np.load(root/'correlations/linkage.npy'))
    keys=json.loads((root/'catalog.json').read_text())['names']
    for i,(name,desc) in enumerate([('matched_raw','Initial value'),('change','Change after +1 Z')]):
        ax=fig.add_axes([.126+.429*i,.161,.405,.642])
        matrix=np.array([[float(r[n]) for n in keys] for r in rows(root/f'correlations/{name}_spearman_median.csv')])
        im=ax.imshow(matrix[np.ix_(order,order)],vmin=-1,vmax=1,cmap=DIVERGE,interpolation='nearest',aspect='auto')
        ax.set_title(desc,fontsize=13,pad=10)
        ax.set_yticks(np.arange(66),[keys[j] for j in order] if i==0 else ['']*66,fontsize=7.6)
        ax.set_xticks(np.arange(66),[keys[j] for j in order],fontsize=6.9,rotation=90)
    fig.colorbar(im,cax=fig.add_axes([.57,.026,.38,.012]),orientation='horizontal',ticks=[-1,-.5,0,.5,1])
    return fig


def group_loss(root):
    keep=['U','T','F','grad','tensor','T06','T07','F01','F02','F03','b0','b1','b2','b3','F06','U01_b0_moments']
    data={(r['protocol'],r['feature'],r['axis']):r for r in rows(root/'tables/importance.csv')
          if r['model']=='ExtraTrees' and r['arm']=='combined' and r['kind']=='group'}
    fig=plt.figure(figsize=(15,10.5))
    title(fig,'What happens when a whole block is removed?', 'Loss in direction accuracy, percentage points  ·  Positive means removal hurts  ·  Extra Trees, both values and change')
    for i,a in enumerate('ZXY'):
        ax=fig.add_axes([.166+.277*i,.141,.247,.66])
        ax.set_title(a,fontsize=14)
        ax.axvline(0,color=INK,lw=1)
        ax.grid(axis='x',color='#dce4e8')
        ax.set_axisbelow(True)
        ax.set_yticks(range(len(keep)),keep if i==0 else ['']*len(keep),fontsize=10)
        ax.set_ylim(len(keep)-.4,-.6)
        for p,c,marker,dy in [('official',BLUE,'o',-.14),('session',OCHRE,'s',.14)]:
            v,lo,hi=np.array([[float(data[p,k,a][field]) for field in ('drop','drop_lo','drop_hi')] for k in keep]).T
            ax.errorbar(v,np.arange(len(keep))+dy,xerr=[v-lo,hi-v],fmt=marker,ms=5,color=c,elinewidth=1.5,capsize=2)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    fig.text(.04,.07,'●  Official folds',color=BLUE,weight='bold')
    fig.text(.184,.07,'■  Session groups',color=OCHRE,weight='bold')
    fig.text(.37,.07,'Paired 95% intervals over volumes, unadjusted. Axis scales differ. Blocks overlap.',color=GRAY)
    return fig


def scalar_maps(root,axis):
    data={(r['protocol'],r['feature']):r for r in rows(root/'tables/importance.csv')
          if r['model']=='ExtraTrees' and r['arm']=='combined' and r['kind']=='scalar' and r['axis']==axis}
    names=sorted([k for p,k in data if p=='official'],key=lambda k:-float(data['official',k]['drop']))
    fig=plt.figure(figsize=(16,14))
    title(fig,f'{axis}   /   Individual contributions after the focus probe','Extra Trees  ·  Loss in percentage points  ·  Each feature includes both raw values and the change')
    for i in range(2):
        subset=names[33*i:33*(i+1)]
        x=np.array([[float(data[p,k][f]) for p in ['official','session'] for f in ['drop','permutation']] for k in subset])
        ax=fig.add_axes([.155+.478*i,.115,.319,.69])
        heat(ax,x,subset,['Drop','Permute','Drop','Permute'],DIVERGE,-2,2,font=10,signed=True)
        ax.axvline(1.5,color='white',lw=5)
        for j,label in enumerate(['Official','Session groups']):
            ax.text(.25+.5*j,1.043,label,transform=ax.transAxes,ha='center',weight='bold',color=OCEAN)
    fig.text(.04,.071,'Drop retrains the model. Permute shuffles one block within each test volume, averaged over 5 draws. Colour saturates at ±2 pp. Values are not clipped.',fontsize=10,color=GRAY)
    return fig


def main(root):
    out=root/'figures'
    out.mkdir(exist_ok=True)
    with PdfPages(out/'ablation.pdf') as pdf:
        for label in ['panels','correlations','blocks','Z','X','Y']:
            fn={'panels':panels,'correlations':redundancy,'blocks':group_loss}.get(label)
            fig=fn(root) if fn else scalar_maps(root,label)
            pdf.savefig(fig)
            fig.savefig(out/(label+'.png'),dpi=155,facecolor='white')
            plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    main(parser.parse_args().run)
