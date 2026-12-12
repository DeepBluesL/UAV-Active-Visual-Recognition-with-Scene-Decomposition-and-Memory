"""Paper figure for the strict-view gate diagnostics."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from .analyze_shift import BASE, DOC
from .protocol import read

INK = '#142d43'
BLUE = '#176e95'
RED = '#ba4e2a'
GRAY = '#556c7c'


def render(folder,path):
    r = read(folder/'results.json')['splits']['hard']['x_pooled']
    t = read(folder/'target_results.json')['hard']['x_pooled']
    plt.rcParams.update({'font.size':10,'font.family':'DejaVu Sans','text.color':INK,
                         'axes.labelcolor':GRAY,'xtick.color':GRAY,'ytick.color':INK})
    fig, (a,b) = plt.subplots(1,2,figsize=(12.5,4.9))
    fig.subplots_adjust(left=.167,right=.98,top=.69,bottom=.225,wspace=.66)
    fig.text(.027,.917,'When does the Pickup rule reproduce the gate?',weight='bold',size=17)
    fig.text(.027,.849,'UEVAVD hard    /    buffered X    /    40 m budget    /    seeds 42–44 paired by scene and start',
             color=GRAY,size=11)
    for ax,title in [(a,'A    Gates on the same inputs'),(b,'B    Reusing the same starts')]:
        ax.text(-.02,1.2,title,transform=ax.transAxes,weight='bold',size=12,va='top')
        ax.set(xlim=(50,106),ylim=(-.48,3.48),xticks=[50,60,70,80,90,100],
               xlabel='Final class agreement on conflicts (%)')
        ax.grid(axis='x',color='#d9e3eb',lw=.8)
        ax.set_axisbelow(True)
        ax.tick_params(axis='both',length=0,pad=6)
        for spine in ax.spines.values():
            spine.set_visible(False)

    def marks(ax,legacy,strict,y):
        for y0,x1,x2 in zip(y,legacy,strict):
            if x1 is not None:
                ax.plot([x2,x1],[y0,y0],color='#afc2ce',lw=2,zorder=2)
                ax.scatter(x1,y0,s=55,color=BLUE,zorder=3)
                ax.text(x1+1.4,y0,f'{x1:.1f}',va='center',color=BLUE,size=9,weight='bold')
            ax.scatter(x2,y0,s=55,color=RED,zorder=3)
            ax.text(x2-1.4,y0,f'{x2:.1f}',ha='right',va='center',color=RED,size=9,weight='bold')
    y = np.arange(4)[::-1]
    v = r['attribution']['cells_pct']
    marks(a,v[:4],v[4:],y)
    a.set_yticks(y,['Old scores, old path','Old scores, strict path',
                    'Strict scores, old path','Strict scores, strict path'])
    s = t['conflict_cohorts']
    other = r['common']['cells_pct']
    marks(b,[v[0],s['common_old']['agreement_pct'],other[0],None],
          [v[-1],s['common_strict']['agreement_pct'],other[-1],s['gained_strict']['agreement_pct']],y)
    b.set_yticks(y,['Each endpoint’s own','Both endpoints\n5,218 starts',
                    'All four input pairs\n4,330 starts','New conflicts only\n5,206 starts'])
    for ax,labels in [(a,('Old gate','Strict gate')),(b,('Old endpoint','Strict endpoint'))]:
        for x,label,color in [(0,labels[0],BLUE),(.48,labels[1],RED)]:
            ax.scatter(x,1.045,s=40,c=color,transform=ax.transAxes,clip_on=False)
            ax.text(x+.036,1.045,label,transform=ax.transAxes,va='center',size=9.5,color=color)
    fig.text(.027,.045,'A conflict requires two visible predictions with different labels. Mixed inputs are replay diagnostics only. Panel B uses paired seed–start records.',
             size=9,color=GRAY)
    path.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(path,dpi=155)
    plt.close(fig)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=BASE/'agreement.png')
    render(DOC,parser.parse_args().out)
