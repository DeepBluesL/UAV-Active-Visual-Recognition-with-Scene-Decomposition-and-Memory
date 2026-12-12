"""Render the RQ4 paired ablations directly from the archived estimates."""
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
import numpy as np

from .rq4 import PAPER, SIZES
from .protocol import read


def draw():
    data = read(PAPER/'results.json')
    full = data['all_train']
    primary = full['active18']['18to50']['hard_no_hatch']
    omitted = data['omit_hatch_train']['active18']['18to50']['hard_no_hatch']
    rows = [primary['levels'][str(i)] for i in SIZES]
    ink,grey,teal,rust = '#152e43','#546b7b','#007767','#b44724'
    plt.rcParams.update({'font.size':10,'text.color':ink,'axes.labelcolor':grey,
                         'xtick.color':grey,'ytick.color':grey,'axes.titlecolor':ink})
    fig,((a,b),(c,d)) = plt.subplots(2,2,figsize=(13.2,8.8))
    fig.subplots_adjust(left=.075,right=.968,bottom=.124,top=.808,wspace=.43,hspace=.74)
    fig.text(.032,.935,'When does a gate help a visual verifier?',fontsize=20,weight='bold')
    fig.text(.033,.888,'UEVAVD   /   hard without Hatchback   /   ResNet18 gate → ResNet50 predictions   /   3 × 3 seed pairs',
             fontsize=11,color=grey)
    for ax,letter,title in zip((a,b,c,d),'ABCD',(
            'Final accuracy by crop detail (%)','Fusion gain over each component (pp)',
            'Clean scores rescaled, same ranking (pp)','Change in gate contribution (pp)')):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=7)
        ax.set_axisbelow(True)
        ax.grid(axis='x' if ax is d else 'y',lw=.8,color='#dee8ed')
        ax.text(-.015,1.125,letter,transform=ax.transAxes,color=teal,weight='bold',fontsize=12)
        ax.text(.055,1.125,title,transform=ax.transAxes,weight='bold',fontsize=11.4)
    x = np.arange(len(rows))
    for ax in (a,b):
        ax.set_xticks(x,SIZES)
        ax.set_xlim(-.32,4.32)
        ax.set_xlabel('Effective crop side (pixels)',labelpad=6)
    a.plot(x,[r['f'] for r in rows],'-o',lw=2.3,color=teal,label='Fusion')
    a.plot(x,[r['v'] for r in rows],'-s',lw=2,color=rust,label='Verifier')
    a.axhline(primary['gate'],ls='--',color=ink,lw=1.6,label='Gate')
    a.legend(frameon=False,loc='lower left',fontsize=9)
    a.set_ylim(73.7,83.8)
    a.set_yticks([74,76,78,80,82])
    for ax in (b,c):
        ax.axhline(0,color=grey,lw=1)
    def points(ax,where,values,color,marker,label,vertical=True):
        mean = np.array([v['pct'] for v in values])
        err = np.abs(np.array([v['ci'] for v in values]).T-mean)
        args = dict(fmt=marker,ms=5,color=color,capsize=3,lw=1.6,label=label)
        if vertical:
            ax.errorbar(where,mean,yerr=err,**args)
        else:
            ax.errorbar(mean,where,xerr=err,**args)
    points(b,x-.08,[r['vs_v'] for r in rows],rust,'s','Over verifier')
    points(b,x+.08,[r['vs_g'] for r in rows],teal,'o','Over gate')
    b.legend(frameon=False,loc='upper left',fontsize=9)
    b.set_ylim(-.8,10)
    points(c,x,[v['vs_v'] for v in primary['scale'].values()],teal,'o','Gate contribution')
    c.set_xticks(x,['0.25×','0.5×','1×','2×','4×'])
    c.set_xlabel('Multiplier on the 128-pixel verifier margin',labelpad=6)
    c.set_ylabel('Fusion minus verifier')
    c.set_xlim(-.32,4.32)
    c.set_ylim(-1.25,.53)
    cases = [primary,omitted,full['active18']['50to18']['hard_no_hatch'],
             full['active50']['18to50']['hard_no_hatch'],full['vertical']['18to50']['hard_no_hatch']]
    d.axvline(0,color=grey,lw=1)
    y = x[::-1]
    points(d,y+.14,[v['primary'] for v in cases],teal,'o','16 minus 128 px',False)
    points(d,y-.14,[v['center_vs_corners'] for v in cases],rust,'s','Center minus corners',False)
    d.set_yticks(y,['Main','Omit in training','Reverse transfer','Active 50','Vertical'])
    d.set_xlim(-.7,8.1)
    d.set_ylim(-.52,5.25)
    d.legend(frameon=False,ncol=2,loc='upper left',bbox_to_anchor=(.13,1.02),
             fontsize=9,handlelength=1.25)
    fig.text(.033,.034,'Gate contribution = fusion minus verifier. Whiskers mark paired 95% background-group intervals. Training exclusion applies to downstream models.',fontsize=9.5,color=grey)
    fig.savefig(PAPER/'rq4.png',dpi=155,facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    draw()
