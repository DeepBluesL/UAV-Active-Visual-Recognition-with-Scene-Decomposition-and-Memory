"""Render a static scientific figure directly from the two checked summaries."""
import argparse
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

from .protocol import DOCS, OUT, read

INK, MUTED, GRID = '#162e41', '#526879', '#dbe4eb'
TEAL, ORANGE = '#007f77', '#bc4c20'


def plot(data, output):
    stats = read(data/'results.json')['stats']['hard']
    active = read(data/'active_results.json')
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,
                         'axes.spines.top':False, 'axes.spines.left':False,
                         'axes.spines.right':False, 'axes.spines.bottom':False,
                         'text.color':INK, 'xtick.color':MUTED, 'ytick.color':INK})
    fig, (left,right) = plt.subplots(1,2,figsize=(12.6,4.8))
    fig.subplots_adjust(left=.12,right=.96,wspace=.52,top=.68,bottom=.21)
    fig.text(.024,.905,'UEVAVD   /   Recognition in held-out regions',size=18,weight='bold')
    fig.text(.024,.838,'All 605 starts per scene  ·  82 training scenes  ·  Same five vehicle assets throughout',
             color=MUTED,size=11)
    for ax,title in [(left,'A    Single-frame accuracy on hard'),(right,'B    Gate advantage on identical paths')]:
        ax.text(0,1.18,title,transform=ax.transAxes,weight='bold',size=12,va='top')
        ax.grid(axis='x',color=GRID,linewidth=.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0,pad=6)
    order = ['geometry','frame','crop','fusion']
    y = np.arange(4)[::-1]
    def rates(name):
        return np.array([stats['repeats'][name]['0'][k] for k in order])*100/stats['n_per_repeat']
    random, held = rates('matched_42'), rates('x_42')
    left.hlines(y,held,random,lw=2,color='#a2b4bf')
    for a,colour,label,side in [(held,TEAL,'Buffered X',-1),(random,ORANGE,'Random, equal count',1)]:
        left.scatter(a,y,c=colour,s=43,label=label,zorder=3)
        for x,v in zip(a,y):
            left.text(x+side*2,v,f'{x:.1f}',ha='left' if side>0 else 'right',
                      va='center',color=colour,fontsize=9,weight='bold')
    left.set(xlim=(0,108),ylim=(-.48,3.48),yticks=y,yticklabels=['Box + XYZ','Full frame','RGB crop','Crop + geometry'],
             xticks=np.arange(0,101,20),xlabel='Correct starts (%)   ·   seed 42')
    for split,colour,offset in [('hard',TEAL,.13),('simple',ORANGE,-.13)]:
        obs = active[split]['x_differences']
        items = [obs['gate_minus_'+m] for m in ['latest','pickup','max_confidence','mean']]
        means = np.array([r['delta_pp'] for r in items])
        lo,hi = np.array([r['component_bootstrap_pp'] for r in items]).T
        right.errorbar(means,y+offset,xerr=[means-lo,hi-means],fmt='o',color=colour,
                       capsize=3,markersize=5,linewidth=1.6,label=split.capitalize())
    right.axvline(0,lw=1.3,color=INK,zorder=1)
    right.set(xlim=(-1.1,4.9),ylim=(-.48,3.48),yticks=y,
              yticklabels=['Latest visible','Pickup rule','Max. confidence','Probability mean'],
              xticks=np.arange(-1,5),xlabel='Gate minus reference (percentage points)')
    right.xaxis.set_major_formatter(FuncFormatter(lambda v,pos:'0' if v==0 else f'{v:+.0f}'))
    for ax in (left,right):
        ax.legend(loc='lower left',bbox_to_anchor=(-.03,1.005),frameon=False,borderaxespad=0,
                  ncol=2,fontsize=9,handletextpad=.3,columnspacing=1.3)
    fig.text(.024,.038,'B   Buffered X, seeds 42–44, 40 m budget. Intervals resample the 24 background groups per split (10,000 draws).',
             fontsize=9.5,color=MUTED)
    output.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(output,dpi=160,facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=DOCS)
    p.add_argument('--out',type=Path,default=OUT/'comparison.png')
    args = p.parse_args()
    plot(args.data,args.out)
