"""Draw mechanism, transfer and ablation panels from the published tables."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from .protocol import read, CLASSES
from .reliability import PAPER


def draw():
    data = read(PAPER/'results.json')
    diag = data['diagnosis']['hard']
    pooled = data['all_train']['active18']['18to50']
    primary = pooled['hard_no_hatch']
    strict = data['omit_hatch_train']['active18']['18to50']['hard_no_hatch']
    ink, muted, teal, rust = '#182f47','#52697e','#007765','#ae4525'
    plt.rcParams.update({'font.size':10,'text.color':ink,'axes.labelcolor':muted,
                         'xtick.color':muted,'ytick.color':ink})
    fig, ((a,b),(c,d)) = plt.subplots(2,2,figsize=(12.7,8.5))
    fig.subplots_adjust(left=.16,right=.976,top=.823,bottom=.13,hspace=.72,wspace=.68)
    fig.text(.027,.936,'What remains when Hatchback is excluded?',weight='bold',fontsize=19)
    fig.text(.027,.892,'ResNet18 gate → ResNet50 predictions     /     Active 18 paths     /     Hard split     /     Seeds 42–44',
             color=muted,fontsize=11)
    def panel(ax,key,title):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=6)
        ax.set_axisbelow(True)
        ax.grid(axis='x',color='#e0e9ee',lw=.8)
        ax.text(-.02,1.105,key,weight='bold',color=teal,fontsize=12,transform=ax.transAxes)
        ax.text(.055,1.105,title,weight='bold',fontsize=12,transform=ax.transAxes)
    panel(a,'A','Which errors can sorting fix?')
    panel(b,'B','Nine transfers without Hatchback')
    panel(c,'C','Change from the sorted gate')
    panel(d,'D','Removing training scenes as well')
    for i,name in enumerate(CLASSES):
        x = diag[name]
        a.barh(4-i,x['recoverable'],color='#dfe9ef',height=.65)
        a.barh(4-i,x['rescued'],color=teal,height=.42)
        a.barh(4-i,-x['harmed'],color=rust,height=.42)
        a.text(x['recoverable']+65,4-i,f"{x['net']:+,d}",va='center',fontsize=9)
    a.axvline(0,color=muted,lw=.9)
    a.set_yticks(range(4,-1,-1),CLASSES)
    a.set_xlim(-500,3500)
    a.set_xlabel('Decisions across nine pairs  /  Labels give net changes',labelpad=8)
    b.grid(False)
    grid = np.array(primary['paired']['vs_sorted']['grid'])
    b.imshow(grid,cmap='BuGn',vmin=.4,vmax=1.7,aspect='auto')
    for (i,j),v in np.ndenumerate(grid):
        b.text(j,i,f'{v:+.2f}',color='white' if v>1.22 else ink,ha='center',va='center',weight='bold')
    b.set_xticks(range(3),[42,43,44])
    b.set_yticks(range(3),[42,43,44])
    b.set_ylabel('Source seed',labelpad=7)
    b.set_xlabel('Target seed  /  Crop-assisted minus sorted (pp)',labelpad=8)
    def forest(ax,entries,xlim):
        ax.axvline(0,color=muted,lw=.9)
        for y,(title,v,color) in enumerate(entries[::-1]):
            x, (lo,hi) = v['pct'],v['ci']
            ax.errorbar(x,y,xerr=[[x-lo],[hi-x]],fmt='o',ms=5,capsize=3,color=color,lw=1.6)
            ax.text(hi+.064,y,f'{x:+.2f}',va='center',color=color,fontsize=9)
        ax.set_yticks(range(len(entries)),[t for t,*_ in entries[::-1]])
        ax.set(xlim=xlim,ylim=(-.54,len(entries)-.46))
        ax.set_xlabel('Accuracy change (percentage points)',labelpad=8)
    labels = [('direct','Direct transfer'),('precision','Class precision'),('projected','Projected features'),
              ('cached_paired','Full raw + SAM'),('visual_only','Crop support alone'),('paired','Crop + sorted gate')]
    forest(c,[(name,primary[k]['vs_sorted'],teal if k in ('cached_paired','paired') else ink)
              for k,name in labels],(-.95,2.52))
    rows = []
    for k,title in [('paired','Crop'),('cached_paired','Raw + SAM')]:
        for z,label,color in [(primary,'test only',teal),(strict,'train + test',ink)]:
            rows.append((title+' / '+label,z[k]['vs_sorted'],color))
    forest(d,rows,(-.27,2.2))
    fig.text(.026,.051,'A     Grey = errors with a correct candidate available. Green = corrections. Orange = new errors.',color=muted,fontsize=9)
    fig.text(.026,.025,'B–D     Exclude true Hatchback episodes. Intervals resample background groups. Training exclusions apply to the gate and verifier only.',color=muted,fontsize=9)
    fig.savefig(PAPER/'without_hatchback.png',dpi=150,facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    draw()
