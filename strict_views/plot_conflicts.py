"""Paper figure from the archived cohort and transfer tables."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from .conflicts import PAPER
from .protocol import read, CLASSES


def draw():
    m = read(PAPER/'results.json')['hard']['active18']
    c = read(PAPER/'cross_results.json')['hard']['active18']['r50']
    ink, muted, teal, rust = '#122d44', '#49637b', '#006d65', '#ac411e'
    plt.rcParams.update({'font.size': 10, 'text.color': ink, 'axes.labelcolor': muted,
                         'xtick.color': muted, 'ytick.color': ink})
    fig, ((a,b),(e,f)) = plt.subplots(2,2,figsize=(12,8))
    fig.subplots_adjust(left=.165, right=.966, bottom=.125, top=.81, wspace=.56, hspace=.76)
    fig.text(.035,.937,'Which conflicts transfer when the classifier changes?',weight='bold',fontsize=18)
    fig.text(.035,.892,'UEVAVD     /     Hard split     /     Buffered X     /     ResNet18 controller     /     Seeds 42–44',
             fontsize=11,color=muted)
    for ax in (a,b,e,f):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=5)
        ax.set_axisbelow(True)
        if ax != e:
            ax.grid(axis='x',color='#e2e9ee')
    def title(ax, letter, s):
        ax.text(-.018,1.135,letter,transform=ax.transAxes,fontsize=12,color=teal,weight='bold')
        ax.text(.065,1.135,s,transform=ax.transAxes,fontsize=12,weight='bold')
    title(a,'A','First conflict at shared starts')
    rows = [m['paired'][k]['n'] for k in ('different_step','same_step_different_pair','same_step_pair')]
    a.barh([2,1,0], rows, height=.55, color=['#a7bbcc','#7393ab',teal])
    for y,n in zip([2,1,0],rows):
        a.text(n+70,y,f'{n:,}  ({100*n/sum(rows):.1f}%)',va='center',fontsize=9)
    a.set_yticks([2,1,0], ['Different step','Same step,\ndifferent labels','Same step,\nsame labels'])
    a.set_xlim(0,4600)
    a.set_xlabel(f'Starts with conflicts under both classifiers (n = {sum(rows):,})',labelpad=7)
    title(b,'B','Changing correctness targets')
    rows = m['intervention']['incoming_pickup']
    for i,key in enumerate(('base','C_only','R_only','all','count_matched')):
        val = rows[key]['pct']
        b.plot([60,val],[4-i,4-i],lw=2,color='#b5c9d4')
        b.plot(val,4-i,'o',ms=8,color=teal if i in (1,2,3) else ink)
        b.text(val+.62,4-i,f'{val:.2f}%',va='center',fontsize=9)
    b.set_yticks([4,3,2,1,0], ['None','Conflict rows','Other rows','All rows','Random count match'])
    b.set(xlim=(60,75),ylim=(-.5,4.5))
    b.set_xlabel('Reject incoming Pickup on ResNet50 conflicts (%)',labelpad=7)
    title(e,'C','Transfer gain by seed pair')
    grid = np.array(c['accuracy_grid'])[0]
    net = grid[2]-grid[0]
    cmap = LinearSegmentedColormap.from_list('teals',['#eef7f6', '#64b1a5', '#01514d'])
    e.imshow(net, cmap=cmap,vmin=0,vmax=3,aspect='auto')
    for (i,j),v in np.ndenumerate(net):
        e.text(j,i,f'{v:+.2f}',ha='center',va='center',weight='bold',color='white' if v>1.65 else ink)
    e.set_xticks(range(3), [42,43,44])
    e.set_yticks(range(3), [42,43,44])
    e.set_ylabel('Gate training seed (18)',labelpad=9)
    e.set_xlabel('Test classifier seed (50)',labelpad=7)
    title(f,'D','Transfer gain by true class')
    keys = CLASSES + ['All','Without Hatchback']
    points = [c['by_asset'][k] for k in CLASSES]+[c['cross_all']['sort_gain'],c['without_asset']['Hatchback']]
    f.axvline(0,lw=1,color=muted)
    f.axhline(1.5,lw=.75,color='#c4d1d9')
    for i,p in enumerate(points):
        x = p['pct']
        lo, hi = p['ci']
        color = ink if i>=5 else (teal if x>0 else rust)
        f.errorbar(x,6-i,xerr=[[x-lo],[hi-x]],fmt='o',ms=5,capsize=3,color=color,lw=1.5)
        f.text(max(hi+.3,1),6-i,f'{x:+.2f}',va='center',color=color,fontsize=9)
    f.set_yticks(range(6,-1,-1), keys)
    f.set(xlim=(-2.1,13.6), ylim=(-.55,6.55))
    f.set_xlabel('Accuracy difference (percentage points)',labelpad=7)
    fig.text(.035,.02,'C and D compare independent score sorting with direct ResNet18 → ResNet50 gate transfer. Bars in D show paired 95% background-group intervals.',
             color=muted,fontsize=9)
    fig.savefig(PAPER/'paired_evidence.png',dpi=150,facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    draw()
