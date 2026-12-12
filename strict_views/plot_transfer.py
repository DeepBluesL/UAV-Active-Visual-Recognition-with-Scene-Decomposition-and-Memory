"""Render the published descriptive comparison from the recounted tables."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from .protocol import read
from .transfer_metrics import DOC


def draw():
    report = read(DOC/'path_results.json')
    ink, muted, teal, orange = '#132D43', '#4A6273', '#00746B', '#B34513'
    plt.rcParams.update({'font.size':10,'text.color':ink,'axes.labelcolor':muted,
                         'xtick.color':muted,'ytick.color':ink})
    fig,(a,b) = plt.subplots(1,2,figsize=(12.4,5.1),gridspec_kw={'width_ratios':[1,1.04]})
    fig.subplots_adjust(left=.137,right=.972,top=.735,bottom=.215,wspace=.49)
    fig.text(.027,.911,'Classifier agreement gaps depend on which starts conflict',
             fontsize=17,weight='bold')
    fig.text(.027,.847,'ResNet50 minus ResNet18 in gate–Pickup agreement   /   Buffered X   /   Seeds 42–44',
             fontsize=11,color=muted)
    for ax in (a,b):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=7)
        ax.grid(axis='x',color='#E0E9ED',lw=.85)
        ax.set_axisbelow(True)
        ax.axhline(2.5,color='#BCCDD5',lw=.85)
        ax.set_ylim(-.55,5.55)
    a.set_title('A    Conflict set used for comparison',loc='left',fontsize=12,weight='bold',pad=15)
    a.set_xlim(0,15)
    a.set_xlabel('Agreement gap (percentage points)',labelpad=10)
    a.set_yticks(range(5,-1,-1),[s+'  /  '+v for s in ('Hard','Simple') for v in ('Active 18','Active 50','Vertical')])
    for j,split in enumerate(('hard','simple')):
        for i,key in enumerate(('controller18','controller50','altitude')):
            y = 5-3*j-i
            row = report[split][key]['gaps']
            left,right = [row[k]['pp'] for k in ('common_gap','own_gap')]
            a.plot([left,right],[y,y],color='#B8C9D1',lw=2,zorder=1)
            for x,color,sign,marker in [(left,teal,-1,'o'),(right,orange,1,'s')]:
                a.plot(x,y,marker=marker,color=color,ms=7,zorder=2)
                a.text(x+.37*sign,y,f'{x:.2f}',color=color,ha='left' if sign>0 else 'right',va='center',fontsize=9)
    b.set_title('B    Active 18 minus vertical',loc='left',fontsize=12,weight='bold',pad=15)
    b.set_xlim(-4,10)
    b.axvline(0,color='#8BA1AE',lw=1)
    b.set_xlabel('Difference in gap reduction (percentage points)',labelpad=10)
    b.set_yticks([4.8,3.3,1.7,.2],[s+'  /  '+v for s in ('Hard','Simple') for v in ('Full','Equal moves')])
    for j,split in enumerate(('hard','simple')):
        for i,condition in enumerate((report,report['equal_moves'])):
            y = 4.8-3.1*j-1.5*i
            row = condition[split]['controller18_minus_altitude']['composition_sum']
            x = row['pp']
            lo,hi = row['interval_pp']
            b.errorbar(x,y,xerr=[[x-lo],[hi-x]],fmt='o',capsize=4,color=ink,ms=6,lw=1.6)
            b.text(x,y+.28,f'{x:.2f}  [{lo:.2f}, {hi:.2f}]',ha='center',fontsize=9)
    fig.text(.034,.046,'●  Both classifiers conflict',color=teal,weight='bold')
    fig.text(.243,.046,'■  Each classifier’s own conflicts',color=orange,weight='bold')
    fig.text(.533,.046,'Reduction = own gap − common gap. Bars show 95% group intervals.',fontsize=9,color=muted)
    fig.savefig(DOC/'agreement.png',dpi=175,facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    draw()
