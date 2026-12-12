"""Plot frozen paired estimates, including comparisons where adaptation loses."""
import gzip
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from .adaptive_fusion import PAPER


def draw():
    with gzip.open(PAPER/'results.json.gz','rt',encoding='utf8') as file:
        data = json.load(file)
    h = data['all_train']['active18']['18to50']['hard_no_hatch']['conditions']
    ink,muted,teal,rust,blue = '#162e42','#516679','#007865','#b64a26','#486bac'
    plt.rcParams.update({'font.size':10,'text.color':ink,'axes.labelcolor':muted,
                         'xtick.color':muted,'ytick.color':muted})
    fig,((a,b),(c,d)) = plt.subplots(2,2,figsize=(13.2,8.5))
    fig.subplots_adjust(left=.094,right=.97,top=.81,bottom=.134,hspace=.69,wspace=.48)
    fig.text(.025,.934,'What drives adaptive fusion?',fontsize=20,weight='bold')
    fig.text(.026,.886,'UEVAVD   /   Hard excluding Hatchback   /   ResNet18 → ResNet50   /   Three source and three target seeds',
             color=muted,fontsize=11)
    for ax,title in zip((a,b,c,d),('A    Final accuracy (%)','B    Median verifier weight in conflicts (%)',
                                 'C    Change from the trained constant (pp)',
                                 'D    Joint model minus alternative (pp)')):
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis='y' if ax in (a,b) else 'x',color='#dee8ed',lw=.8)
        ax.tick_params(length=0,pad=5)
        ax.text(-.01,1.121,title,weight='bold',fontsize=12,transform=ax.transAxes)
    sizes = ['128','64','32','16','8']
    x = np.arange(5)
    for ax in (a,b):
        ax.set_xticks(x,sizes)
        ax.set_xlabel('Effective crop side (pixels)',labelpad=6)
        ax.set_xlim(-.22,4.22)
    for rule,label,col,mark in [('fixed','Trained constant',ink,'--'),('adaptive','Scores',rust,'-s'),
                                ('joint','Joint',teal,'-o')]:
        a.plot(x,[h[s]['accuracy'][rule] for s in sizes],mark,color=col,lw=2,ms=5,label=label)
    a.legend(loc='upper right',frameon=False,fontsize=9)
    a.set_ylim(81.05,83.04)
    for key,label,col,mark in [('median_weight','Scores',rust,'-s'),
                               ('joint_median_weight','Joint',teal,'-o')]:
        b.plot(x,[100*h[s]['first'][key] for s in sizes],mark,color=col,lw=2,label=label)
    b.set_ylim(0,81)
    b.legend(frameon=False,fontsize=9)
    def forest(ax,y,stats,col,mark='o',label=None):
        mean = np.array([q['pct'] for q in stats])
        err = np.abs(np.array([q['ci'] for q in stats]).T-mean)
        ax.errorbar(mean,y,xerr=err,fmt=mark,color=col,capsize=3,ms=5,lw=1.7,label=label)
    for ax in (c,d):
        ax.axvline(0,color=muted,lw=1)
    keys = ['detail','held_detail','mixed','center','corners']
    c.set_yticks(x[::-1],['Five sizes','Held sizes','Mixed views','Center mask','Corner masks'])
    c.set_ylim(-.55,5.35)
    for dy,key,col,mark,label in [(.13,'delta',rust,'s','Scores'),(-.13,'joint_delta',teal,'o','Joint')]:
        forest(c,x[::-1]+dy,[h[s][key]['fixed'] for s in keys],col,mark,label)
    c.legend(loc='upper right',frameon=False,ncol=2,fontsize=9)
    d.set_yticks(x[::-1],['Constant','Unit weight','Known condition','Sharpness','Mean by level'])
    d.set_ylim(-.55,4.55)
    forest(d,x[::-1],[h['detail']['joint_delta'][i] for i in
                     ['fixed','unit','condition','sharpness','mean_joint']],blue)
    d.set_xlim(-.12,.41)
    fig.text(.028,.057,'Joint uses scores, disagreement features and sharpness. Panel B uses first informative conflicts where the branches disagree.',fontsize=9.3,color=muted)
    fig.text(.028,.03,'Whiskers show paired 95% background-group intervals. Panel D averages five sizes. Known condition and mean by level require the degradation label.',fontsize=9.3,color=muted)
    fig.savefig(PAPER/'fusion.png',dpi=140,facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    draw()
