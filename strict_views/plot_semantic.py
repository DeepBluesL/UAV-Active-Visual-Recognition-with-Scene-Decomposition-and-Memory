"""Paired endpoints and exploratory first-conflict controls."""
import gzip
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from .semantic_evidence import PAPER
from .protocol import read

INK,BLUE,TEAL,NOTE = '#132D46','#20589B','#08776B','#556677'


def panel(ax,title,note,rows,limits,ticks,decimals=2):
    ax.text(0,1.24,title,transform=ax.transAxes,color=INK,fontsize=13,weight='bold')
    ax.text(0,1.08,note,transform=ax.transAxes,color=NOTE,fontsize=10)
    ax.set_xlim(*limits)
    ax.set_ylim(-.6,len(rows)-.4)
    ax.set_xticks(ticks)
    ax.set_yticks(range(len(rows)),[r[0] for r in reversed(rows)])
    ax.tick_params(length=0,pad=8,labelcolor=INK)
    ax.grid(axis='x',color='#DFE6ED',linewidth=.8)
    ax.axvline(0,color=NOTE,lw=1)
    ax.spines[:].set_visible(False)
    for i,(_,result,color) in enumerate(reversed(rows)):
        v = result['pct']
        if 'ci' in result:
            lo,hi = result['ci']
            ax.plot([lo,hi],[i,i],lw=2,color=color,solid_capstyle='round')
        else:
            ax.plot([limits[0],v],[i,i],lw=5,color='#DFE6ED',solid_capstyle='butt')
        ax.scatter(v,i,s=60,c=color,edgecolors='white',zorder=4)
        value = f'{v:+.{decimals}f}' if 'ci' in result else f'{v:.2f}%'
        ax.text(1.04,i,value,va='center',color=color,weight='bold',transform=ax.get_yaxis_transform())


def plot():
    with gzip.open(PAPER/'results.json.gz','rt',encoding='utf8') as file:
        r = json.load(file)['all_train']['active18']['18to50']['hard_no_hatch']
    d = r['results']['masks']['delta']
    f = r['first']['one_masked']
    p = read(PAPER/'view_probe.json')['all_train']['active18']
    x = p['18to50']
    fig,axes = plt.subplots(2,2,figsize=(13.4,7.6))
    fig.subplots_adjust(left=.163,right=.923,bottom=.149,top=.761,hspace=1.17,wspace=1.10)
    fig.text(.04,.932,'Does a clearer view make a better decision?',color=INK,weight='bold',fontsize=21)
    fig.text(.04,.881,'UEVAVD   /   Hard scenes without Hatchback at evaluation   /   18 → 50   /   Active-18 paths unless specified',
             color=NOTE,fontsize=11)
    panel(axes[0,0],'A    Final accuracy under occlusion','Extended model minus control (pp)',[
        ('vs. base',d['SVC_vs_base'],BLUE),('vs. unit sum',d['SVC_vs_unit'],BLUE),
        ('Augmented vs. base¹',d['aug_SVC_vs_aug_base'],TEAL),
        ('Augmented vs. sum',d['aug_SVC_vs_unit'],TEAL)],(-.49,.14),[-.4,-.3,-.2,-.1,0,.1],3)
    panel(axes[0,1],'B    First conflict with one mask','Accuracy at the same binary choice (%)',[
        ('Masked view',dict(pct=f['masked_vote']),BLUE),
        ('Clear view',dict(pct=f['clean_vote']),BLUE),
        ('Mean of both',dict(pct=f['accuracy']['verifier']),TEAL),
        ('Gate + mean',dict(pct=f['accuracy']['unit']),TEAL)],(60,96),[60,70,80,90])
    panel(axes[1,0],'C    Which view was masked?','Clear view minus mean of both (pp)',[
        ('Old view masked',x['old_masked']['clean']['delta'],BLUE),
        ('New view masked',x['new_masked']['clean']['delta'],BLUE),
        ('Both assignments',x['one_masked']['clean']['delta'],BLUE),
        ('After adding gate',x['one_masked']['gate_clean']['delta'],TEAL)],(-10,11.5),[-10,-5,0,5,10])
    panel(axes[1,1],'D    Active vs. vertical paths','Difference in mask-position effects² (pp)',[
        ('Shared starts',x['matched_vertical']['common']['verifier']['delta'],BLUE),
        ('+ same proposals',x['matched_vertical']['pair']['verifier']['delta'],BLUE),
        ('+ step and memory',x['matched_vertical']['step_memory']['verifier']['delta'],BLUE),
        ('Full match, 50 → 18',p['50to18']['matched_vertical']['step_memory']['verifier']['delta'],TEAL)],
        (-5.5,11),[-5,0,5,10])
    fig.text(.04,.052,'Lines show paired 95% background bootstrap intervals.   ¹ Both models trained with random masks.',
             fontsize=10,color=NOTE)
    fig.text(.04,.023,'² For each path, subtract the new-masked contrast in C from the old-masked contrast. Compare paths on matched starts.',
             fontsize=10,color=NOTE)
    fig.savefig(PAPER/'paired.png',dpi=130)
    plt.close(fig)


if __name__=='__main__':
    plot()
