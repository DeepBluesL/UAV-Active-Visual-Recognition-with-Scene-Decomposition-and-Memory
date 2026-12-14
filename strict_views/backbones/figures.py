"""Draw the report figures from the archived paired estimates, without raw images."""
import gzip
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch
from matplotlib.colors import LinearSegmentedColormap

from .common import MODELS, PAPER, bands, GRID

NAVY = '#15374a'
TEAL = '#007968'
BLUE = '#3b69a3'
RUST = '#c0562f'
GOLD = '#efc483'
LIGHT = '#dae5e9'
GREY = '#4b6676'
WHITE = '#ffffff'
POP = 'hard_no_hatch'
NAMES = ('ResNet50 V2', 'ConvNeXt-T', 'Swin-T', 'DINOv2-S')
plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':9, 'text.color':NAVY,
                     'axes.labelcolor':GREY, 'axes.edgecolor':LIGHT,
                     'xtick.color':GREY, 'ytick.color':GREY, 'axes.titlecolor':NAVY,
                     'axes.spines.top':False, 'axes.spines.right':False,
                     'axes.titleweight':'bold', 'axes.labelsize':9, 'axes.titlesize':10,
                     'xtick.major.size':0, 'ytick.major.size':0, 'axes.axisbelow':True})


def report(key):
    with gzip.open(PAPER / (key+'.json.gz'), 'rt', encoding='utf8') as f:
        return json.load(f)


def save(fig, name):
    dest = PAPER / 'figures'
    dest.mkdir(exist_ok=True)
    fig.savefig(dest / (name+'.png'), dpi=270, facecolor='white', metadata={'Software':'UEVAVD'})
    plt.close(fig)


def pipeline():
    fig, ax = plt.subplots(figsize=(7.35, 2.65))
    fig.subplots_adjust(left=.01, right=.99, top=.99, bottom=.01)
    ax.axis('off')
    ax.set(xlim=(0,100), ylim=(0,36))

    def node(x, y, w, h, head, desc, bg, color=NAVY):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.22,rounding_size=1',
                                    fc=bg, ec='none'))
        ax.text(x+w/2,y+h*.69,head,ha='center',va='center',size=8.8,weight='bold',color=color)
        ax.text(x+w/2,y+h*.31,desc,ha='center',va='center',size=8,color=color,linespacing=1.18)

    def arrow(a,b):
        ax.annotate('',xy=b,xytext=a,arrowprops=dict(arrowstyle='-|>',color=GREY,lw=1.1))

    node(0.5,12,20,12,'Current view','RGB image\n+ provided box',NAVY, WHITE)
    node(25,23,23,12,'Policy input','Original scene or\nSAM-based view','#e3edf7')
    node(53,23,23,12,'Controller','Frozen features\nwith optional GRU','#e3edf7')
    node(81,23,18.5,12,'Action','Move or stop','#e3edf7')
    node(25,1,23,12,'Target crop','Original pixels\ninside the box','#d9f1ea')
    node(53,1,23,12,'Recognition','Crop classifier\n+ evidence memory','#d9f1ea')
    node(81,1,18.5,12,'Decision','Vehicle label','#d9f1ea')
    arrow((20.5,21.5),(25,27))
    arrow((20.5,14.5),(25,9))
    for y in (7,29):
        arrow((48,y),(53,y))
        arrow((76,y),(81,y))
    ax.text(62,18,'Later experiments hold the visited views fixed.',ha='center',va='center',
            color=GREY,style='italic',fontsize=8.7)
    save(fig, 'pipeline')


def split():
    fig, ax = plt.subplots(figsize=(7.35, 2.27))
    fig.subplots_adjust(left=.105,right=.985,top=.78,bottom=.24)
    ax.set(xlim=(0,11), ylim=(0,3))
    ax.axis('off')
    for j, x in enumerate(np.unique(GRID[:, 0])):
        ax.text(j+.5,3.19,f'{x}',ha='center',va='bottom')
    for f in range(3):
        a, b = bands('x',f)
        y = 2-f
        ax.text(-.17,y+.5,f'Fold {f+1}',ha='right',va='center',weight='bold')
        for j, x in enumerate(np.unique(GRID[:, 0])):
            ix = np.flatnonzero(GRID[:, 0] == x)[0]
            color = TEAL if a[ix] else (BLUE if b[ix] else GOLD)
            ax.add_patch(Rectangle((j+.03,y+.04),.94,.92,color=color,lw=0))
            ax.text(j+.5,y+.5,('Fit' if a[ix] else 'Test' if b[ix] else 'Gap'),
                    ha='center',va='center',color=NAVY if color == GOLD else WHITE,fontsize=8)
    ax.text(5.5,-.64,'X position in metres   /   55 viewpoints per column and scene',
            ha='center',va='center',color=GREY)
    save(fig,'split')


def forest():
    tab = report('endpoints')
    cells = [
        ('Primary comparison', 'all_train','native','active18','18to50',POP),
        ('224-pixel resampling','all_train','224','active18','18to50',POP),
        ('ResNet50 controller','all_train','native','active50','18to50',POP),
        ('Vertical paths','all_train','native','vertical','18to50',POP),
        ('Reverse transfer','all_train','native','active18','50to18',POP),
        ('Hard, all five classes','all_train','native','active18','18to50','hard_all'),
        ('Simple, no Hatchback','all_train','native','active18','18to50','simple_no_hatch'),
        ('Also omit in fitting','omit_hatch_train','native','active18','18to50',POP)]
    fig, ax = plt.subplots(figsize=(7.35, 3.))
    fig.subplots_adjust(left=.278,right=.955,top=.97,bottom=.19)
    ax.axvspan(-.32,.86,ymin=.874,ymax=1,color='#e7f4f1',lw=0)
    ax.axvline(0,c=GREY,ls='--',lw=.9)
    ax.set(yticks=range(len(cells)),yticklabels=[z[0] for z in cells],
           ylim=(len(cells)-.5,-.5),xlim=(-.32,.86),
           xlabel='ConvNeXt-Tiny minus ResNet50 V2 (percentage points)')
    ax.grid(axis='x',c=LIGHT,lw=.55)
    ax.spines['left'].set_visible(False)
    for i,(_,mode,s,p,d,t) in enumerate(cells):
        row = tab[mode][s][p][d][t]['masks']['convnext']['delta']['vs_v2']
        x, (lo, hi) = row['pct'], row['ci']
        col = TEAL if not i else BLUE
        ax.errorbar(x,i,xerr=[[x-lo],[hi-x]],capsize=3,lw=1.7,fmt='o',color=col,ms=5)
        ax.text(hi+.025,i,f'{x:+.2f}',va='center',fontsize=8.4,color=col)
    save(fig,'forest')


def matrix():
    data = report('crossed')['common']
    fig, axes = plt.subplots(1,2,figsize=(7.35,2.95))
    fig.subplots_adjust(left=.177,right=.992,top=.805,bottom=.19,wspace=.12)
    cmap = LinearSegmentedColormap.from_list('degrees',['#fce5dc','#edf4f7','#a0d4c9','#006658'])
    for j,(ax,key) in enumerate(zip(axes, ('clean','masks'))):
        x = np.array([[data[t]['active18'][POP][v][key]['unit'] for v in MODELS] for t in MODELS])
        ax.imshow(x,cmap=cmap,vmin=80,vmax=92,aspect='auto')
        ax.set(xticks=np.arange(4),xticklabels=['V2','Conv.','Swin','DINO'],yticks=np.arange(4),
               yticklabels=NAMES if not j else ['']*4)
        ax.set_title(('Clean verifier','Two masks, averaged')[j],pad=10)
        for i in range(4):
            for l in range(4):
                ax.text(l,i,f'{x[i,l]:.2f}',weight='bold',va='center',ha='center',
                        color=WHITE if x[i,l] > 89.8 else NAVY,fontsize=9)
        for edge in ax.spines.values():
            edge.set_visible(False)
    fig.text(.585,.026,'Frozen verifier (columns)',ha='center',color=GREY)
    fig.text(.018,.505,'Upstream',rotation=90,va='center',ha='center',color=GREY)
    save(fig,'matrix')


def width():
    data = report('extension')
    fig, axes = plt.subplots(1,2,figsize=(7.35,3.05))
    fig.subplots_adjust(left=.075,right=.98,bottom=.30,top=.85,wspace=.23)
    for j,(ax,key) in enumerate(zip(axes,('r50','swin'))):
        tab = list(data[key]['convnext']['top_k'].values())
        ax.set(xticks=range(1,6),xlabel='Labels retained per view',ylim=(81,101.7),
               yticks=(82,86,90,94,98))
        ax.grid(axis='y',color=LIGHT)
        ax.set_title(('Historical ResNet50','Common-recipe Swin-T')[j],pad=8)
        for k,c,m in [('coverage',BLUE,'s'),('accuracy',TEAL,'o')]:
            y = [a[k] for a in tab]
            ax.plot(range(1,6),y,marker=m,c=c,lw=1.7,ms=4.5,label=k.capitalize()+' (%)')
    fig.legend(*axes[0].get_legend_handles_labels(), loc='lower center', ncol=2, frameon=False)
    save(fig, 'width')


def stress():
    table = report('stress')['swin']['convnext']['active18']
    fig, axes = plt.subplots(1,3,figsize=(7.35,2.8))
    fig.subplots_adjust(left=.07,right=.985,bottom=.25,top=.81,wspace=.105)
    series = [('equal','Equal sum',BLUE,'o'), ('quality','Learned',RUST,'^'),
              ('relative','Relative sharpness',TEAL,'s')]
    for j, (ax, tag, label) in enumerate(zip(axes, ('verifier','upstream','both'),
                                            ('Verifier only','Upstream only','Both inputs'))):
        keys = ['clean',*[f'{tag}_{s}' for s in (64,32,16,8)]]
        ax.set(xticks=range(5),xticklabels=['128','64','32','16','8'],ylim=(0,101),yticks=range(0,101,20))
        ax.set_title(label,pad=8)
        if j:
            ax.set_yticklabels([])
        for key, name, col, mark in series:
            y = [table[k][POP]['accuracy'][key] for k in keys]
            ax.plot(range(5), y, marker=mark, color=col,lw=1.5,ms=4.1,label=name,
                    ls='--' if key=='relative' else '-')
        ax.grid(axis='y', color=LIGHT, lw=.8)
    fig.legend(*axes[0].get_legend_handles_labels(), loc='lower center', ncol=3, frameon=False)
    save(fig, 'stress')


def resolution():
    data = report('resolution')['swin']['convnext']
    keys = ['clean', 'both_64', 'both_32', 'both_16', 'both_8']
    fig, ax = plt.subplots(figsize=(7.35, 2.20))
    fig.subplots_adjust(left=.09,right=.97,bottom=.29,top=.935)
    ax.set(xticks=range(5),xticklabels=['128','64','32','16','8'],
           yticks=range(20,101,20),ylim=(13,103),ylabel='Accuracy (%)')
    ax.grid(axis='y',color=LIGHT)
    for key, label, col in [('original','Clean training',BLUE),('augmented','Mixed detail',TEAL)]:
        values = np.array([data[k][POP]['accuracy'][key] for k in keys])
        ax.plot(range(5),values,'o-',color=col,ms=5,lw=1.8,label=label)
        if key=='augmented':
            ax.scatter([1,3],values[[1,3]],s=33,ec=TEAL,lw=1.7,fc=WHITE,zorder=5)
    fig.legend(*ax.get_legend_handles_labels(),loc='lower center',ncol=2,frameon=False)
    save(fig,'resolution')


if __name__ == '__main__':
    pipeline()
    split()
    forest()
    matrix()
    width()
    stress()
    resolution()
