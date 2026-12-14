"""Recount paired predictions without the GPU or torch."""
from pathlib import Path
import hashlib
import numpy as np
from strict_views.protocol import DOCS, LABELS, GRID, TEST, CLASSES, partition, require, bands, read
from map_baseline.environment import LEGAL, NEXT

HERE = Path(__file__).resolve().parent
NETWORKS = ('resnet50','convnext_tiny','swin_t','mobilenet_v3_small','v2/resnet50')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def moves(rows):
    pos = np.full(len(LABELS)*605,-1,int)
    pos[rows] = np.arange(len(rows))
    fold = sum(f*bands('x',f)[1] for f in range(3))
    x,act = np.nonzero(LEGAL[rows%605,:24])
    nxt = NEXT[rows[x]%605,act]
    y = pos[rows[x]//605*605+nxt]
    sel = (y>=0)&(fold[rows[x]%605]==fold[nxt])
    x,y = x[sel],y[sel]
    step = abs(GRID[rows[x]%605]-GRID[rows[y]%605])
    require(((step>0).sum(1)==1).all() and (step.max(1)<=40).all(),'Invalid move')
    require((rows[x]//605==rows[y]//605).all(),'Escaped scene')
    return x,y


def matrix(z,rows,scenes,a,b):
    def means(scores,ix):
        s = rows[ix]//605
        hits = scores.argmax(1)==LABELS[s]
        n = np.bincount(s,minlength=150)[scenes-1]
        require(n.min()>0,'Empty scene')
        return 100*np.bincount(s,weights=hits,minlength=150)[scenes-1]/n
    clean,center,corners = z
    ix = np.arange(len(rows))
    return dict(clean=means(clean,ix),center=means(center,ix),corners=means(corners,ix),
                pair_clean=means(clean[a]+clean[b],a),pair_mixed=means(clean[a]+center[b],a),
                pair_center=means(center[a]+center[b],a),pair_corners=means(corners[a]+corners[b],a),
                matched_clean=means(clean[a],a))


def report():
    scenes,_,bg = partition(read(DOCS/'context_edges.json'))
    mats = {}
    for name in NETWORKS:
        info = read(HERE/(name+'.json'))
        path = HERE/(name+'.npz')
        require(sha(path)==info['output'] and sha(HERE/'probe.py')==info['code']
                and sha(path.parent/'PLAN.md')==info['plan'],'Changed run')
        with np.load(path) as z:
            if not mats:
                rows = z['rows']
                require(np.all(np.diff(rows)>0) and np.isin(rows//605+1,scenes).all()
                        and not np.isin(rows//605+1,TEST).any(),'Invalid scenes')
                a,b = moves(rows)
            require(np.array_equal(rows,z['rows']) and np.isfinite(z['logits']).all(),'Input mismatch')
            mats[name] = matrix(z['logits'],rows,scenes,a,b)
    result = dict(views=len(rows),directed_pairs=len(a),scenes=scenes.tolist(),
                  scores={name:{k:x.tolist() for k,x in m.items()} for name,m in mats.items()})
    for tag,mask in [('all',scenes>0),('no_hatch',LABELS[scenes-1]!=0)]:
        groups,inv = np.unique(bg[scenes[mask]-1],return_inverse=True)
        count = len(groups)
        draws = np.random.default_rng(20261213).multinomial(count,np.full(count,1/count),10000)
        den = draws@np.bincount(inv)
        def effect(d):
            v = d[mask]
            vals = (draws@np.bincount(inv,weights=v))/den
            return dict(pp=float(v.mean()),ci=np.quantile(vals,[.025,.975]).tolist(),
                        better=int((v>0).sum()),worse=int((v<0).sum()))
        out = dict(n=int(mask.sum()),groups=count)
        for name,m in mats.items():
            v2 = mats['v2/resnet50']
            added = m['pair_mixed']-m['matched_clean']
            out[name] = dict(accuracy={k:float(x[mask].mean()) for k,x in m.items()},
                vs_r50={k:effect(x-mats['resnet50'][k]) for k,x in m.items()},
                vs_v2={k:effect(x-mats['v2/resnet50'][k]) for k,x in m.items()},
                vs_swin={k:effect(x-mats['swin_t'][k]) for k,x in m.items()},
                mixed_vs_clean=effect(added),
                added_vs_v2=effect(added-(v2['pair_mixed']-v2['matched_clean'])),
                mixed_by_class={c:float(m['pair_mixed'][mask&(LABELS[scenes-1]==i)].mean())
                                for i,c in enumerate(CLASSES) if (mask&(LABELS[scenes-1]==i)).any()})
            print(tag,name,np.round(list(out[name]['accuracy'].values()),3),
                  out[name]['vs_r50']['pair_mixed'])
        result[tag]=out
    require(result==read(HERE/'results.json'), 'Training pilot changed')
    print(len(rows),'views',len(a),'directed pairs')


if __name__=='__main__':
    report()
