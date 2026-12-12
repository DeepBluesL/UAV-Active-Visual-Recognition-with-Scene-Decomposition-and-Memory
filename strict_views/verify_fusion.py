"""Check the primary accuracy grids via a separate absolute-view replay."""
import argparse
import gzip
import json
import numpy as np

from .protocol import read, require, LABELS, HARD, bands
from .rq4 import PAPER as RQ4, STARTS, REGIMES, LEVELS, pairs, reference
from .adaptive_fusion import PAPER, OUT

N = len(STARTS)
RULES = ('fixed','adaptive','sharpness','joint','nested_fixed','nested_joint')


def decisions_for_fold(views,prob,g,logits,quality,omit,records):
    a,b = views
    lab = prob.argmax(1)
    u,v = lab[a],lab[b]
    x,y = logits[a],logits[b]
    r = np.arange(len(a))
    z = (x+y)/2
    d = z[r,v]-z[r,u]
    best = np.maximum(z[r,v],z[r,u])
    z[:,:omit] = -np.inf
    z[r,u],z[r,v] = -np.inf,-np.inf
    a0,b0 = x[r,v]-x[r,u],y[r,v]-y[r,u]
    p,q = prob[a,u],prob[b,v]
    design = np.stack([.5*(quality[a]+quality[b]),np.log1p(abs(g)),np.log1p(abs(d)),
                       best-z.max(1),.5*(p+q),np.tanh(.5*np.minimum(abs(g),abs(d))),
                       abs(a0-b0)/(1+abs(a0)+abs(b0)),np.where(d>=0,1.,-1.)*(q-p)]).astype(float)
    def choose(model,offset=0):
        if not isinstance(model,dict):
            return d>=0 if model=='V' else g.astype(float)+float(model)*d.astype(float)>=0
        total = np.full(len(a),model['coef'][0])
        for i,(m,s,c) in enumerate(zip(model['mu'],model['sd'],model['coef'][1:])):
            total += c*(design[i+offset]-m)/s
        return g+np.exp(np.clip(total,-20,20))*d>=0
    base,extra,nested = records
    return np.stack([choose(base['fixed']),choose(base['models']['adaptive'],1),
                     choose(extra['sharpness']),choose(extra['joint']),
                     choose(nested['fixed']),choose(nested['joint'])])


def trace(ids,labels,keys,actions):
    held = np.full((len(actions),len(ids)),-1,int)
    for i,frame in enumerate(ids.T):
        rows = np.flatnonzero((frame>=0)&(labels[frame]>=0)&~(ids[:,:i]==frame[:,None]).any(1))
        first = held[0,rows]<0
        held[:,rows[first]] = frame[rows[first]]
        rows = rows[~first]
        pair = held[:,rows]*N+frame[rows]
        index = np.searchsorted(keys,pair)
        require(np.array_equal(keys[index],pair),'Missing held pair')
        choose = actions[np.arange(len(actions))[:,None],index]
        held[:,rows] = np.where(choose,frame[rows],held[:,rows])
    return np.where(held<0,-1,labels[held])


def verify(folder):
    if folder==OUT:
        report = read(OUT/'results.json')
    else:
        with gzip.open(PAPER/'results.json.gz','rt',encoding='utf8') as file:
            report = json.load(file)
    models = [read(folder/(f+'.json'))['models'] for f in ('fits','quality','nested')]
    with np.load(folder/'sharpness.npz') as z:
        quality = z['sharpness']
    with np.load(RQ4/'evidence.npz') as z:
        scores = z['scores']
        gates = [z[f'g{t}'] for t in range(3)]
    histories,probs,_ = reference()
    truth = LABELS[STARTS//605]
    hard = np.isin(STARTS//605+1,HARD)&(truth!=0)
    groups = {'detail':range(5),'held_detail':[1,3],'masks':[5,6],'mixed':range(7,12)}
    levels = np.random.default_rng(20261212).integers(5,size=N)
    for omit,mode in enumerate(REGIMES):
        correct = np.zeros((12,len(RULES),3,3),int)
        for t in range(3):
            prob = probs[1][t]
            labels = np.where(prob.sum(1)>0,prob.argmax(1),-1)
            h = histories[0][t,hard]
            path = np.where(h<0,-1,np.searchsorted(STARTS,h))
            a,b = pairs(histories,t)
            mask = hard[a]&(labels[a]>=0)&(labels[b]>=0)
            a,b = a[mask],b[mask]
            keys = a*N+b
            allowed = (labels[a]!=labels[b])&(labels[a]>=omit)&(labels[b]>=omit)
            folds = [np.flatnonzero(allowed&bands('x',f)[1][STARTS[a]%605]) for f in range(3)]
            for s in range(3):
                val = gates[t][omit,1,s,mask]
                g = val[:,0]-val[:,1]
                for i in range(12):
                    level = i if i<len(LEVELS) else (levels+i-len(LEVELS))%5
                    logits = scores[omit,level,np.arange(N)]
                    sharp = quality[level,np.arange(N)]
                    ops = np.tile(g>=0,(len(RULES),1))
                    for f,ix in enumerate(folds):
                        key = f'{mode}_18_x{f}_{s+42}'
                        ops[:,ix] = decisions_for_fold((a[ix],b[ix]),prob,g[ix],logits,
                                                       sharp,omit,[m[key] for m in models])
                    pred = trace(path,labels,keys,ops)
                    correct[i,:,s,t] = (pred==truth[hard]).sum(1)
        ref = report[mode]['active18']['18to50']['hard_no_hatch']['conditions']
        for name,indices in groups.items():
            counts = correct[list(indices)].sum(0)
            total = len(indices)*hard.sum()
            for i,rule in enumerate(RULES):
                require(counts[i].sum()==round(ref[name]['accuracy'][rule]*total*9/100),
                        f'{name} {rule} count changed')
            for test,x,y,key in [('delta',1,0,'fixed'),('joint_delta',3,0,'fixed'),
                                 ('nested_delta',5,4,'nested_fixed')]:
                grid = (counts[x]-counts[y])*100/total
                require(np.allclose(grid,ref[name][test][key]['grid'],rtol=0,atol=1e-10),
                        'Source by target grid changed')
        print(mode,'five-level totals',dict(zip(RULES,correct[:5].sum((0,2,3)).tolist())))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--local',action='store_true')
    verify(OUT if parser.parse_args().local else PAPER)
