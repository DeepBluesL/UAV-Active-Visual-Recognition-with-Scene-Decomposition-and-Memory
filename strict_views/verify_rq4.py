"""Recount RQ4 on hard active18 trajectories by tracking absolute held view IDs."""
import argparse
import numpy as np

from .protocol import HARD, LABELS, bands, read, digest, require
from .rq4 import OUT, PAPER, REGIMES, STARTS, pairs, reference


def recount(ids, labels, truth, keys, gate, scores, ratio, omit):
    # Rows are G, then V for every condition, then F for every condition.
    n = len(scores)
    held = np.full((1+2*n,len(ids)),-1,int)
    initial = np.full_like(held,-1)
    first = np.full(len(ids),-1,int)
    conflict = np.zeros(len(ids),bool)
    eligible = np.zeros(len(ids),bool)
    for i,frame in enumerate(ids.T):
        visible = (frame>=0)&(labels[frame]>=0)&~(ids[:,:i]==frame[:,None]).any(1)
        start = visible & (first<0)
        first[start] = labels[frame[start]]
        held[:,start] = frame[start]
        rows = np.flatnonzero(visible & ~start)
        if not rows.size:
            continue
        new,old = frame[rows],held[:,rows]
        a,b = labels[old],labels[new]
        index = old*len(STARTS)+new
        pos = np.searchsorted(keys,index)
        require(np.array_equal(keys[pos],index),'Unknown pair')
        accept,keep = gate[pos].transpose(2,0,1)
        move = accept>=keep
        # Recompute only the chosen pairs from individual held and new frame scores.
        for offset in (1,n+1):
            m = slice(offset,offset+n)
            level = np.arange(n)[:,None]
            old_view,old_class = old[m],a[m]
            d = ((scores[level,old_view,b]+scores[level,new,b])*.5 -
                 (scores[level,old_view,old_class]+scores[level,new,old_class])*.5)
            use = (old_class!=b)&(old_class>=omit)&(b>=omit)
            choose = d>=0 if offset==1 else accept[m]+d*ratio[level,new]>=keep[m]
            move[m] = np.where(use,choose,move[m])
        held[:,rows] = np.where(move,new,old)
        hit = rows[(first[rows]!=b)&~conflict[rows]]
        conflict[hit] = True
        y,z = first[hit],labels[frame[hit]]
        eligible[hit] = (y>=omit)&(z>=omit)&((y==truth[hit])|(z==truth[hit]))
        initial[:,hit] = labels[held[:,hit]]
    final = np.where(held<0,-1,labels[held])
    return (final==truth).sum(1),(initial[:,eligible]==truth[eligible]).sum(1),eligible.sum()


def check(record,counts,den,levels):
    n = len(levels)
    require(record['n']==den.sum(),'Sample size differs')
    expected = [record['gate']]+[record['levels'][str(v)][m] for m in ('v','f') for v in levels]
    require(np.array_equal(counts.sum((1,2)),np.rint(np.array(expected)*3*den.sum()/100)),
            'Count changed')
    gains = counts[n+1:]-counts[1:n+1]
    diff = gains[levels.index(16)]-gains[levels.index(128)]
    require(np.allclose(100*diff/den,record['primary']['grid'],atol=1e-10,rtol=0),
            'Seed interaction differs')


def verify(folder):
    log,report = read(folder/'manifest.json'),read(folder/'results.json')
    require(log['sha256']==digest(folder/'evidence.npz'),'Wrong evidence')
    levels = log['levels']
    with np.load(folder/'evidence.npz') as z:
        scores,gates = z['scores'],[z[f'g{i}'] for i in range(3)]
    paths,probs,_ = reference()
    ab = [pairs(paths,t) for t in range(3)]
    truth = LABELS[STARTS//605]
    mask = np.isin(STARTS//605+1,HARD)&(truth!=0)
    for omit,mode in enumerate(REGIMES):
        ratio = np.zeros((len(levels),len(STARTS)),np.float32)
        for f in range(3):
            beta = np.array(log['calibration'][f'{mode}_x{f}']['beta'])
            ratio[:,bands('x',f)[1][STARTS%605]] = (beta/beta[0])[:,None]
        require((ratio>0).all(),'Missing fold')
        full = np.zeros((1+2*len(levels),3,3),int)
        early = np.zeros_like(full)
        den = np.zeros(3,int)
        for t,(a,b) in enumerate(ab):
            p,h = probs[1][t],paths[0][t,mask]
            lab = np.where(p.sum(1)>0,p.argmax(1),-1)
            ids = np.where(h<0,-1,np.searchsorted(STARTS,h))
            for s in range(3):
                full[:,s,t],early[:,s,t],den[t] = recount(
                    ids,lab,truth[mask],a*len(STARTS)+b,gates[t][omit,1,s],scores[omit],ratio,omit)
        rec = report[mode]['active18']['18to50']['hard_no_hatch']
        check(rec,full,np.full(3,mask.sum()),levels)
        check(rec['first'],early,den,levels)
        print(mode,'matched',full.sum((1,2)).tolist(),'first conflict n',den.sum())


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--local',action='store_true')
    verify(OUT if parser.parse_args().local else PAPER)
