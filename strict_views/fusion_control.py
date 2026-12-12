"""Non-deployable reference. Assign the training mean for the known condition."""
from pathlib import Path
import numpy as np
from .protocol import read, write, require, digest, bands
from .adaptive_fusion import OUT, PAPER
from .rq4 import REGIMES, STARTS, LEVELS
from .reliability import cohort


def collect_means():
    from .fusion_oof import init, CACHE, ids_for
    from .fusion_quality import collect
    scenes,_,_ = init()
    pixels = np.load(CACHE/'clean.npy',mmap_mode='r')
    visible = np.load(CACHE/'boxes.npy')[0].reshape(-1,4).any(1)
    ids = ids_for(scenes,np.ones(605,bool))
    values = collect(ids[visible[ids]],LEVELS,pixels)
    table = {}
    for omit,mode in enumerate(REGIMES):
        for f in range(3):
            ids = ids_for(cohort(omit)[0],bands('x',f)[0])
            rows = ids[visible[ids]]
            table[f'{mode}_x{f}'] = dict(n=len(rows),means=values[:,rows].mean(1,dtype=float).tolist())
    write(OUT/'means.json',dict(entries=table,source=digest(OUT/'quality.json'),
          plan=digest(PAPER/'CONTROL.md'),code=digest(Path(__file__))))


def means(folder,mode):
    log = read(folder/'means.json')
    require(log['source']==digest(folder/'quality.json') and log['plan']==digest(PAPER/'CONTROL.md')
            and log['code']==digest(Path(__file__)),'Changed mean control')
    values = np.full((len(LEVELS),len(STARTS)),np.nan)
    for f in range(3):
        entry = log['entries'][f'{mode}_x{f}']
        values[:,bands('x',f)[1][STARTS%605]] = np.asarray(entry['means'])[:,None]
    require(np.isfinite(values).all(),'Mean control missing')
    return values


if __name__=='__main__':
    collect_means()
