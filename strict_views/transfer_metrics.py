"""Design constants and fixed-cost paths shared by training and independent recount."""
import numpy as np

from .protocol import ROOT

SAVE = ROOT/'output/gate_transfer'
DOC = ROOT/'docs/gate_transfer'
TASKS = tuple((s,f) for s in (42,43,44) for f in range(3))
GATES = ('18_18','18_50','50_18','50_50')


def sweep(starts):
    """Cycle through ascending Z values within the same XY column, up to 40 m."""
    history = np.full((len(starts),6),-1,np.int32)
    history[:,0] = starts
    remaining = np.full(len(starts),40)
    for t in range(1,5):
        prev = history[:,t-1]
        step = np.where(prev%5==4,-4,1)
        cost = 10*np.abs(step)
        move = (prev>=0)&(cost<=remaining)
        history[move,t] = prev[move]+step[move]
        remaining[move] -= cost[move]
    return history
