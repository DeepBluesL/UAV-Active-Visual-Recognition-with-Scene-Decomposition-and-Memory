"""Pre-specified terminal contrasts. The primary table includes stopped starts."""
import argparse
import gzip
import json
import numpy as np

from .common import OUT, PAPER, MODELS, V1, require
from .data import Study, TRUTH, REGIMES, save_or_compare
from .replay import verifier_replays, RULES
from .metrics import populations, SETS, compare, interaction, take
from ..adaptive_fusion import PAPER as BASE


def summarize(pred,sample,full):
    hits = {name:{key:x==TRUTH for key,x in methods.items()} for name,methods in pred.items()}
    # Average within paired starts first. Aggregate rates are also convenient for the tables.
    rates = {name:{k:100*x[:,:,sample.mask].mean((1,2)) for k,x in hit.items()}
             for name,hit in hits.items()}
    result = {}
    for condition,ix in SETS.items():
        row = {}
        exhaustive = full and condition in ('masks','clean','center','corners','detail')
        for name,hit in hits.items():
            accuracy = {k:float(y[list(ix)].mean()) for k,y in rates[name].items()}
            delta = {}
            if condition in ('masks','clean') or full:
                def diff(k,other,j):
                    return compare(take(hit[k],ix),take(hits[other][j],ix),sample,
                                   detail=exhaustive and k=='unit' and other=='r50v2')
                if name!='r50v2':
                    delta['vs_v2'] = diff('unit','r50v2','unit')
                delta['vs_gate'] = diff('unit',name,'gate')
                delta['vs_verifier'] = diff('unit',name,'verifier')
                delta['joint_vs_unit'] = diff('joint',name,'unit')
                if exhaustive:
                    delta['joint_vs_fixed'] = diff('joint',name,'fixed')
                    delta['joint_vs_scores'] = diff('joint',name,'adaptive')
                    delta['fixed_vs_unit'] = diff('fixed',name,'unit')
                    if name!='r50v2':
                        delta['verifier_vs_v2'] = diff('verifier','r50v2','verifier')
                        delta['joint_vs_v2'] = diff('joint','r50v2','joint')
                        delta['gate_gain_change'] = interaction(
                            take(hit['unit'],ix),take(hit['verifier'],ix),
                            take(hits['r50v2']['unit'],ix),take(hits['r50v2']['verifier'],ix),sample)
                    if V1 in hits and name!=V1:
                        delta['vs_v1'] = diff('unit',V1,'unit')
            row[name] = dict(accuracy=accuracy,delta=delta)
        result[condition] = row
    return result


def run(study):
    with gzip.open(BASE/'results.json.gz','rt',encoding='utf8') as stream:
        previous = json.load(stream)
    samples = populations()
    record = {}
    for mode,scale,policy,direction,pred in verifier_replays(study):
        block = record.setdefault(mode,{}).setdefault(scale,{}).setdefault(policy,{})
        details = block[direction] = {}
        for tag,sample in samples.items():
            if mode==REGIMES[1] and tag.endswith('_all'):
                continue
            rows = summarize(pred,sample,tag=='hard_no_hatch')
            details[tag] = rows
            if scale=='native' and tag!='simple_all':
                ref = previous[mode][policy][direction][tag]['conditions']
                for key in ('masks','center','corners','detail'):
                    for new,old in zip(RULES,('gate','verifier','unit','nested_fixed',
                                             'nested_scores','nested_joint')):
                        require(abs(rows[key][V1]['accuracy'][new]-ref[key]['accuracy'][old])<1e-8,
                                f'Changed historical baseline {key} {new}')
        main = details['hard_no_hatch']['masks']
        d = main['convnext']['delta']['vs_v2']
        print(mode,scale,policy,direction,[round(main[k]['accuracy']['unit'],3) for k in MODELS],
              'ConvNeXt vs V2',round(d['pct'],3),np.round(d['ci'],3),flush=True)
    return record


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--local',action='store_true')
    local = parser.parse_args().local
    save_or_compare(run(Study(local)),'endpoints',local)
