"""NumPy-only recount of both studies. No dataset, cache, PyTorch or GPU needed."""
import argparse
import json
from pathlib import Path

from .protocol import DOCS, OUT, ROOT, TEST, read, digest, require, write, partition
from .summarize import summarize
from .walk_packet import summarize_walks


def recount(folder):
    fits, active = (read(folder/k) for k in ('fits.json','active_fits.json'))
    split = read(folder/'split.json')
    require(fits['inputs']['split_sha256']==active['identity']['split']==digest(folder/'split.json'),
            'Mismatched split')
    require(split['protocol_sha256']==digest(DOCS/'PROTOCOL.md') and
            split['context_sha256']==digest(DOCS/'context_edges.json') and
            split['source_sha256']==digest(DOCS/'sources.json'),'Changed split inputs')
    fit, excluded, groups = partition(read(DOCS/'context_edges.json'))
    require(fit.tolist()==split['training_scenes']==active['identity']['training'] and
            excluded.tolist()==split['quarantine'] and groups.tolist()==split['component_by_scene']
            and not set(groups[fit-1]) & set(groups[TEST-1]), 'Overlapping test group')
    require(digest(folder/'predictions.npz')==fits['packet_sha256'] and
            digest(folder/'walks.npz')==active['packet_sha256'], 'Altered packet')
    require(len(fits['fits'])==15 and len(active['runs'])==12 and
            all(row['label_replay'] for row in active['runs'].values()),'Incomplete experiment')
    verifier = {'strict_views/'+k:v for k,v in active['verifier'].items()}
    for filename, expected in {**active['identity']['code'], **verifier,
                               'strict_views/packet.py':fits['packet_code'],
                               'strict_views/summarize.py':fits['summary_code']}.items():
        require(digest(ROOT/filename)==expected,f'Code has changed since this run: {filename}')
    for name, row in fits['fits'].items():
        entry = row['identity']
        require(entry['plan_sha256']==active['identity']['split'] and
                entry['mask'] in split['folds'] and
                name==f"{entry['axis']}{entry['fold']}_{entry['seed']}", 'Bad training manifest')
        if entry['axis']!='matched':
            require(row['sha256']['upstream.pt']==active['identity']['upstream'][name],
                    'Classifier mismatch')
    checks = {}
    for filename,packet,fn in [('results.json','predictions.npz',summarize),
                               ('active_results.json','walks.npz',summarize_walks)]:
        actual = fn(folder/packet)
        require(json.loads(json.dumps(actual,allow_nan=False))==read(folder/filename),
                f'Recount disagrees with {filename}')
        checks[filename] = digest(folder/filename)
    return {'matched':checks,'training_scenes':len(fit),'quarantine':len(excluded),
            'verified_paths':actual['verified_records']}


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder',type=Path,default=DOCS)
    args = parser.parse_args()
    result = recount(args.folder)
    write(OUT/'recount_checked.json',result)
    print(result)
