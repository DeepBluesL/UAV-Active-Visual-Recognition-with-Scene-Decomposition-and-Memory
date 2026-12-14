"""Compact CSV views of the published arrays. All rates are percentages, effects are points."""
import argparse
import csv
import io
from .common import PAPER, OUT, MODELS, read, require
from .verify import dataset

MAIN = 'hard_no_hatch'
NAMES = dict(r50v2='ResNet50 V2', convnext='ConvNeXt-Tiny', swin='Swin-T', dino='DINOv2 ViT-S/14',
             v1='ResNet50 V1', r50='Historical ResNet50', r18='Historical ResNet18')


def contrast(row):
    if not row:
        return dict(change_pp='', lower_95='', upper_95='', corrected='', harmed='', judgements='')
    return dict(change_pp=row['pct'], lower_95=row['ci'][0], upper_95=row['ci'][1],
                corrected=row['rescued'], harmed=row['harmed'], judgements=row['decisions'])


def verifiers(folder):
    for train, scales in dataset(folder, 'endpoints').items():
        for scale, policies in scales.items():
            for policy, directions in policies.items():
                for direction, samples in directions.items():
                    for pop, conditions in samples.items():
                        for condition, models in conditions.items():
                            if pop != MAIN and condition not in ('clean', 'masks'):
                                continue
                            for name, cell in models.items():
                                yield dict(train=train, scale=scale, path=policy, transfer=direction,
                                           population=pop, condition=condition, encoder=NAMES[name],
                                           **cell['accuracy'], baseline='unit with ResNet50 V2',
                                           **contrast(cell['delta'].get('vs_v2')))


def classes(folder):
    for recipe, targets in dataset(folder, 'crossed').items():
        for target, policies in targets.items():
            for policy, samples in policies.items():
                for pop, data in samples.items():
                    a = data['path']
                    for k in MODELS:
                        h = data[k]
                        yield dict(recipe=recipe, target=NAMES[target], path=policy, population=pop,
                                   starts=a['n'], conflicts=a['conflicts'], covered=a['available'],
                                   ceiling=a['ceiling'], initial=a['initial'], latest=a['latest'],
                                   mean_probability=a['mean_upstream'], gate=a['gate'],
                                   verifier=NAMES[k], clean_unit=h['clean']['unit'],
                                   masked_unit=h['masks']['unit'], clean_verifier=h['clean']['verifier'],
                                   masks_verifier=h['masks']['verifier'],
                                   baseline='clean unit with V2 upstream and same verifier',
                                   **contrast(h['clean'].get('vs_v2_target')))


def width(folder):
    for target, models in dataset(folder, 'extension').items():
        for name, record in models.items():
            for k, cell in record['top_k'].items():
                yield dict(target=NAMES[target], verifier=NAMES[name], k=k, available=cell['available'],
                           coverage=cell['coverage'], mean_size=cell['mean_size'], accuracy=cell['accuracy'],
                           baseline='top 1', **contrast(cell['vs_one']))


def five(folder):
    for target, models in dataset(folder, 'extension').items():
        for name, record in models.items():
            for path, pops in record.items():
                if path == 'top_k':
                    continue
                for tag, levels in pops.items():
                    for key, cell in levels.items():
                        yield dict(target=NAMES[target], verifier=NAMES[name], path=path, population=tag,
                                   condition=key, **cell['accuracy'], effect='quality minus equal',
                                   **contrast(cell['delta']['quality_vs_equal']))


def stress(folder):
    for target, verifiers in dataset(folder, 'stress').items():
        if target == 'relative_weights':
            continue
        for verifier, policies in verifiers.items():
            for policy, conditions in policies.items():
                for key, cells in conditions.items():
                    for tag, row in cells.items():
                        yield dict(target=NAMES[target], verifier=NAMES[verifier], path=policy,
                                   population=tag, condition=key, **row['accuracy'],
                                   effect='relative minus equal', **contrast(row['delta']['relative_vs_equal']))


def resolution(folder):
    for target, verifiers in dataset(folder, 'resolution').items():
        for verifier, conditions in verifiers.items():
            for key, cells in conditions.items():
                for tag, row in cells.items():
                    yield dict(target=NAMES[target], verifier=NAMES[verifier], population=tag, condition=key,
                               **row['accuracy'], effect='augmented minus original',
                               **contrast(row['delta']['augmented_vs_original']))


def hardware(folder):
    for name, record in read(folder / 'fits.json')['models'].items():
        model, scale = name.split('_')
        log = record['embedding']
        yield dict(encoder=NAMES[model], input=scale, side=log['signature']['size'], **log['profile'])


def output(folder, write=False):
    dest = folder / 'tables'
    if write:
        dest.mkdir(exist_ok=True)
    for fn in (verifiers, classes, width, five, stress, resolution, hardware):
        rows = list(fn(folder))
        stream = io.StringIO()
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        for row in rows:
            writer.writerow({k: f'{v:.6f}' if isinstance(v, float) else v for k,v in row.items()})
        path = dest / (fn.__name__ + '.csv')
        text = stream.getvalue().encode()
        if write:
            path.write_bytes(text)
        else:
            require(path.read_bytes() == text, 'Regenerate changed table ' + path.name)
        print(path.name, len(rows), 'data rows')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--write', action='store_true')
    parser.add_argument('--local', action='store_true')
    args = parser.parse_args()
    output(OUT if args.local else PAPER, args.write or args.local)
