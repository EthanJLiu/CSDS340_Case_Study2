"""Compare two HAR classifiers on identical chronological splits.
Run from the repository root; uses CSV files directly, never ZIPs.
"""
import argparse
import hashlib
import importlib.util
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, confusion_matrix

SENSORS = ['Acc_x', 'Acc_y', 'Acc_z', 'Gyr_x', 'Gyr_y', 'Gyr_z']
LABELS = [1, 2, 3, 4]
NAMES = ['Resting', 'Walking', 'Running', 'Car']


def load_dataset(folder, number):
    suffix = f'_train_{number}.csv'
    x = np.stack([np.loadtxt(folder / (s + suffix), delimiter=',', ndmin=2)
                  for s in SENSORS], axis=2)
    y = np.loadtxt(folder / ('labels' + suffix), dtype=int, ndmin=1).ravel()
    if x.shape != (len(y), 60, 6):
        raise ValueError(f'Unexpected dataset shape: {x.shape}, {y.shape}')
    return x, y


def load_classifier(path, name):
    path = path.resolve()
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    print(f'{name}: {path} | SHA256 {hashlib.sha256(path.read_bytes()).hexdigest()[:16]}')
    return module.predict_test


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ethan', type=Path, default=Path('Ethan_Classify_activity.py'))
    parser.add_argument('--ha', type=Path, default=Path('Ha_Classify_activity.py'))
    parser.add_argument('--train1', type=Path, default=Path('Train_1'))
    parser.add_argument('--train2', type=Path, default=Path('Train_2'))
    parser.add_argument('--train1-only', action='store_true')
    parser.add_argument('--split', action='append', help='Run only named split(s); repeat for several')
    parser.add_argument('--out', type=Path, default=Path('comparison_results.csv'))
    args = parser.parse_args()
    models = {name: load_classifier(path, name) for name, path in
              [('Ethan', args.ethan), ('Ha', args.ha)]}
    x, y = load_dataset(args.train1, 1)
    if len(y) != 5211:
        raise ValueError('This protocol expects the original 5,211 Train_1 rows.')
    # Exact clean chronological comparisons in notebook Section 7.
    bounds = [
        ('forward_early', 0, 1000, 1000, 1700),
        ('forward_middle', 0, 1700, 1700, 2300),
        ('forward_late', 0, 2300, 2300, 2900),
        ('forward_last', 0, 2900, 2900, 3512),
        ('rolling_recent', 900, 2300, 2300, 2900),
        ('stale_training', 0, 1800, 2756, 3512),
        ('Ethan_1500_2500', 0, 1500, 1500, 2500),
        ('Ethan_2500_3512', 0, 2500, 2500, 3512),
        ('disclosed_suffix', 0, 3512, 3512, 5211),
        ('larger_training_4000', 0, 4000, 4000, 5211),
        ('larger_training_4500', 0, 4500, 4500, 5211),
    ]
    cases = [(name, 'Train_1', x[a:b], y[a:b], x[c:d], y[c:d])
             for name, a, b, c, d in bounds]
    if not args.train1_only:
        x2, y2 = load_dataset(args.train2, 2)
        if len(y2) != 2442:
            raise ValueError('This protocol expects the original 2,442 Train_2 rows.')
        cases.append(('full_train2', 'Train_2 full', x, y, x2, y2))
        for name, a, b in [('recent800', 800, 1600), ('recent1600', 1600, 2442)]:
            cases.append((name, 'Train_2 recent', np.concatenate((x, x2[:a])),
                          np.concatenate((y, y2[:a])), x2[a:b], y2[a:b]))
    if args.split:
        missing = set(args.split) - {c[0] for c in cases}
        if missing:
            parser.error(f'Unknown split(s): {sorted(missing)}')
        cases = [c for c in cases if c[0] in args.split]
    rows = []
    for split, group, train, labels, valid, truth in cases:
        for name, predict in models.items():
            start = perf_counter()
            pred = np.asarray(predict(train.copy(), labels.copy(), valid.copy())).ravel()
            if pred.shape != truth.shape or not np.isin(pred, LABELS).all():
                raise ValueError(f'{name} returned invalid predictions on {split}')
            # Use the same fixed four labels for both models on every split.
            micro = f1_score(truth, pred, average='micro')
            macro = f1_score(truth, pred, average='macro', labels=LABELS, zero_division=0)
            per_class = f1_score(truth, pred, average=None, labels=LABELS, zero_division=0)
            cm = confusion_matrix(truth, pred, labels=LABELS)
            row = dict(split=split, group=group, model=name, n_train=len(labels),
                       n_test=len(truth), micro_f1=micro, macro_f1=macro,
                       errors=int(np.count_nonzero(truth != pred)),
                       car_to_rest=int(cm[3, 0]), rest_to_walk=int(cm[0, 1]),
                       seconds=perf_counter()-start)
            row.update({f'f1_{n}': v for n, v in zip(NAMES, per_class)})
            row.update({f'support_{n}': int(v) for n, v in zip(NAMES, cm.sum(axis=1))})
            rows.append(row)
            print(f'{split:24s} {name:5s} micro={micro:.6f} macro={macro:.6f} errors={row["errors"]}', flush=True)
    results = pd.DataFrame(rows)
    results.to_csv(args.out, index=False)
    print('\nPaired results:')
    print(results.pivot(index='split', columns='model', values=['micro_f1', 'macro_f1', 'errors']).round(6).to_string())
    # Separate groups so full Train_2 does not dominate the Train_1 summary.
    print('\nDescriptive group summaries (overlapping splits are not independent):')
    print(results.groupby(['group', 'model'])[['micro_f1', 'macro_f1']].agg(['mean', 'min', 'std']).round(6).to_string())
    print(f'\nSaved per-class scores, support and error counts to {args.out}')


if __name__ == '__main__':
    main()
