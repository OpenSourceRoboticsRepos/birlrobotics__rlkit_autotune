"""Summarize RIG Visual Push runs written by rig_push_compare.py.

Usage: python summarize.py <out_dir> [last_k]
For every <variant>_s<seed>/progress.csv prints the evaluation distances (final step of each
evaluation path) averaged over the last k epochs, and the per-epoch hyperparameters chosen
(gradient updates, exploration steps, replay buffer size), then a mean over seeds per variant.
"""
import collections
import glob
import os
import sys

import pandas as pd

METRICS = [
    ('image_dist', 'evaluation/env_infos/final/image_dist Mean'),
    ('puck_dist', 'evaluation/env_infos/final/puck_distance Mean'),
    ('hand_dist', 'evaluation/env_infos/final/hand_distance Mean'),
    ('hand_puck', 'evaluation/env_infos/final/hand_and_puck_distance Mean'),
]
HYPER = [
    ('N_theta', 'Numbers of Gradients Updates'),
    ('N_e', 'Exploration Steps'),
    ('N_b', 'The Size of Replay Buffer'),
]


def main():
    out = sys.argv[1]
    last_k = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    per_variant = collections.defaultdict(list)
    for path in sorted(glob.glob(os.path.join(out, '*_s*', 'progress.csv'))):
        name = os.path.basename(os.path.dirname(path))
        df = pd.read_csv(path)
        if df.empty:
            continue
        row = {'epochs': len(df)}
        for short, col in METRICS + HYPER:
            if col in df:
                row[short] = df[col].tail(last_k).mean()
        for short, col in HYPER:
            if col in df:
                row[short + '_sum'] = df[col].sum()
        per_variant[name.rsplit('_s', 1)[0]].append(row)
        print(name, ' '.join('{}={:.4g}'.format(k, v) for k, v in row.items()))
    print('--- mean over seeds (metrics averaged over the last {} epochs) ---'.format(last_k))
    for variant, rows in sorted(per_variant.items()):
        df = pd.DataFrame(rows)
        print(variant, 'seeds={}'.format(len(rows)),
              ' '.join('{}={:.4g}+-{:.2g}'.format(c, df[c].mean(), df[c].std() if len(df) > 1 else 0)
                       for c in df.columns))


if __name__ == '__main__':
    main()
