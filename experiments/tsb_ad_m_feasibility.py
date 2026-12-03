"""One-off analysis: which TSB-AD-M entities admit a chronological
real-label train/test split, and a source-stratified sample of them.
Not part of the runtime pipeline -- its only output is
experiments/tsb_ad_m_real_label_entities.json.

Feasibility criterion, applied to each entity's raw (non-downsampled)
label column:
  - >=2 disjoint anomaly segments in the post-train_end (test) portion
  - a cut point between two consecutive segments such that both halves
    have >= MIN_HALF_RAW raw samples (so downsampling by 10 --
    experiments/run_experiment.py's convention -- still leaves each half
    a workable length)
  - the benchmark's own recommended train_end is itself anomaly-free
    ("admits split" and "anomaly-free train" are independent criteria)

Usage:
    python experiments/tsb_ad_m_feasibility.py [--out PATH]

The TSB-AD-M CSV files are read from <dataset_path>/TSB-AD-M, with
dataset_path taken from shared/Configs/config.yml.
"""
import json
import os
import re

import numpy as np
import pandas as pd

import sys

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(os.path.dirname(HERE), 'shared', 'Configs', 'config.yml')) as _f:
    ROOT = os.path.join(os.path.dirname(HERE), yaml.safe_load(_f)['dataset_path'], 'TSB-AD-M')
OUT_PATH = (sys.argv[sys.argv.index('--out') + 1] if '--out' in sys.argv
            else os.path.join(HERE, 'tsb_ad_m_real_label_entities.json'))
NAME_RE = re.compile(r'^\d+_([A-Za-z0-9]+)_id_\d+_(\w+)_tr_(\d+)_1st_(\d+)$')
DOWNSAMPLING = 10           # as in load_data(downsampling=10)
MIN_HALF_DOWNSAMPLED = 256  # load_data's min_length; well above the detector window of 64
MIN_HALF_RAW = MIN_HALF_DOWNSAMPLED * DOWNSAMPLING
PER_SOURCE_CAP = 8          # stratified-sampling cap, so SVDB and Exathlon do not dominate
RNG_SEED = 1                # seed of the entity sampling (not of the experiments)


def segments(labels):
    segs = []
    in_seg = False
    start = None
    for i, v in enumerate(labels):
        if v == 1 and not in_seg:
            in_seg, start = True, i
        elif v == 0 and in_seg:
            in_seg = False
            segs.append((start, i))
    if in_seg:
        segs.append((start, len(labels)))
    return segs


def best_cut(segs, region_start, region_end):
    """Pick the inter-segment gap closest to the region's midpoint, subject
    to both halves having >= MIN_HALF_RAW samples. Returns an absolute cut
    index, or None if infeasible."""
    if len(segs) < 2:
        return None
    mid = (region_start + region_end) / 2.0
    candidates = []
    for (s0, e0), (s1, e1) in zip(segs[:-1], segs[1:]):
        gap_lo, gap_hi = e0, s1
        if gap_hi <= gap_lo:
            continue
        cut = int(round((gap_lo + gap_hi) / 2.0))
        left_len = cut - region_start
        right_len = region_end - cut
        if left_len >= MIN_HALF_RAW and right_len >= MIN_HALF_RAW:
            candidates.append((abs(cut - mid), cut))
    if not candidates:
        return None
    candidates.sort(key=lambda t: t[0])
    return candidates[0][1]


def main():
    files = sorted(f for f in os.listdir(ROOT) if f.endswith('.csv'))
    rows = []
    for fname in files:
        entity = fname[:-4]
        m = NAME_RE.match(entity)
        if not m:
            print('SKIP (name mismatch):', entity)
            continue
        source, domain, train_end, first = m.groups()
        train_end = int(train_end)

        df = pd.read_csv(os.path.join(ROOT, fname), usecols=['Label'])
        labels = df['Label'].to_numpy()
        n = len(labels)
        train_end = min(train_end, n)

        train_free = bool(np.all(labels[:train_end] == 0))
        # The training region needs enough downsampled steps to form windows
        # (window_size=64), with the same margin as the split halves.
        train_long_enough = (train_end // DOWNSAMPLING) >= MIN_HALF_DOWNSAMPLED
        test_segs = segments(labels[train_end:])
        # segment indices relative to the test region; make absolute for best_cut
        test_segs_abs = [(s + train_end, e + train_end) for s, e in test_segs]
        cut = best_cut(test_segs_abs, train_end, n)
        admits_split = cut is not None

        rows.append({
            'entity': entity, 'source': source, 'domain': domain,
            'n_total': n, 'train_end': train_end, 'n_test_segs': len(test_segs),
            'train_free': train_free, 'train_long_enough': train_long_enough,
            'admits_split': admits_split, 'cut_index': cut,
        })

    df = pd.DataFrame(rows)
    feasible = df[df['admits_split'] & df['train_free'] & df['train_long_enough']].copy()
    print(f"total entities                             : {len(df)}")
    print(f"admits_split                               : {df['admits_split'].sum()}")
    print(f"admits_split & train_free                  : {(df['admits_split'] & df['train_free']).sum()}")
    print(f"admits_split & train_free & train_long_enough : {len(feasible)}")
    print()
    print("feasible per source:")
    print(feasible.groupby('source').size().sort_values(ascending=False))

    # Stratified sample: cap per source, deterministic (sorted then capped --
    # no randomness needed since we're capping, not subsetting below the cap).
    rng = np.random.default_rng(RNG_SEED)
    sampled = []
    for source, grp in feasible.groupby('source'):
        idx = grp.index.to_numpy()
        if len(idx) > PER_SOURCE_CAP:
            idx = rng.choice(idx, size=PER_SOURCE_CAP, replace=False)
        sampled.append(grp.loc[idx])
    sample_df = pd.concat(sampled).sort_values(['source', 'entity'])

    print()
    print(f"PER_SOURCE_CAP={PER_SOURCE_CAP} -> sampled {len(sample_df)} entities")
    print(sample_df.groupby('source').size().sort_values(ascending=False))

    out = {
        'per_source_cap': PER_SOURCE_CAP,
        'min_half_raw': MIN_HALF_RAW,
        'sampling_rng_seed': RNG_SEED,
        'n_candidates_feasible': len(feasible),
        'n_sampled': len(sample_df),
        'entities': [
            {
                'entity': r.entity, 'source': r.source, 'domain': r.domain,
                'train_end': int(r.train_end), 'cut_index': int(r.cut_index),
                'n_total': int(r.n_total), 'n_test_segs': int(r.n_test_segs),
            }
            for r in sample_df.itertuples()
        ],
    }
    with open(OUT_PATH, 'w') as f:
        json.dump(out, f, indent=2)
    print(f"\nwritten to {OUT_PATH}")


if __name__ == '__main__':
    main()
