"""Bias-study grid for the held-out injection design (see
experiments/proxy_holdout_split.py): the same arms, injection modes and seeds
as build_bias_study_grid.py, with proxy_holdout=True, for the dataset families
that have entities long enough to split (experiments/proxy_holdout_entities.json,
written by train_proxy_holdout.py). all_entities rows fan out over exactly the
entities with holdout-trained detectors.

Without flags this writes the CSV (run_configs/bias_study_holdout.csv). With
--pool-id it also writes one spec.json per row under experiments/runs/<run_id>/
and the pool manifest, ready for run_pool.py; the specs equal those of the
stored pool 20261010-075221 row for row (apart from run ids and pool_id). With
--check, the specs are compared with that stored pool and nothing is written.

Usage:
    python experiments/build_proxy_holdout_grid.py
    python experiments/build_proxy_holdout_grid.py --pool-id <id> [--cores N]
    python experiments/run_pool.py experiments/pools/<id>
"""
import argparse
import csv
import json
import os

from build_bias_study_grid import HEADER, PROTOCOL_PATH, cmaes_row, garf_row, naive_row

HERE = os.path.dirname(os.path.abspath(__file__))
ENTITIES_PATH = os.path.join(HERE, 'proxy_holdout_entities.json')
OUT_PATH = os.path.join(HERE, 'run_configs', 'bias_study_holdout.csv')
STORED_POOL = '20261010-075221-pool'
NAIVE = ('best_single', 'greedy_forward', 'zero_iter_linear', 'zero_iter_threshold',
         'random_k_subset', 'uniform')


def build_rows():
    protocol = json.load(open(PROTOCOL_PATH))
    datasets = json.load(open(ENTITIES_PATH))['entity_sets']
    detectors = ';'.join(protocol['detectors'])
    cap = protocol['max_weight_share_cap']['value']

    rows = []
    for ds in datasets:
        for im in protocol['injection_modes']:
            for seed in protocol['seeds']['values']:
                rows.append(cmaes_row(ds, im, seed, 'linear', detectors))
                rows.append(cmaes_row(ds, im, seed, 'threshold', detectors))
                rows.append(cmaes_row(ds, im, seed, 'linear', detectors, cap=cap))
                rows.append(cmaes_row(ds, im, seed, 'threshold', detectors, cap=cap))
                rows.append(garf_row(ds, im, seed, detectors))
                rows.extend(naive_row(ds, im, seed, b, detectors) for b in NAIVE)
    for row in rows:
        row['run_id'] = row['run_id'].replace('BIAS-', 'HOLD-', 1)
        row['proxy_holdout'] = 'True'
    return rows, datasets


def _num(v):
    """CSV number with the type of the stored specs: int when integral."""
    x = float(v)
    return int(x) if x.is_integer() else x


def row_to_spec(row):
    """The run spec of one CSV row, with the keys and value types of the
    stored specs of pool 20261010-075221 (pool_id excluded)."""
    spec = {
        'mode': row['mode'], 'dataset': row['dataset'], 'all_entities': True,
        'inject_anomalies': False, 'model_instances': row['detectors'].split(';'),
        'proxy_holdout': True, 'inject_mode': row['inject_mode'],
        'seed': int(row['seed_base']),
        'inject_rate_multiplier': _num(row['inject_rate_multiplier']),
    }
    if row['mode'] == 'dataset':
        spec.update(config=row['config'], fitness=row['fitness'], continuous=True,
                    maxiter=int(row['maxiter']))
        if row['max_weight_share']:
            spec['max_weight_share'] = _num(row['max_weight_share'])
        if row['config'] == 'threshold':
            lo, hi = row['tau_bound_percentile'].split('-')
            spec.update(bound_tau=True, tau_bound_percentile=[_num(lo), _num(hi)],
                        gate_beta=_num(row['gate_beta']))
    elif row['mode'] == 'ga_baseline':
        # use_val_threshold=True and val_fraction=0.2 are the GA-Ens defaults;
        # the stored specs leave them out.
        spec.update(meta_model_type=row['meta_model_type'], f1_metric=row['f1_metric'],
                    fitness_metric=row['fitness_metric'],
                    population_size=int(row['population_size']),
                    generations=int(row['generations']),
                    mutation_rate=_num(row['mutation_rate']))
    else:
        spec['baseline_type'] = row['baseline_type']
    return spec


def check(rows):
    runs_root = os.path.join(HERE, 'runs')
    stored = json.load(open(os.path.join(HERE, 'pools', STORED_POOL, 'manifest.json')))['runs']
    if len(stored) != len(rows):
        raise SystemExit(f'{len(rows)} rows, but the stored pool has {len(stored)} runs')
    bad = 0
    for rid, row in zip(stored, rows):
        old = json.load(open(os.path.join(runs_root, rid, 'spec.json')))
        old.pop('pool_id', None)
        # compared as JSON text, so 1 vs 1.0 counts as a difference too
        if json.dumps(old, sort_keys=True) != json.dumps(row_to_spec(row), sort_keys=True):
            bad += 1
            print(f'DIFF {row["run_id"]} vs {rid}')
    print(f'{len(rows)} specs compared with {STORED_POOL}: '
          + ('all identical' if not bad else f'{bad} differ'))
    if bad:
        raise SystemExit(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pool-id', help='also write the run specs and the pool manifest')
    ap.add_argument('--cores', type=int, default=40)
    ap.add_argument('--check', action='store_true',
                    help=f'compare the specs with the stored pool {STORED_POOL}, write nothing')
    a = ap.parse_args()
    rows, datasets = build_rows()
    if a.check:
        check(rows)
        return

    with open(OUT_PATH, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=HEADER + ['proxy_holdout'])
        w.writeheader()
        w.writerows(rows)
    n_jobs = sum(len(datasets[r['dataset']]) for r in rows)
    print(f"{OUT_PATH}: {len(rows)} rows, {n_jobs} entity-jobs "
          f"({ {d: len(e) for d, e in datasets.items()} })")

    if a.pool_id:
        runs_root = os.path.join(HERE, 'runs')
        for row in rows:
            spec = dict(row_to_spec(row), pool_id=a.pool_id)
            os.makedirs(os.path.join(runs_root, row['run_id']), exist_ok=True)
            with open(os.path.join(runs_root, row['run_id'], 'spec.json'), 'w') as f:
                json.dump(spec, f, indent=2)
        pool_dir = os.path.join(HERE, 'pools', a.pool_id)
        os.makedirs(pool_dir, exist_ok=True)
        with open(os.path.join(pool_dir, 'manifest.json'), 'w') as f:
            json.dump({'cores': a.cores, 'runs': [r['run_id'] for r in rows]}, f, indent=2)
        print(f'{len(rows)} specs and {pool_dir}/manifest.json written; '
              f'run with: python experiments/run_pool.py experiments/pools/{a.pool_id}')


if __name__ == '__main__':
    main()
