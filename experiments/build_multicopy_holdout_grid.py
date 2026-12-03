"""Multi-copy rerun in the current proxy-label configuration: the held-out
injection design, the ten-detector pool and the current score handling of pool
20261010-075221 (build_proxy_holdout_grid.py). Only the injection changes:
each candidate is scored on the five Goswami-mode copies (scale, noise, cutoff,
contextual, speedup, one copy each) and gets the minimum fitness, every copy
every generation (no resampling).

Specs are copied from the pool's own linear-AP spec and only the injection keys
are changed, so every other setting matches the single-mode runs by
construction. Comparators (uniform, zero-iteration, single-mode CMA-ES, best
single, random control) are reused from pool 20261010-075221 -- same entities,
seeds and held-out splits.

Without flags this only writes the CSV. --prepare also writes the run
directories, spec.json files and pool manifest and prints the pinned launch command. It never launches anything.

Usage (from CMA-AD/experiments):
    python build_multicopy_holdout_grid.py [--prepare]
"""
import argparse
import csv
import json
import os
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REF_POOL = '20261010-075221-pool'
ENTITIES_PATH = os.path.join(HERE, 'proxy_holdout_entities.json')
PROTOCOL_PATH = os.path.join(HERE, 'bias_study_protocol.json')
OUT_PATH = os.path.join(HERE, 'run_configs', 'multicopy_holdout.csv')
POOLS_DIR = os.path.join(HERE, 'pools')
RUNS_DIR = os.path.join(HERE, 'runs')
CORES = 4

HEADER = ['run_id', 'mode', 'dataset', 'all_entities', 'entity', 'config', 'fitness',
          'maxiter', 'seed_base', 'inject_rate_multiplier', 'detectors', 'status',
          'continuous', 'inject_mode', 'multi_copy_agg', 'multi_copy_sample_size',
          'proxy_holdout']


def reference_spec():
    """spec.json of one linear-AP run of the reference pool (all of them share
    every key except dataset, seed and inject_mode)."""
    runs = json.load(open(os.path.join(POOLS_DIR, REF_POOL, 'manifest.json')))['runs']
    for rid in runs:
        spec = json.load(open(os.path.join(RUNS_DIR, rid, 'spec.json')))
        if (spec.get('config') == 'linear' and spec.get('fitness') == 'ap'
                and not spec.get('max_weight_share')):
            return spec
    raise RuntimeError(f'no linear-AP run without cap in {REF_POOL}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--prepare', action='store_true')
    args = ap.parse_args()

    ref = reference_spec()
    datasets = json.load(open(ENTITIES_PATH))['entity_sets']
    seeds = json.load(open(PROTOCOL_PATH))['seeds']['values']
    assert ref['model_instances'] == json.load(open(PROTOCOL_PATH))['detectors']

    specs, rows = [], []
    for ds in datasets:
        for seed in seeds:
            spec = {k: v for k, v in ref.items() if k != 'pool_id'}
            spec.update(dataset=ds, seed=seed, inject_mode='multi_copy_goswami5',
                        multi_copy_agg='min', multi_copy_sample_size=None)
            specs.append(spec)
            rows.append({
                'run_id': f'MC-{ds}-s{seed}-min', 'mode': 'dataset', 'dataset': ds,
                'all_entities': 'True', 'entity': '', 'config': 'linear', 'fitness': 'ap',
                'maxiter': str(ref['maxiter']), 'seed_base': str(seed),
                'inject_rate_multiplier': str(ref['inject_rate_multiplier']),
                'detectors': ';'.join(ref['model_instances']), 'status': 'ready',
                'continuous': 'True', 'inject_mode': 'multi_copy_goswami5',
                'multi_copy_agg': 'min', 'multi_copy_sample_size': 'off',
                'proxy_holdout': 'True',
            })

    with open(OUT_PATH, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=HEADER)
        w.writeheader()
        w.writerows(rows)
    n_jobs = sum(len(datasets[s['dataset']]) for s in specs)
    print(f'{OUT_PATH}: {len(rows)} rows, {n_jobs} entity-jobs '
          f'({ {d: len(e) for d, e in datasets.items()} })')
    print('spec template:', json.dumps(specs[0]))

    if not args.prepare:
        return
    ts = time.strftime('%Y%m%d-%H%M%S')
    pool_id = f'{ts}-pool'
    pool_dir = os.path.join(POOLS_DIR, pool_id)
    os.makedirs(pool_dir)
    run_ids = []
    for i, spec in enumerate(specs, 1):
        rid = f'{ts}-linear-ap-multicopy' + (f'-{i}' if i > 1 else '')
        os.makedirs(os.path.join(RUNS_DIR, rid))
        with open(os.path.join(RUNS_DIR, rid, 'spec.json'), 'w') as f:
            json.dump({**spec, 'pool_id': pool_id}, f, indent=2)
        run_ids.append(rid)
    with open(os.path.join(pool_dir, 'manifest.json'), 'w') as f:
        json.dump({'cores': CORES, 'runs': run_ids}, f, indent=2)
    print(f'prepared {pool_dir} ({len(run_ids)} runs). Launch with:')
    print(f'  cd {os.path.dirname(HERE)} && PYTHONPATH=. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 '
          f'MKL_NUM_THREADS=1 nohup taskset -c 0-3 .venv/bin/python experiments/run_pool.py '
          f'{pool_dir} > {pool_dir}/run.log 2>&1 &')


if __name__ == '__main__':
    main()
