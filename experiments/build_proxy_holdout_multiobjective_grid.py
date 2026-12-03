"""Multi-objective extension of the held-out injection (proxy-label) study.

The proxy-label study (bias_study_holdout.csv) trained every label-based arm
with the AP surrogate only. The real-label suite varies the fitness function
(hard F1, Sigmoid-F1, AP surrogate, exact PR-AUC, range-aware PR-AUC) and the
encoding (linear, threshold, polynomial) and runs the two selection baselines
with each fitness. This grid adds exactly those arms to the held-out
injection design, so both label settings cover the same objective x encoding
space:

    linear      x {f1, profiled_sigmoid_f1, pr_auc, range_pr_auc}   (ap exists)
    threshold   x {f1, profiled_sigmoid_f1, range_pr_auc}           (ap exists)
    polynomial  x {ap, f1, profiled_sigmoid_f1, range_pr_auc}
    best_single, greedy_forward x {f1, profiled_sigmoid_f1, pr_auc, range_pr_auc}

Same 120 entities (proxy_holdout_entities.json), seven injection modes, seeds
42-46, budgets as in the real-label suite (200 generations linear, 400 else).
Specs mirror the existing proxy-study specs field for field. Only a CSV and
the run specs are written; run_pool.py executes them.

Usage:
    python experiments/build_proxy_holdout_multiobjective_grid.py --pool-id <id> [--cores N] [--limit-modes m1,m2] [--seeds 42] [--datasets SKAB]
    python experiments/run_pool.py experiments/pools/<id>
"""
import argparse
import csv
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PROTOCOL = json.load(open(os.path.join(HERE, 'bias_study_protocol.json')))
ENTITIES = json.load(open(os.path.join(HERE, 'proxy_holdout_entities.json')))['entity_sets']
DETECTORS = PROTOCOL['detectors']

CMA_ARMS = (
    [('linear', f) for f in ('f1', 'profiled_sigmoid_f1', 'pr_auc', 'range_pr_auc')]
    + [('threshold', f) for f in ('f1', 'profiled_sigmoid_f1', 'range_pr_auc')]
    + [('polynomial', f) for f in ('ap', 'f1', 'profiled_sigmoid_f1', 'range_pr_auc')]
)
NAIVE_ARMS = [(b, f) for b in ('best_single', 'greedy_forward')
              for f in ('f1', 'profiled_sigmoid_f1', 'pr_auc', 'range_pr_auc')]
SHORT = {'profiled_sigmoid_f1': 'sig', 'range_pr_auc': 'range', 'pr_auc': 'prauc', 'f1': 'f1', 'ap': 'ap'}


def base_spec(ds, im, seed, pool_id):
    return {
        'mode': 'dataset', 'dataset': ds, 'all_entities': True, 'inject_anomalies': False,
        'model_instances': DETECTORS, 'proxy_holdout': True,
    }


def cma_spec(ds, im, seed, config, fitness, pool_id):
    s = base_spec(ds, im, seed, pool_id)
    s.update({'config': config, 'fitness': fitness, 'inject_mode': im, 'continuous': True})
    if config == 'threshold':
        s.update({'bound_tau': True, 'tau_bound_percentile': [15, 85], 'gate_beta': 10})
    if config == 'polynomial':
        s['l1_lambda'] = 0.02
    s.update({'maxiter': 200 if config == 'linear' else 400, 'seed': seed,
              'inject_rate_multiplier': 1, 'pool_id': pool_id})
    return s


def naive_spec(ds, im, seed, baseline, fitness, pool_id):
    s = base_spec(ds, im, seed, pool_id)
    s.update({'mode': 'naive_baseline', 'baseline_type': baseline, 'fitness': fitness,
              'inject_rate_multiplier': 1, 'inject_mode': im, 'seed': seed, 'pool_id': pool_id})
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pool-id', required=True)
    ap.add_argument('--cores', type=int, default=100)
    ap.add_argument('--limit-modes', default=None)
    ap.add_argument('--seeds', default=None)
    ap.add_argument('--datasets', default=None)
    ap.add_argument('--arms', default=None, help='comma list of substrings of run id suffixes')
    a = ap.parse_args()

    modes = a.limit_modes.split(',') if a.limit_modes else PROTOCOL['injection_modes']
    seeds = [int(x) for x in a.seeds.split(',')] if a.seeds else PROTOCOL['seeds']['values']
    dss = a.datasets.split(',') if a.datasets else list(ENTITIES)

    runs, rows = [], []
    for ds in dss:
        for im in modes:
            for seed in seeds:
                for config, fit in CMA_ARMS:
                    rid = f'HOLDMO-{ds}-{im}-s{seed}-{config}-{SHORT[fit]}'
                    runs.append((rid, cma_spec(ds, im, seed, config, fit, a.pool_id)))
                for b, fit in NAIVE_ARMS:
                    rid = f'HOLDMO-{ds}-{im}-s{seed}-{b}-{SHORT[fit]}'
                    runs.append((rid, naive_spec(ds, im, seed, b, fit, a.pool_id)))
    if a.arms:
        keys = a.arms.split(',')
        runs = [r for r in runs if any(k in r[0] for k in keys)]

    runs_root = os.path.join(ROOT, 'experiments', 'runs')
    for rid, spec in runs:
        os.makedirs(os.path.join(runs_root, rid), exist_ok=True)
        with open(os.path.join(runs_root, rid, 'spec.json'), 'w') as f:
            json.dump(spec, f, indent=2)
        rows.append({'run_id': rid, 'dataset': spec['dataset'], 'inject_mode': spec['inject_mode'],
                     'seed': spec['seed'], 'mode': spec['mode'],
                     'config': spec.get('config', ''), 'baseline_type': spec.get('baseline_type', ''),
                     'fitness': spec['fitness'], 'maxiter': spec.get('maxiter', ''), 'proxy_holdout': True})
    pool_dir = os.path.join(ROOT, 'experiments', 'pools', a.pool_id)
    os.makedirs(pool_dir, exist_ok=True)
    json.dump({'cores': a.cores, 'runs': [r[0] for r in runs]}, open(os.path.join(pool_dir, 'manifest.json'), 'w'), indent=2)
    out = os.path.join(HERE, 'run_configs', 'proxy_holdout_multiobjective.csv')
    if not (a.limit_modes or a.seeds or a.datasets or a.arms):
        with open(out, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader(); w.writerows(rows)
    n_jobs = sum(len(ENTITIES[r[1]['dataset']]) for r in runs)
    print(f'{len(runs)} runs, {n_jobs} entity-jobs; pool {pool_dir}')


if __name__ == '__main__':
    main()
