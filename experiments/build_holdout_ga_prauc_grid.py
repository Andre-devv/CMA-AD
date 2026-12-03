"""GA-Ens with exact PR-AUC as fitness in the held-out injected-label study.

Adds the GA-Ens arm with fitness_metric='pr_auc' to the held-out injection
design of build_proxy_holdout_multiobjective_grid.py, so that GA-Ens uses the
same fitness function as the main CMA-ES arm (Table 5.8, row "GA-Ens (RF)").
Same 120 entities, seven injection modes (the analysis reports the six real
modes), seeds 42-46, random-forest meta-learner, population 20, 20
generations, mutation rate 0.1.

Produced pool 20261101-holdout-ga-prauc (140 runs). With --check, the specs are
compared with the stored ones in experiments/runs/ and nothing is written.

Usage:
    python experiments/build_holdout_ga_prauc_grid.py --pool-id <id> [--cores N]
    python experiments/run_pool.py experiments/pools/<id>
"""
import argparse
import csv
import json
import os

from build_proxy_holdout_multiobjective_grid import ENTITIES, PROTOCOL, DETECTORS

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def ga_spec(ds, im, seed, pool_id):
    return {
        'mode': 'ga_baseline', 'dataset': ds, 'all_entities': True, 'inject_anomalies': False,
        'model_instances': DETECTORS, 'proxy_holdout': True,
        'meta_model_type': 'rf', 'f1_metric': 'composite', 'fitness_metric': 'pr_auc',
        'population_size': 20, 'generations': 20, 'mutation_rate': 0.1,
        'seed': seed, 'inject_rate_multiplier': 1, 'inject_mode': im, 'pool_id': pool_id,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pool-id', default='20261101-holdout-ga-prauc')
    ap.add_argument('--cores', type=int, default=40)
    ap.add_argument('--check', action='store_true', help='compare with stored specs, write nothing')
    a = ap.parse_args()

    runs = [(f'HOLDGA-{ds}-{im}-s{seed}-garf-prauc', ga_spec(ds, im, seed, a.pool_id))
            for ds in ENTITIES for im in PROTOCOL['injection_modes']
            for seed in PROTOCOL['seeds']['values']]
    runs_root = os.path.join(ROOT, 'experiments', 'runs')

    if a.check:
        bad = 0
        for rid, spec in runs:
            path = os.path.join(runs_root, rid, 'spec.json')
            if not os.path.exists(path) or json.load(open(path)) != spec:
                bad += 1
                print('differs:', rid)
        print(f'{len(runs)} runs, {bad} differ from the stored specs')
        return

    rows = []
    for rid, spec in runs:
        os.makedirs(os.path.join(runs_root, rid), exist_ok=True)
        with open(os.path.join(runs_root, rid, 'spec.json'), 'w') as f:
            json.dump(spec, f, indent=2)
        rows.append({'run_id': rid, 'dataset': spec['dataset'], 'inject_mode': spec['inject_mode'],
                     'seed': spec['seed'], 'mode': spec['mode'], 'meta_model_type': 'rf',
                     'fitness_metric': 'pr_auc', 'proxy_holdout': True})
    pool_dir = os.path.join(ROOT, 'experiments', 'pools', a.pool_id)
    os.makedirs(pool_dir, exist_ok=True)
    json.dump({'cores': a.cores, 'runs': [r[0] for r in runs]},
              open(os.path.join(pool_dir, 'manifest.json'), 'w'), indent=2)
    with open(os.path.join(HERE, 'run_configs', 'holdout_ga_prauc.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f'{len(runs)} runs; pool {pool_dir}')


if __name__ == '__main__':
    main()
