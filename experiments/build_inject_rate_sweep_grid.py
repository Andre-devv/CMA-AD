"""Injection-rate sweep for the injected-label study (pilot, one seed).

Same design as the held-out injected-label study
(build_proxy_holdout_multiobjective_grid.py): 120 entities, seven injection
modes, held-out split, linear encoding with ExplicitGES (k = 5), 200
generations. Only the injection rate varies, via inject_rate_multiplier on
the base rate of 10 % (cma_es/train_injection.py, RANDOM_FLIP_BASE_RATE):

    multiplier 0.1, 0.3, 0.5, 1, 2, 3.5  ->  1, 3, 5, 10, 20, 35 % of points

The fixed rates bracket the real test anomaly rates of the 120 entities
(median per dataset: UCR-Ind 0.7 %, TSB-AD-M 3.5 %, SMD 4.0 %, SKAB 35.7 %;
all entities median 5.1 %). A further 'matched' arm injects at its dataset's
median real test rate. It uses test-label statistics and is a reference
point only, not a deployable setting.

One fitness function (exact PR-AUC) and one seed (42). The 1x arm repeats
HOLDMO-*-s42-linear-prauc and doubles as a reproducibility check.

Usage:
    python experiments/build_inject_rate_sweep_grid.py --pool-id <id> [--cores N]
    python experiments/run_pool.py experiments/pools/<id>
"""
import argparse
import json
import os

from build_proxy_holdout_multiobjective_grid import ENTITIES, PROTOCOL, cma_spec

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MULTIPLIERS = (0.1, 0.3, 0.5, 1, 2, 3.5)
# median real test anomaly rate per dataset / base rate 0.10 (computed from
# runs/HOLDMO-<ds>-spike-s42-linear-prauc/status.json, anomaly_rate_test)
MATCHED = {'SKAB': 3.57, 'SMD': 0.40, 'UCR-Ind': 0.07, 'TSB-AD-M': 0.35}
SEED = 42
FITNESS = 'pr_auc'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pool-id', required=True)
    ap.add_argument('--cores', type=int, default=40)
    a = ap.parse_args()

    runs = []
    for ds in ENTITIES:
        for im in PROTOCOL['injection_modes']:
            arms = [(m, f'x{m}') for m in MULTIPLIERS] + [(MATCHED[ds], 'matched')]
            for m, tag in arms:
                spec = cma_spec(ds, im, SEED, 'linear', FITNESS, a.pool_id)
                spec['inject_rate_multiplier'] = m
                rid = f'RATESWEEP-{ds}-{im}-s{SEED}-linear-prauc-{tag}'
                runs.append((rid, spec))

    runs_root = os.path.join(ROOT, 'experiments', 'runs')
    for rid, spec in runs:
        os.makedirs(os.path.join(runs_root, rid), exist_ok=True)
        with open(os.path.join(runs_root, rid, 'spec.json'), 'w') as f:
            json.dump(spec, f, indent=2)
    pool_dir = os.path.join(ROOT, 'experiments', 'pools', a.pool_id)
    os.makedirs(pool_dir, exist_ok=True)
    with open(os.path.join(pool_dir, 'manifest.json'), 'w') as f:
        json.dump({'cores': a.cores, 'runs': [r[0] for r in runs]}, f, indent=2)
    n_jobs = sum(len(ENTITIES[s['dataset']]) for _, s in runs)
    print(f'{len(runs)} runs, {n_jobs} entity-jobs; pool {pool_dir}')


if __name__ == '__main__':
    main()
