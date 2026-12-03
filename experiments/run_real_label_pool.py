"""Launcher for flat CSV grids, in which every row is one fully specified
single-entity run (e.g. experiments/run_configs/real_label_suite.csv, the
real-label study). For every row it writes experiments/runs/<run_id>/spec.json
(row_to_spec), executes all rows across a process pool (run_dataset_result /
run_ga_baseline_result / run_naive_baseline_result, in-process, as
run_pool.py does), and writes experiments/pools/<pool_id>/manifest.json.

row_to_spec reproduces the stored specs of pool 20261008-231242 (the
real-label study, 11,055 runs, same order); the only difference is that the
GA-Ens specs carry use_val_threshold=True and val_fraction=0.2 explicitly,
which are the GA-Ens defaults.

Usage:
    python experiments/run_real_label_pool.py \\
        --csv experiments/run_configs/real_label_suite.csv \\
        --pool-id <pool_id> --workers 10
"""
import argparse
import csv
import json
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import run_experiment as re  # noqa: E402

SINGLE_RESULT_FNS = {
    'dataset': re.run_dataset_result,
    'ga_baseline': re.run_ga_baseline_result,
    'naive_baseline': re.run_naive_baseline_result,
}


def _numeric(v):
    return None if v in (None, '') else v


def row_to_spec(row):
    """Turn one CSV row into a launch spec (see the module docstring)."""
    mode = row.get('mode') or 'dataset'
    spec = {
        'mode': mode,
        'dataset': row['dataset'],
        'all_entities': row.get('all_entities') == 'True',
        'inject_anomalies': False,
        'model_instances': [d for d in row.get('detectors', '').split(';') if d],
    }
    if row.get('entity'):
        spec['entity'] = row['entity']
    if row.get('real_label_split') == 'True':
        spec['real_label_split'] = True
    if row.get('proxy_holdout') == 'True':
        spec['proxy_holdout'] = True
    if row.get('threshold_policy'):
        spec['threshold_policy'] = row['threshold_policy']

    if mode == 'naive_baseline':
        if row.get('baseline_type'):
            spec['baseline_type'] = row['baseline_type']
        if row.get('fitness'):
            spec['fitness'] = row['fitness']
        seed = _numeric(row.get('seed_base'))
        if seed is not None:
            spec['seed'] = int(float(seed))
        return spec

    if mode == 'ga_baseline':
        if row.get('meta_model_type'):
            spec['meta_model_type'] = row['meta_model_type']
        if row.get('f1_metric'):
            spec['f1_metric'] = row['f1_metric']
        if row.get('fitness_metric'):
            spec['fitness_metric'] = row['fitness_metric']
        for key in ('population_size', 'generations'):
            v = _numeric(row.get(key))
            if v is not None:
                spec[key] = int(float(v))
        v = _numeric(row.get('mutation_rate'))
        if v is not None:
            spec['mutation_rate'] = float(v)
        seed = _numeric(row.get('seed_base'))
        if seed is not None:
            spec['seed'] = int(float(seed))
        if row.get('use_val_threshold'):
            spec['use_val_threshold'] = row['use_val_threshold'] == 'True'
        v = _numeric(row.get('val_fraction'))
        if v is not None:
            spec['val_fraction'] = float(v)
        return spec

    # default: 'dataset' (CMA-ES) mode
    spec['config'] = row.get('config', 'linear')
    spec['fitness'] = row.get('fitness', 'f1')
    v = _numeric(row.get('maxiter'))
    if v is not None:
        spec['maxiter'] = int(float(v))
    if row.get('continuous'):
        spec['continuous'] = row['continuous'] == 'True'
    # l1_lambda (config='polynomial'), gate_beta and bound_tau (config='threshold'),
    # see cmaes_kwargs. tau_bound_percentile keeps its default (15, 85).
    v = _numeric(row.get('l1_lambda'))
    if v is not None:
        spec['l1_lambda'] = float(v)
    v = _numeric(row.get('gate_beta'))
    if v is not None:
        spec['gate_beta'] = float(v)
    if row.get('bound_tau'):
        spec['bound_tau'] = row['bound_tau'] == 'True'
    v = _numeric(row.get('max_weight_share'))
    if v is not None:
        spec['max_weight_share'] = float(v)
    seed = _numeric(row.get('seed_base'))
    if seed is not None:
        spec['seed'] = int(float(seed))
    return spec


def run_one(run_dir, spec, mode):
    """Runs in a worker process. Same write_status(phase='done'/'failed')
    contract as run_experiment.py's own run_dataset/run_ga_baseline/
    run_naive_baseline wrappers, so status.json has the same layout as a run_pool.py run."""
    try:
        result = SINGLE_RESULT_FNS[mode](run_dir, spec)
        re.write_status(run_dir, phase='done', finished_at=time.time(), results=result)
        return True, None
    except Exception as exc:
        re.write_status(run_dir, phase='failed', finished_at=time.time(),
                        error=str(exc), traceback=traceback.format_exc())
        return False, str(exc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--csv', required=True)
    ap.add_argument('--pool-id', required=True)
    ap.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 4) - 2))
    ap.add_argument('--limit', type=int, default=None, help='only launch the first N rows (smoke-testing)')
    args = ap.parse_args()

    runs_root = os.path.join(re.REPO_ROOT, 'experiments', 'runs')
    pool_dir = os.path.join(re.REPO_ROOT, 'experiments', 'pools', args.pool_id)
    os.makedirs(pool_dir, exist_ok=True)

    with open(args.csv, newline='') as f:
        rows = list(csv.DictReader(f))
    if args.limit:
        rows = rows[:args.limit]
    rows = [r for r in rows if r.get('status', 'ready') == 'ready']

    run_ids = []
    jobs = []  # (run_id, run_dir, spec, mode)
    for row in rows:
        run_id = row['run_id']
        run_dir = os.path.join(runs_root, run_id)
        os.makedirs(run_dir, exist_ok=True)
        spec = row_to_spec(row)
        with open(os.path.join(run_dir, 'spec.json'), 'w') as f:
            json.dump(spec, f, indent=2)
        re.write_status(run_dir, phase='queued', spec=spec)
        run_ids.append(run_id)
        jobs.append((run_id, run_dir, spec, spec['mode']))

    with open(os.path.join(pool_dir, 'manifest.json'), 'w') as f:
        json.dump({'runs': run_ids}, f, indent=2)

    total = len(jobs)
    print(f"[{args.pool_id}] {total} jobs, {args.workers} workers")
    t0 = time.time()
    done = ok = failed = 0
    with ProcessPoolExecutor(max_workers=args.workers, initializer=re._limit_worker_threads) as pool:
        futures = {}
        for run_id, run_dir, spec, mode in jobs:
            fut = pool.submit(run_one, run_dir, spec, mode)
            futures[fut] = run_id
        for fut in as_completed(futures):
            run_id = futures[fut]
            done += 1
            try:
                success, err = fut.result()
            except Exception as exc:  # worker crashed outright (e.g. OOM)
                success, err = False, repr(exc)
            if success:
                ok += 1
            else:
                failed += 1
                print(f"  [{done}/{total}] FAILED {run_id}: {err}")
            if done % 25 == 0 or done == total:
                elapsed = time.time() - t0
                print(f"  [{done}/{total}] ok={ok} failed={failed} elapsed={elapsed:.0f}s")

    print(f"\nFinished: {ok} ok, {failed} failed (of {total}), "
          f"{time.time() - t0:.0f}s total")
    print(f"manifest: {os.path.join(pool_dir, 'manifest.json')}")


if __name__ == '__main__':
    main()
