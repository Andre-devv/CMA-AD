"""Shared-core job-pool orchestrator: python experiments/run_pool.py <pool_dir>.
Reads <pool_dir>/manifest.json ({"cores": int, "runs": [run_id, ...]}).

Flattens every (config, entity) pair across every selected run into ONE
job list on a single ProcessPoolExecutor(max_workers=cores), instead of
one run_experiment.py process per config each statically reserving its own
n_parallel workers -- so a config with few entities doesn't leave workers
idle while another is still queued.

Each selected run_id's spec.json is either an all_entities=True config
(fanned out over every entity discovered for its dataset, one job each) or
an already-single-entity spec with 'entity' set (one job, no fan-out --
e.g. a row from experiments/build_real_label_grid.py's grid). Both shapes
share the same core queue and the same per-run result aggregation.
"""
import json
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

import run_experiment as re

SINGLE_RESULT_FNS = {
    'dataset': re.run_dataset_result,
    'ga_baseline': re.run_ga_baseline_result,
    'naive_baseline': re.run_naive_baseline_result,
}


def _entity_jobs(run_dir, spec):
    """(entity, entity_spec) pairs for every entity discovered for one
    config's dataset — mirrors ``run_all_entities``'s own ``make_entity_spec``
    exactly, so the per-entity spec each job sees is identical to what a
    normal (non-pooled) all-entities run would have built."""
    streams_dir = os.path.join(run_dir, 'streams')
    os.makedirs(streams_dir, exist_ok=True)
    entities = re.discover_entities(spec)
    jobs = []
    for entity in entities:
        entity_spec = dict(spec)
        entity_spec['entity'] = entity
        entity_spec['_stream_path'] = os.path.join(streams_dir, f"{entity}.json")
        jobs.append((entity, entity_spec))
    return jobs


def _finalize_run(run_dir, mode_label, dataset, entities_total, per_entity, failed, elapsed):
    """Tail of ``run_all_entities`` — same aggregate shape, just computed
    here once a config's last outstanding job lands instead of right after
    its own private ``ProcessPoolExecutor`` block exits."""
    if not per_entity:
        re.write_status(
            run_dir, phase='failed', finished_at=time.time(),
            error=(
                f"All {entities_total} entities failed for dataset={dataset}; "
                f"first error: {failed[0]['error'] if failed else 'unknown'}"
            ),
        )
        return
    f1s = [r['best_f1'] for r in per_entity]
    prs = [r['test_pr_auc'] for r in per_entity]
    re.write_status(
        run_dir, phase='done', finished_at=time.time(),
        results={
            'batch': True,
            'mode': mode_label,
            'dataset': dataset,
            'n_entities': entities_total,
            'n_success': len(per_entity),
            'n_failed': len(failed),
            'failed_entities': failed,
            'f1_mean': round(float(re.np.mean(f1s)), 4),
            'f1_std': round(float(re.np.std(f1s)), 4),
            'pr_auc_mean': round(float(re.np.mean(prs)), 4),
            'pr_auc_std': round(float(re.np.std(prs)), 4),
            'aggregates': re.aggregate_metrics(per_entity),
            'wall_time_s': round(elapsed, 2),
            'per_entity': per_entity,
        },
    )


def main():
    pool_dir = sys.argv[1]
    with open(os.path.join(pool_dir, 'manifest.json'), encoding='utf-8') as f:
        manifest = json.load(f)
    cores = max(1, int(manifest.get('cores', 1) or 1))
    run_ids = manifest['runs']

    re.write_status(pool_dir, phase='starting', pid=os.getpid(), started_at=time.time(),
                     cores=cores, runs=run_ids)

    runs = {}
    job_lists = {}  # run_id -> [(entity, entity_spec, single_result_fn), ...]
    for run_id in run_ids:
        run_dir = os.path.join(re.REPO_ROOT, 'experiments', 'runs', run_id)
        spec = None
        try:
            with open(os.path.join(run_dir, 'spec.json'), encoding='utf-8') as f:
                spec = json.load(f)
            mode = spec.get('mode', 'dataset')
            single_result_fn = SINGLE_RESULT_FNS.get(mode)
            if single_result_fn is None:
                raise ValueError(f"job pool only supports dataset/ga_baseline/naive_baseline, got mode={mode!r}")
            if spec.get('all_entities'):
                jobs = _entity_jobs(run_dir, spec)
                if not jobs:
                    raise RuntimeError(
                        f"No entities with trained models found for dataset={spec.get('dataset')} "
                        f"(instances requested: {spec.get('model_instances') or 'any'})"
                    )
            elif spec.get('entity'):
                # Single-entity spec (e.g. a row of real_label_suite.csv): one job.
                jobs = [(spec['entity'], spec)]
            else:
                raise ValueError("job pool requires all_entities=True or an explicit entity in the spec")
        except Exception as exc:
            re.write_status(run_dir, phase='failed', pid=os.getpid(), started_at=time.time(),
                             finished_at=time.time(), spec=spec, error=str(exc),
                             traceback=traceback.format_exc())
            continue

        runs[run_id] = {
            'run_dir': run_dir, 'mode': mode, 'dataset': spec.get('dataset'),
            'total': len(jobs), 'per_entity': [], 'failed': [], 't0': time.time(),
        }
        re.write_status(
            run_dir, phase=f"[0/{len(jobs)}] queued in shared pool ({cores}x cores)",
            pid=os.getpid(), started_at=time.time(), spec=spec,
            batch_progress={'done': 0, 'total': len(jobs), 'current_entity': None,
                            'per_entity': [], 'failed_entities': []},
        )
        job_lists[run_id] = [(entity, entity_spec, single_result_fn) for entity, entity_spec in jobs]

    # Interleave the configs, so that all of them progress from the start.
    all_jobs = []  # (run_id, entity, entity_spec, single_result_fn)
    remaining = {run_id: list(jobs) for run_id, jobs in job_lists.items()}
    while remaining:
        for run_id in list(remaining.keys()):
            entity, entity_spec, single_result_fn = remaining[run_id].pop(0)
            all_jobs.append((run_id, entity, entity_spec, single_result_fn))
            if not remaining[run_id]:
                del remaining[run_id]

    total_jobs = len(all_jobs)
    re.write_status(pool_dir, phase=f"[0/{total_jobs}] running",
                     batch_progress={'done': 0, 'total': total_jobs})

    if total_jobs == 0:
        re.write_status(pool_dir, phase='done', finished_at=time.time())
        return

    done_jobs = 0
    with ProcessPoolExecutor(max_workers=cores, initializer=re._limit_worker_threads) as pool:
        futures = {}
        for run_id, entity, entity_spec, single_result_fn in all_jobs:
            fut = pool.submit(single_result_fn, runs[run_id]['run_dir'], entity_spec)
            futures[fut] = (run_id, entity)

        for future in as_completed(futures):
            run_id, entity = futures[future]
            r = runs[run_id]
            try:
                result = future.result()
                result['entity'] = entity
                r['per_entity'].append(result)
            except Exception as exc:
                r['failed'].append({'entity': entity, 'error': str(exc)})
            done_jobs += 1
            done_for_run = len(r['per_entity']) + len(r['failed'])
            re.write_status(
                r['run_dir'],
                phase=f"[{done_for_run}/{r['total']}] {r['dataset']} ({r['mode']}, shared pool)",
                batch_progress={'done': done_for_run, 'total': r['total'], 'current_entity': entity,
                                'per_entity': r['per_entity'], 'failed_entities': r['failed']},
            )
            re.write_status(pool_dir, phase=f"[{done_jobs}/{total_jobs}] running",
                             batch_progress={'done': done_jobs, 'total': total_jobs})
            if done_for_run == r['total']:
                _finalize_run(r['run_dir'], r['mode'], r['dataset'], r['total'],
                              r['per_entity'], r['failed'], time.time() - r['t0'])

    re.write_status(pool_dir, phase='done', finished_at=time.time())


if __name__ == '__main__':
    main()
