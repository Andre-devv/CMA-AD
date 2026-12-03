"""Resume wrapper for run_pool.py. Same manifest, same job functions, same per-run aggregation, but every (run, entity) job that already
has a successful result in the run's status.json (batch_progress.per_entity) is skipped and its stored result is kept. Failed entities are
retried. Use after stopping a pool that has no resume option: python experiments/run_pool_resume.py <pool_dir> [--dry-run].
The pool_dir needs its own manifest.json ({"cores": int, "runs": [...]}), the run dirs and specs are those of the original pool."""
import json
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

import run_experiment as re
import run_pool as rp


def main():
    pool_dir = sys.argv[1]
    dry = '--dry-run' in sys.argv
    with open(os.path.join(pool_dir, 'manifest.json'), encoding='utf-8') as f:
        manifest = json.load(f)
    cores = max(1, int(manifest.get('cores', 1) or 1))
    run_ids = manifest['runs']
    if not dry:
        re.write_status(pool_dir, phase='starting (resume)', pid=os.getpid(), started_at=time.time(), cores=cores, runs=run_ids)

    runs, todo_lists, kept = {}, {}, 0
    for run_id in run_ids:
        run_dir = os.path.join(re.REPO_ROOT, 'experiments', 'runs', run_id)
        with open(os.path.join(run_dir, 'spec.json'), encoding='utf-8') as f:
            spec = json.load(f)
        mode = spec.get('mode', 'dataset')
        fn = rp.SINGLE_RESULT_FNS[mode]
        jobs = rp._entity_jobs(run_dir, spec)
        prior = []
        try:
            with open(os.path.join(run_dir, 'status.json'), encoding='utf-8') as f:
                prior = (json.load(f).get('batch_progress') or {}).get('per_entity') or []
        except Exception:
            prior = []
        known = {r.get('entity') for r in prior}
        prior = [r for r in prior if r.get('entity') in {e for e, _ in jobs}]
        todo = [(e, s) for e, s in jobs if e not in known]
        kept += len(prior)
        runs[run_id] = {'run_dir': run_dir, 'mode': mode, 'dataset': spec.get('dataset'), 'total': len(jobs),
                        'per_entity': list(prior), 'failed': [], 't0': time.time()}
        todo_lists[run_id] = [(e, s, fn) for e, s in todo]

    total_todo = sum(len(v) for v in todo_lists.values())
    print(f'runs {len(run_ids)} | results kept {kept} | jobs to run {total_todo} | cores {cores}', flush=True)
    if dry:
        return

    for run_id, r in runs.items():
        re.write_status(r['run_dir'], phase=f"[{len(r['per_entity'])}/{r['total']}] {r['dataset']} (resumed, shared pool)",
                        pid=os.getpid(), batch_progress={'done': len(r['per_entity']), 'total': r['total'], 'current_entity': None,
                                                         'per_entity': r['per_entity'], 'failed_entities': []})
        if not todo_lists[run_id] and r['per_entity']:
            rp._finalize_run(r['run_dir'], r['mode'], r['dataset'], r['total'], r['per_entity'], r['failed'], 0.0)

    all_jobs, remaining = [], {k: list(v) for k, v in todo_lists.items() if v}
    while remaining:
        for run_id in list(remaining.keys()):
            e, s, fn = remaining[run_id].pop(0)
            all_jobs.append((run_id, e, s, fn))
            if not remaining[run_id]:
                del remaining[run_id]

    re.write_status(pool_dir, phase=f'[0/{len(all_jobs)}] running (resume)', batch_progress={'done': 0, 'total': len(all_jobs)})
    done_jobs = 0
    with ProcessPoolExecutor(max_workers=cores, initializer=re._limit_worker_threads) as pool:
        futures = {pool.submit(fn, runs[run_id]['run_dir'], s): (run_id, e) for run_id, e, s, fn in all_jobs}
        for future in as_completed(futures):
            run_id, entity = futures[future]
            r = runs[run_id]
            try:
                result = future.result()
                result['entity'] = entity
                r['per_entity'].append(result)
            except Exception as exc:
                r['failed'].append({'entity': entity, 'error': str(exc), 'traceback': traceback.format_exc()[-400:]})
            done_jobs += 1
            done_for_run = len(r['per_entity']) + len(r['failed'])
            re.write_status(r['run_dir'], phase=f"[{done_for_run}/{r['total']}] {r['dataset']} ({r['mode']}, shared pool)",
                            batch_progress={'done': done_for_run, 'total': r['total'], 'current_entity': entity,
                                            'per_entity': r['per_entity'], 'failed_entities': r['failed']})
            re.write_status(pool_dir, phase=f'[{done_jobs}/{len(all_jobs)}] running (resume)',
                            batch_progress={'done': done_jobs, 'total': len(all_jobs)})
            if done_for_run == r['total']:
                rp._finalize_run(r['run_dir'], r['mode'], r['dataset'], r['total'], r['per_entity'], r['failed'], time.time() - r['t0'])
    re.write_status(pool_dir, phase='done', finished_at=time.time())


if __name__ == '__main__':
    main()
