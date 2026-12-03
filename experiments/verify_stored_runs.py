"""Re-run stored thesis runs on one entity each and compare every stored per-entity number with the
re-run (wall times and memory excluded). Needs the stored run outputs in experiments/runs/, the trained
detectors and the data. Without arguments it checks twelve runs that cover CMA-ES (linear, threshold,
polynomial), every baseline, GA-Ens, and both label settings. A run whose data or
trained detectors are missing (e.g. the WADI run without the iTrust data) is reported as SKIP.

Run from experiments/:  python verify_stored_runs.py [run_id ...]"""
import json, os, sys, tempfile, math
sys.path.insert(0, '.'); sys.path.insert(0, '..')
import run_experiment as re
FNS = {'dataset': re.run_dataset_result, 'ga_baseline': re.run_ga_baseline_result, 'naive_baseline': re.run_naive_baseline_result}
DEFAULT = [
    ('20261008-231242-linear-pr_auc', None), ('20261008-231246-threshold-ap', None), ('20261008-231246-polynomial-ap', None),
    ('20261008-231242-baseline-greedy_forward', None), ('20261008-231242-baseline-best_single', None),
    ('20261008-231243-baseline-zero_iter_linear', None), ('20261008-231243-baseline-uniform', None),
    ('20261008-231243-baseline-random_k_subset', None), ('20261008-231242-linear-pr_auc-271', None), ('20261008-231242-ga-baseline-rf-6', None),
    ('HOLDMO-SKAB-scale-s42-linear-prauc', None), ('HOLDGA-SMD-noise-s43-garf-prauc', None),
]
def flat(d, p=''):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict): out.update(flat(v, p + k + '.'))
        elif isinstance(v, (int, float)) and not isinstance(v, bool): out[p + k] = float(v)
    return out
def stored(rid):
    st = json.load(open(f'runs/{rid}/status.json')); spec = json.load(open(f'runs/{rid}/spec.json'))
    return spec, st['batch_progress']['per_entity'] if 'batch_progress' in st else [st['results']]
SKIP = ('time', 'wall', 'elapsed', 'rss', 'memory', 'mem_')
args = [(a, None) for a in sys.argv[1:]] or DEFAULT
bad = skipped = 0
for rid, idx in args:
    spec, per = stored(rid)
    if spec.get('all_entities'):
        ents = re.discover_entities(spec); idx = idx or 0
        if len(ents) <= idx:
            skipped += 1
            print(f"SKIP {rid} no entities found for {spec['dataset']} (data or trained detectors missing)", flush=True)
            continue
        rec = next(r for r in per if r.get('entity') == ents[idx]) if per and 'entity' in per[0] else per[idx]
        spec = dict(spec, entity=rec.get('entity', ents[idx]), all_entities=False)
    else:
        rec = per[0]
    with tempfile.TemporaryDirectory() as d:
        spec['_stream_path'] = os.path.join(d, 'stream.json')
        try:
            res = FNS[spec['mode']](d, spec)
        except (FileNotFoundError, RuntimeError) as exc:
            if isinstance(exc, RuntimeError) and 'no trained models found' not in str(exc):
                raise
            skipped += 1
            print(f"SKIP {rid} [{spec.get('entity')}] data or trained detectors missing: {exc}", flush=True)
            continue
    a, b = flat(rec), flat(res)
    keys = [k for k in a if k in b and not any(s in k for s in SKIP)]
    diff = [(k, a[k], b[k]) for k in keys if not (math.isclose(a[k], b[k], rel_tol=1e-9, abs_tol=1e-9) or (math.isnan(a[k]) and math.isnan(b[k])))]
    bad += bool(diff)
    print(f"{'OK  ' if not diff else 'DIFF'} {rid} [{spec.get('entity')}] compared {len(keys)} numbers" + ('' if not diff else f' -> {diff[:5]}'), flush=True)
checked = len(args) - skipped
if bad:
    print(f'{bad} of {checked} checked runs differ' + (f', {skipped} skipped' if skipped else ''))
elif not checked:
    print(f'NOTHING CHECKED: all {skipped} runs skipped (are data/ and trained_models/ in place?)')
elif skipped:
    print(f'{checked} checked runs identical, {skipped} skipped')
else:
    print('ALL IDENTICAL')
sys.exit(1 if bad or not checked else 0)
