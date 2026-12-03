"""Oracle F1 (composite event F1 at the best test threshold) of the GA-Ens runs with exact PR-AUC in the injected-label study (pool 20261101-holdout-ga-prauc),
from the stored final test scores (telemetry y_scores_test). The GA-Ens results do not store test_f1_composite_oracle. Run from CMA-AD/experiments."""
import sys, json, glob, os; sys.path.insert(0, '..')
import numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from joblib import Parallel, delayed
from shared.metrics import composite_f1_best
A = '../analysis/'
ENT = json.load(open('proxy_holdout_entities.json'))['entity_sets']
def one(rid, ds, mode, seed, entity):
    f = glob.glob(f'runs/{rid}/telemetry/*/{entity}/ga_rf_*seed*.npz')
    if not f: return None
    z = np.load(f[0]); y = z['y_true_test'].astype(int); s = z['y_scores_test'].astype(float)
    return dict(ds=ds, mode=mode, seed=int(seed), entity=entity, f1o=composite_f1_best(y, s)[0])
jobs = []
for rid in json.load(open('pools/20261101-holdout-ga-prauc/manifest.json'))['runs']:
    body = rid[len('HOLDGA') + 1:]; ds = next(d for d in sorted(ENT, key=len, reverse=True) if body.startswith(d + '-')); rest = body[len(ds) + 1:].split('-')
    res = json.load(open(f'runs/{rid}/status.json')).get('results') or {}
    for pe in res.get('per_entity') or []: jobs.append(delayed(one)(rid, ds, rest[0], rest[1][1:], pe['entity']))
D = pd.DataFrame([x for x in Parallel(n_jobs=6)(jobs) if x]); D.to_pickle(A + 'a83_ga_f1.pkl')
print('GA-Ens exact PR-AUC runs with oracle F1:', len(D), '| mean', round(D.f1o.mean(), 3)); print('done')
