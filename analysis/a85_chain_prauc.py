"""Rank-correlation chain (Table tab:results-chain) for CMA-ES linear with exact PR-AUC in the injected-label study (HOLDMO-*-linear-prauc runs): per run, Spearman correlation over the
ten detectors between the trained weights, the detectors' AP on the injected training anomalies and their AP on the real test anomalies; mean per entity over the six informative modes.
Same procedure as the chain in a50_thesis_injection.py. Run from CMA-AD/experiments."""
import sys, json, glob; sys.path.insert(0, '../analysis')
import numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from scipy import stats
from sklearn.metrics import average_precision_score as AP
from joblib import Parallel, delayed
from common import boot_ci
DET = ['LOF_1','KNN_1','CBLOF_1','IFOREST_1','RM_1','RNN_1','AUTOENCODER_1','HBOS_1','LODA_1','MCD_1']
ENT = json.load(open('proxy_holdout_entities.json'))['entity_sets']
def chain(rid, ds, mode, seed, entity, wd):
    f = glob.glob(f'runs/{rid}/telemetry/{ds}/{entity}/*seed{seed}.npz')
    if not f: return None
    z = np.load(f[0]); Xt, yt, X, y = z['base_model_predictions_train'].astype(float), z['y_true_train'].astype(int), z['base_model_predictions_test'].astype(float), z['y_true_test'].astype(int)
    if yt.sum() == 0 or y.sum() == 0: return None
    w = np.array([wd.get(d, 0) for d in DET]); w = w / w.sum()
    inj = np.array([AP(yt, Xt[:, j]) for j in range(10)]); real = np.array([AP(y, X[:, j]) for j in range(10)]); sp = lambda a, b: stats.spearmanr(a, b)[0]
    return dict(entity=entity, mode=mode, seed=int(seed), w_inj=sp(w, inj), inj_real=sp(inj, real), w_real=sp(w, real), top3_inj=w[np.argsort(-inj)[:3]].sum(), top3_real=w[np.argsort(-real)[:3]].sum(), worse_real=w[np.argsort(-real)[5:]].sum())
jobs = []
for rid in json.load(open('pools/20261031-holdout-multiobjective/manifest.json'))['runs']:
    if not rid.endswith('-linear-prauc'): continue
    body = rid[len('HOLDMO') + 1:]; ds = next(d for d in sorted(ENT, key=len, reverse=True) if body.startswith(d + '-')); rest = body[len(ds) + 1:].split('-')
    if rest[0] == 'random': continue
    for pe in (json.load(open(f'runs/{rid}/status.json')).get('results') or {}).get('per_entity') or []: jobs.append(delayed(chain)(rid, ds, rest[0], rest[1][1:], pe['entity'], pe['weights']))
ch = pd.DataFrame([x for x in Parallel(n_jobs=6)(jobs) if x]); print('runs', len(ch), 'entities', ch.entity.nunique())
for k, lab in [('w_inj', 'weights ~ injected quality'), ('inj_real', 'injected ~ real quality'), ('w_real', 'weights ~ real quality')]:
    e = ch.groupby('entity')[k].mean().dropna(); ci = boot_ci(e.values); print(f'  {lab:<28} {e.mean():+.2f} [{ci[0]:+.2f},{ci[1]:+.2f}] n={len(e)}')
print('  weight on 3 best on injected %.0f%% | on 3 best on real %.0f%% | on worse half (real) %.0f%% | chance 30%%' % (100 * ch.groupby('entity').top3_inj.mean().mean(), 100 * ch.groupby('entity').top3_real.mean().mean(), 100 * ch.groupby('entity').worse_real.mean().mean()))
print('done')
