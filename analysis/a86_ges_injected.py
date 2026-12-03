"""Greedy ensemble selection with replacement (Caruana et al., 2004; same procedure as a71: start from the best single detector, 50 iterations, exact PR-AUC as selection criterion,
best prefix, weights = normalized counts) for the injected-label study: 120 entities, seven modes, seeds 42-46. Inputs per run are the stored train and test score matrices and labels
of the CMA-ES linear exact-PR-AUC run of the same (dataset, mode, seed, entity), whose telemetry (npz) holds the injected training data. Test VUS-PR uses the vus_window stored for that
entity. Check: best single (argmax exact PR-AUC on the training split) is recomputed on the same data and compared with the stored best_single exact PR-AUC runs.
Run from CMA-AD/experiments."""
import sys, json, glob; sys.path.insert(0, '../analysis'); sys.path.insert(0, '..')
import numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from sklearn.metrics import average_precision_score as AP
from joblib import Parallel, delayed
from shared.metrics import get_range_vus_roc, composite_f1_best
from cma_es.fitness import _minmax
A = '../analysis/'; M = 10; NIT = 50
ENT = json.load(open('proxy_holdout_entities.json'))['entity_sets']
def ges(X, y):
    counts = np.zeros(M); first = int(np.argmax([AP(y, X[:, j]) for j in range(M)])); counts[first] = 1; best, bc = AP(y, X[:, first]), counts.copy()
    for _ in range(NIT - 1):
        sc = [AP(y, X @ (counts + np.eye(M)[j])) for j in range(M)]; j = int(np.argmax(sc)); counts[j] += 1
        if sc[j] > best: best, bc = sc[j], counts.copy()
    return bc / bc.sum(), first
def one(rid, ds, mode, seed, entity, vw):
    f = glob.glob(f'runs/{rid}/telemetry/{ds}/{entity}/*seed{seed}.npz')
    if not f: return None
    z = np.load(f[0]); Xt, yt, X, y = z['base_model_predictions_train'].astype(float), z['y_true_train'].astype(int), z['base_model_predictions_test'].astype(float), z['y_true_test'].astype(int)
    if yt.sum() == 0 or yt.sum() == len(yt) or y.sum() == 0: return None
    w, first = ges(Xt, yt); s = X @ w; wb = np.zeros(M); wb[first] = 1
    vus = lambda ww: get_range_vus_roc(_minmax(X @ ww), y, int(vw))['VUS_PR']
    return dict(ds=ds, mode=mode, seed=int(seed), entity=entity, vus=vus(w), ap=AP(y, s), f1o=composite_f1_best(y, s)[0], size=int((w > 0.01).sum()), eff=1 / (w ** 2).sum(), vus_best=vus(wb))
if __name__ == '__main__':
    jobs = []; stored = {}
    for rid in json.load(open('pools/20261031-holdout-multiobjective/manifest.json'))['runs']:
        if not (rid.endswith('-linear-prauc') or rid.endswith('-best_single-prauc')): continue
        body = rid[len('HOLDMO') + 1:]; ds = next(d for d in sorted(ENT, key=len, reverse=True) if body.startswith(d + '-')); rest = body[len(ds) + 1:].split('-')
        pes = (json.load(open(f'runs/{rid}/status.json')).get('results') or {}).get('per_entity') or []
        for pe in pes:
            if rid.endswith('-linear-prauc'): jobs.append(delayed(one)(rid, ds, rest[0], rest[1][1:], pe['entity'], pe['vus_window']))
            else: stored[(ds, rest[0], int(rest[1][1:]), pe['entity'])] = pe['vus']['VUS_PR']
    D = pd.DataFrame([x for x in Parallel(n_jobs=int(sys.argv[1]) if len(sys.argv) > 1 else 8, verbose=5)(jobs) if x]); D['stored_best'] = [stored.get((r.ds, r['mode'], r.seed, r.entity), np.nan) for _, r in D.iterrows()]
    D.to_pickle(A + 'a86_ges.pkl'); d = (D.vus_best - D.stored_best).abs()
    print('runs', len(D), 'entities', D.entity.nunique(), '| best single recomputed vs stored: max |diff| %.4f, share within 0.001: %.3f' % (d.max(), (d < 0.001).mean()))
    print('GES with replacement: mean VUS %.3f PR-AUC %.3f oracle F1 %.3f | detectors above 0.01: %.1f, effective number %.1f' % (D.vus.mean(), D.ap.mean(), D.f1o.mean(), D['size'].mean(), D.eff.mean())); print('done')
