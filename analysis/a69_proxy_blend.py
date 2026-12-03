"""Proxy-label study (pool 20261010-075221): output blend lambda * CMA-ES weights + (1 - lambda) * uniform average, from the
stored CMA-ES weights (first seed, 42, linear, AP surrogate) and the stored test scores of the same run. Six informative modes plus the
random control. Validation: lambda = 1 reproduces the stored VUS-PR. Run from CMA-AD/experiments, pinned. Writes a69_blend.pkl."""
import sys, json, csv, glob; sys.path.insert(0, '../analysis'); sys.path.insert(0, '..')
import numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from joblib import Parallel, delayed
from cma_es.fitness import _minmax
from shared.metrics import prauc, get_range_vus_roc
from common import paired, holm
A = '../analysis/'
DET = ['LOF_1','KNN_1','CBLOF_1','IFOREST_1','RM_1','RNN_1','AUTOENCODER_1','HBOS_1','LODA_1','MCD_1']
m = json.load(open('pools/20261010-075221-pool/manifest.json'))['runs']; rows = list(csv.DictReader(open('run_configs/bias_study_holdout.csv')))
LAM = [0, .5, .75, 1]; u = np.ones(10) / 10; jobs = []
for rid, r in zip(m, rows):
    if r['mode'] != 'dataset' or r['config'] != 'linear' or r['max_weight_share'] or int(r['seed_base']) != 42: continue
    res = json.load(open(f'runs/{rid}/status.json')).get('results') or {}
    for pe in res.get('per_entity') or []:
        w = pe.get('weights')
        if isinstance(w, dict) and (pe.get('vus_window') or (pe.get('vus') or {}).get('VUS_PR') is not None):
            jobs.append((rid, r['dataset'], r['inject_mode'], pe['entity'], np.array([w.get(d, 0) for d in DET]), pe.get('vus_window'), (pe.get('vus') or {}).get('VUS_PR')))
print('jobs', len(jobs))
def one(rid, ds, mode, ent, w, vw, vstored):
    f = glob.glob(f'runs/{rid}/telemetry/{ds}/{ent}/linear_ap_seed42.npz')
    if not f: return None
    z = np.load(f[0]); X, y = z['base_model_predictions_test'].astype(np.float64), z['y_true_test'].astype(int)
    if not y.sum(): return None
    o = dict(entity=ent, ds=ds, mode=mode, vstored=vstored)
    for l in LAM:
        s = X @ (l * w + (1 - l) * u); o[f'ap{l}'] = prauc(y, s); o[f'vus{l}'] = get_range_vus_roc(_minmax(s), y, int(vw))['VUS_PR'] if vw else np.nan
    return o
R = [x for x in Parallel(n_jobs=4)(delayed(one)(*j) for j in jobs) if x]; t = pd.DataFrame(R); t.to_pickle(A + 'a69_blend.pkl')
print('entity-runs', len(t), 'entities', t.entity.nunique())
d = (t['vus1'] - t.vstored).abs(); print('validation lambda=1 vs stored VUS: median |diff| %.2e, >0.01 on %d rows' % (d.median(), (d > 0.01).sum()))
inf = t[t['mode'] != 'random']; E = inf.groupby('entity')[[f'vus{l}' for l in LAM] + [f'ap{l}' for l in LAM]].mean()
print('\n== informative modes, mean over modes per entity (seed 1), n =', len(E), '==')
print('VUS-PR by lambda:', ' '.join(f'{l}:{E[f"vus{l}"].mean():.3f}' for l in LAM)); print('PR-AUC by lambda:', ' '.join(f'{l}:{E[f"ap{l}"].mean():.3f}' for l in LAM))
for l in [.5, .75, 1]:
    r = paired(E[f'vus{l}'], E['vus0']); print(f'  blend {l} minus uniform: VUS {r["diff"]:+.3f} [{r["ci"][0]:+.3f},{r["ci"][1]:+.3f}] p={r["p"]:.4f}')
for l in [.5, .75]:
    r = paired(E[f'vus{l}'], E['vus1']); print(f'  blend {l} minus CMA-ES: VUS {r["diff"]:+.3f} [{r["ci"][0]:+.3f},{r["ci"][1]:+.3f}] p={r["p"]:.4f}')
