"""Proxy-label study (pool 20261010-075221): best single and greedy forward with the
same training objective as CMA-ES (AP surrogate), recomputed offline from the CMA-ES
telemetry of the same (dataset, mode, seed, entity) -- identical held-out training half
and injected labels. Validation: the stored point-adjusted-F1 baselines are recomputed
the same way and compared with the stored results. Run from CMA-AD/experiments, pinned.
Writes proxy_aligned.pkl."""
import sys, json, csv, glob; sys.path.insert(0, '../analysis'); sys.path.insert(0, '..')
import numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from joblib import Parallel, delayed
from cma_es.fitness import make_fitness, _minmax
from naive_baseline.baselines import best_single_weights, greedy_forward_weights
from shared.metrics import prauc, get_range_vus_roc, composite_f1_best, composite_f1_at_threshold
A = '../analysis/'
DET = ['LOF_1','KNN_1','CBLOF_1','IFOREST_1','RM_1','RNN_1','AUTOENCODER_1','HBOS_1','LODA_1','MCD_1']
m = json.load(open('pools/20261010-075221-pool/manifest.json'))['runs']; rows = list(csv.DictReader(open('run_configs/bias_study_holdout.csv')))
cma, base = [], {}
for rid, r in zip(m, rows):
    key = (r['dataset'], r['inject_mode'], int(r['seed_base']))
    if r['mode'] == 'dataset' and r['config'] == 'linear' and not r['max_weight_share']: cma.append((rid,) + key)
    elif r['mode'] == 'naive_baseline' and r['baseline_type'] in ('best_single', 'greedy_forward'):
        res = json.load(open(f'runs/{rid}/status.json')).get('results') or {}
        for pe in res.get('per_entity') or []:
            w = pe.get('weights'); base[(r['baseline_type'],) + key + (pe['entity'],)] = dict(
                vus=(pe.get('vus') or {}).get('VUS_PR', np.nan), win=pe.get('vus_window'), w=np.array([w.get(d, 0) for d in DET]))
AP = make_fitness('ap')
def one(rid, ds, mode, seed, f):
    ent = f.split('/')[-2]; z = np.load(f)
    Xt, yt, X, y = (z['base_model_predictions_train'].astype(np.float64), z['y_true_train'].astype(int),
                    z['base_model_predictions_test'].astype(np.float64), z['y_true_test'].astype(int))
    out = []
    for bt in ('best_single', 'greedy_forward'):
        ref = base.get((bt, ds, mode, seed, ent))
        if ref is None or ref['win'] is None: continue
        for crit, fn in (('pa_f1', None), ('ap', AP)):
            w = best_single_weights(Xt, yt, 10, score_fn=fn)[0] if bt == 'best_single' else greedy_forward_weights(Xt, yt, 10, score_fn=fn)[0]
            s, st = X @ w, Xt @ w
            vus = get_range_vus_roc(_minmax(s), y, int(ref['win']))['VUS_PR'] if y.sum() else np.nan
            thr = composite_f1_best(yt, st)[1]; f1 = composite_f1_at_threshold(y, s, thr)[0]
            out.append(dict(arm=f'{bt}_{crit}', ds=ds, mode=mode, seed=seed, entity=ent, vus=vus, ap=prauc(y, s), f1=f1, w=w,
                            same_w=bool(np.allclose(w, ref['w'], atol=1e-3)) if crit == 'pa_f1' else None,
                            vus_stored=ref['vus'] if crit == 'pa_f1' else None))
    return out
jobs = [(rid, ds, md, sd, f) for rid, ds, md, sd in cma for f in sorted(glob.glob(f'runs/{rid}/telemetry/{ds}/*/linear_ap_seed{sd}.npz'))]
print('cma runs', len(cma), '| entity files', len(jobs), '| stored baseline rows', len(base))
R = [x for o in Parallel(n_jobs=4, verbose=0)(delayed(one)(*j) for j in jobs) for x in o]
t = pd.DataFrame(R); t.to_pickle(A + 'proxy_aligned.pkl')
v = t[t.arm.str.endswith('pa_f1')]
for bt in ('best_single', 'greedy_forward'):
    x = v[v.arm == f'{bt}_pa_f1']; d = (x.vus - x.vus_stored).abs()
    print(f'validation {bt}: rows {len(x)} | same weights {100*x.same_w.mean():.1f}% | |VUS - stored| median {d.median():.2e}, >0.01 on {(d > 0.01).sum()} rows | mean recomputed {x.vus.mean():.4f} stored {x.vus_stored.mean():.4f}')
