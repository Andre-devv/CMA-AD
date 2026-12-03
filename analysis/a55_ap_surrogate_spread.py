"""Label-independent preference of the AP surrogate (proxy-label study, pool 20261010-075221).
For best single on the AP surrogate (a51, proxy_aligned.pkl): is the picked detector the one whose min-max
normalised training scores spread least, and how good is it on the real test anomalies?
Ranks count detectors that are better (spread: smaller std; real: higher test AP), so 0 = least spread / best
detector and chance is 4.5. Run from CMA-AD/experiments, pinned."""
import sys, json, csv; sys.path.insert(0, '..')
import numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from joblib import Parallel, delayed
from sklearn.metrics import average_precision_score as AP
from cma_es.fitness import _minmax
A = '../analysis/'
SH = ['LOF','KNN','CBLOF','IFOR','RM','RNN','AE','HBOS','LODA','MCD']
q = pd.read_pickle(A + 'proxy_aligned.pkl'); q = q[q.arm == 'best_single_ap']
m = json.load(open('pools/20261010-075221-pool/manifest.json'))['runs']; rows = list(csv.DictReader(open('run_configs/bias_study_holdout.csv')))
RID = {(r['dataset'], r['inject_mode'], int(r['seed_base'])): rid for rid, r in zip(m, rows)
       if r['mode'] == 'dataset' and r['config'] == 'linear' and not r['max_weight_share']}   # same CMA-ES runs as a51
def one(ds, mode, seed, ent, w):
    z = np.load(f'runs/{RID[(ds, mode, seed)]}/telemetry/{ds}/{ent}/linear_ap_seed{seed}.npz'); Xt = z['base_model_predictions_train'].astype(float); X = z['base_model_predictions_test'].astype(float); y = z['y_true_test'].astype(int)
    sd = np.array([_minmax(Xt[:, j]).std() for j in range(10)]); pick = int(np.argmax(w))
    real = np.array([AP(y, X[:, j]) for j in range(10)]) if y.sum() else np.full(10, np.nan)
    return dict(ds=ds, mode=mode, seed=seed, entity=ent, pick=SH[pick], min_sd=pick == sd.argmin(), sd_rank=int((sd < sd[pick]).sum()),
                real_rank=int((real > real[pick]).sum()) if y.sum() else np.nan)
o = pd.DataFrame(Parallel(n_jobs=4)(delayed(one)(r.ds, r.mode, r.seed, r.entity, r.w) for r in q.itertuples()))
o['labels'] = np.where(o['mode'] == 'random', 'random', 'injected'); o.to_pickle(A + 'ap_surrogate_spread.pkl')
print('runs', len(o))
print(o.groupby(['ds', 'labels'])[['min_sd', 'sd_rank', 'real_rank']].mean().round(2).to_string())
print('\nshare of runs picking MCD on SKAB:', o[o.ds == 'SKAB'].groupby('labels').pick.apply(lambda s: (s == 'MCD').mean()).round(2).to_dict())
