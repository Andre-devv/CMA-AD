"""Upper bound for adapting over time: greedy selection (exact PR-AUC) re-fitted on the TRUE labels of past
test blocks, applied to the next block. Static = fitted on the training split only. Stored scores only."""
import sys; sys.path.insert(0, '../analysis'); sys.path.insert(0, '..'); sys.path.insert(0, '.')
from common import *
import glob, warnings; warnings.filterwarnings('ignore')
from sklearn.metrics import average_precision_score as AP
from joblib import Parallel, delayed
from shared.metrics import get_range_vus_roc
from cma_es.fitness import _minmax, pr_auc_fitness
from naive_baseline.baselines import greedy_forward_weights
from newref import Wm, ents, idx, first, Z

fit = lambda X, y: greedy_forward_weights(X, y, 10, score_fn=pr_auc_fitness)[0]
def one(e, K):
    z = Z(e); Xt, yt = z['base_model_predictions_train'].astype(float), z['y_true_train'].astype(int)
    X, y = z['base_model_predictions_test'].astype(float), z['y_true_test'].astype(int); n = len(y); vw = int(first.vus_window[e]); blk = np.arange(n) * K // n
    ws = fit(Xt, yt); s = {a: np.empty(n) for a in ['static', 'cumul', 'recent', 'last']}; nrefit = 0; z_ = {a: np.empty(n) for a in s}; pb = {a: [] for a in s}
    for k in range(K):
        m = blk == k; past = blk < k; wc = wr = wl = ws
        if k > 0 and y[past].sum() > 0:
            wc = fit(np.vstack([Xt, X[past]]), np.concatenate([yt, y[past]])); wr = fit(X[past], y[past]); nrefit += 1
            pos = np.where(past & (y == 1))[0]; kb = blk[pos[-1]]; lm = past & (blk >= kb - 1); wl = fit(X[lm], y[lm])   # the latest block with an anomaly, plus the one before
        for a, w in [('static', ws), ('cumul', wc), ('recent', wr), ('last', wl)]:
            s[a][m] = X[m] @ w; ref = np.concatenate([Xt @ w, X[past] @ w]); z_[a][m] = (X[m] @ w - ref.mean()) / (ref.std() + 1e-9)   # label-free rescaling on past data
            if 0 < y[m].sum() < m.sum(): pb[a].append(AP(y[m], X[m] @ w))
    o = dict(entity=e, K=K, nrefit=nrefit, repro=float(np.abs(ws - Wm['Greedy'][idx[e]]).max()))
    for a in s: o['ap_' + a] = AP(y, z_[a]); o['vus_' + a] = get_range_vus_roc(_minmax(z_[a]), y, vw)['VUS_PR']; o['raw_' + a] = AP(y, s[a]); o['pb_' + a] = np.mean(pb[a]) if pb[a] else np.nan
    o['ap_cma'] = AP(y, X @ Wm['CMA-ES'][idx[e]]); o['ap_uni'] = AP(y, X.mean(1))
    return o
t = pd.DataFrame(Parallel(n_jobs=4)(delayed(one)(e, K) for K in [5, 10, 20] for e in ents)); t.to_pickle('../analysis/prequential_oracle2_v2.pkl')
print('static greedy reproduces stored greedy weights: max abs diff %.4f on %.0f%% of series exact' % (t.repro.max(), 100 * (t.repro < 1e-9).mean()))
for K, g in t.groupby('K'):
    g = g.set_index('entity'); print(f'\n== {K} blocks == series with at least one re-fit: {(g.nrefit > 0).sum()} | mean re-fits {g.nrefit.mean():.1f}')
    print('PR-AUC: uniform %.3f | CMA-ES static %.3f | greedy static %.3f | cumulative %.3f | past test only %.3f | latest anomaly blocks %.3f' % (g.ap_uni.mean(), g.ap_cma.mean(), g.ap_static.mean(), g.ap_cumul.mean(), g.ap_recent.mean(), g.ap_last.mean()))
    print('per-block PR-AUC (blocks with anomalies): static %.3f | cumulative %.3f | past test only %.3f | latest %.3f | n=%d' % (g.pb_static.mean(), g.pb_cumul.mean(), g.pb_recent.mean(), g.pb_last.mean(), g.pb_static.notna().sum()))
    print('VUS-PR:                                 greedy static %.3f | cumulative %.3f | past test only %.3f | latest anomaly blocks %.3f' % (g.vus_static.mean(), g.vus_cumul.mean(), g.vus_recent.mean(), g.vus_last.mean()))
    for a in ['cumul', 'recent', 'last']:
        for m in ['vus', 'ap', 'pb']:
            v = paired(g[f'{m}_{a}'].dropna(), g[f'{m}_static'].dropna()); print(f"  {a:<7} minus static, {m}: {v['diff']:+.3f} CI[{v['ci'][0]:+.3f},{v['ci'][1]:+.3f}] p={v['p']:.3f} W/L {v['W']}/{v['L']}")
