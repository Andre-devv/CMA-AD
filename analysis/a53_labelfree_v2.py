"""Which label-free signal ranks the ten detectors like their true test quality? Signals are computed on the
unlabeled test scores; yardstick = Spearman with per-detector test PR-AUC, per series. Stored scores only."""
import sys; sys.path.insert(0, '../analysis'); sys.path.insert(0, '..'); sys.path.insert(0, '.')
from common import *
import glob, warnings; warnings.filterwarnings('ignore')
from sklearn.metrics import average_precision_score as AP
from joblib import Parallel, delayed
from newref import Wm, ents, idx, first, Z
Q = 0.05
def top(s, q=Q): return (s >= np.quantile(s, 1 - q)).astype(int)
def runlen(f):
    d = np.diff(np.concatenate([[0], f, [0]])); a, b = np.where(d == 1)[0], np.where(d == -1)[0]; return (b - a).mean() if len(a) else 0.0
def one(e):
    z = Z(e); Xt, yt = z['base_model_predictions_train'].astype(float), z['y_true_train'].astype(int)
    X, y = z['base_model_predictions_test'].astype(float), z['y_true_test'].astype(int); n = len(y)
    R = np.apply_along_axis(stats.rankdata, 0, X) / n; C = np.nan_to_num(np.corrcoef(R.T)); np.fill_diagonal(C, np.nan); F = np.stack([top(X[:, j]) for j in range(10)], 1)
    sig = {}
    sig['centrality (mean corr)'] = np.nanmean(C, 1); sig['centrality (3 nearest)'] = np.array([np.sort(c[~np.isnan(c)])[-3:].mean() for c in C])
    sig['majority vote'] = np.array([(lambda p: AP(p, X[:, j]) if 0 < p.sum() < n else np.nan)((np.delete(F, j, 1).sum(1) >= 5).astype(int)) for j in range(10)])
    sig['consensus rank'] = np.array([AP(top(np.delete(R, j, 1).mean(1)), X[:, j]) for j in range(10)])
    sig['self-training (CMA-ES top 5%)'] = np.array([AP(top(X @ Wm['CMA-ES'][idx[e]]), X[:, j]) for j in range(10)])
    sig['score kurtosis'] = stats.kurtosis(X, axis=0); sig['tail separation'] = (np.quantile(X, .99, 0) - np.median(X, 0)) / (stats.iqr(X, axis=0) + 1e-9)
    sig['run length of top 5%'] = np.array([runlen(F[:, j]) for j in range(10)]); sig['lag-1 autocorrelation'] = np.array([np.nan_to_num(np.corrcoef(X[:-1, j], X[1:, j])[0, 1]) for j in range(10)])
    sig['train-test score stability'] = -np.array([stats.ks_2samp(Xt[:, j], X[:, j]).statistic for j in range(10)])
    sig['TRAIN LABELS (reference)'] = np.array([AP(yt, Xt[:, j]) for j in range(10)])
    ap = np.array([AP(y, X[:, j]) for j in range(10)]); rk = (-ap).argsort().argsort() + 1; out = []
    for k, v in sig.items():
        v = np.nan_to_num(np.asarray(v, float), nan=-np.inf); ok = np.isfinite(v).sum() >= 3 and np.ptp(v[np.isfinite(v)]) > 0; j = int(v.argmax())
        out.append(dict(entity=e, signal=k, rho=stats.spearmanr(np.where(np.isfinite(v), v, np.nanmin(v[np.isfinite(v)]) if np.isfinite(v).any() else 0), ap)[0] if ok else np.nan, pick_ap=ap[j], pick_top3=int(rk[j] <= 3)))
    out.append(dict(entity=e, signal='(uniform average)', rho=np.nan, pick_ap=AP(y, X.mean(1)), pick_top3=np.nan)); out.append(dict(entity=e, signal='(best detector, oracle)', rho=1.0, pick_ap=ap.max(), pick_top3=1))
    return out
t = pd.DataFrame([x for l in Parallel(n_jobs=4)(delayed(one)(e) for e in ents) for x in l]); t.to_pickle('../analysis/labelfree_signals_v2.pkl')
print(f"{'signal':<32} {'rho with true quality':<30} {'top-3 hit':<10} PR-AUC of the detector it picks"); rows = []
for k, g in t.groupby('signal', sort=False):
    d = g.rho.dropna().values; ci = boot_ci(d) if len(d) > 5 else [np.nan, np.nan]; rows.append((np.nanmean(d) if len(d) else np.nan, f"{k:<32} {np.nanmean(d):+.2f} [{ci[0]:+.2f},{ci[1]:+.2f}] n={len(d):<8} {100*g.pick_top3.mean():>5.0f}%     {g.pick_ap.mean():.3f}"))
for _, s in sorted(rows, key=lambda x: -np.nan_to_num(x[0], nan=-9)): print(s)
print('chance: rho 0, top-3 hit 30%')
