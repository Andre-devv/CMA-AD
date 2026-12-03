"""Remaining columns of the events table (same best detector on both splits, mean CMA-ES PR-AUC averaged over seeds), per group of
training-event counts, from a68_events.pkl and the stored runs. PR-AUC only, so no VUS computation. Run with the CMA-AD venv."""
import numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from sklearn.metrics import average_precision_score as AP
A = '../analysis/'
d = pd.read_pickle(A + 'a68_events.pkl'); t = pd.read_pickle(A + 'thesis_real.pkl')['t']; ref = pd.read_pickle(A + 'ref64.pkl'); c = t[t.arm == 'cma_linear_pr_auc']
sb, lv = {}, {}
for e in d.index:
    r = ref[e]; X, y, Xt, yt = r['X'], r['y'].astype(int), r['Xtr'], r['ytr'].astype(int)
    sb[e] = int(np.argmax([AP(yt, Xt[:, j]) for j in range(10)]) == np.argmax([AP(y, X[:, j]) for j in range(10)]))
    lv[e] = np.mean([AP(y, X @ np.asarray(w, float)) for w in c[c.entity == e].w])
d['same_best'] = pd.Series(sb); d['cma_ap'] = pd.Series(lv)
for lab, m in [('1', d.ntr == 1), ('2 to 3', d.ntr.between(2, 3)), ('4 to 9', d.ntr.between(4, 9)), ('10 or more', d.ntr >= 10)]:
    print(f'{lab:<11} n={m.sum():<3} rho {d.rho[m].mean():.2f} same best {100*d.same_best[m].mean():.0f}% CMA-ES PR-AUC {d.cma_ap[m].mean():.3f} gain PR-AUC {d.ap_gain[m].mean():+.3f} gain VUS {d.vus_gain[m].mean():+.3f}')
print('all: CMA-ES PR-AUC seed-avg %.3f' % d.cma_ap.mean())
