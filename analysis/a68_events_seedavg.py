"""Transfer vs number of labeled training events, with CMA-ES (exact PR-AUC) averaged over its five seeds per entity
(a51_transfer_diag_v2 used seed 1 only), and with the ECG collections split off to check whether the event count is
confounded with the source. Inputs thesis_real.pkl (a48: run table with weights), ref64.pkl (float64 scores). Run from CMA-AD/experiments."""
import sys; sys.path.insert(0, '../analysis'); sys.path.insert(0, '..'); sys.path.insert(0, '.')
import numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from scipy import stats
from sklearn.metrics import average_precision_score as AP
from shared.metrics import get_range_vus_roc
from cma_es.fitness import _minmax
A = '../analysis/'
t = pd.read_pickle(A + 'thesis_real.pkl')['t']; ref = pd.read_pickle(A + 'ref64.pkl')
c = t[t.arm == 'cma_linear_pr_auc']; ents = sorted(ref); u = np.ones(10) / 10
def nev(y): return int((np.diff(np.concatenate([[0], y, [0]])) == 1).sum())
rows = []
for e in ents:
    r = ref[e]; X, y, Xt, yt = r['X'], r['y'].astype(int), r['Xtr'], r['ytr'].astype(int); ce = c[c.entity == e]; vw = int(ce.vw.iloc[0])
    f = lambda w: (AP(y, X @ w), get_range_vus_roc(_minmax(X @ w), y, vw)['VUS_PR'])
    ap0, v0 = f(u); res = {s: f(np.asarray(g.w.iloc[0], float)) for s, g in ce.groupby('seed')}
    atr = np.array([AP(yt, Xt[:, j]) for j in range(10)]); ate = np.array([AP(y, X[:, j]) for j in range(10)])
    parts = e.split('_'); src = parts[1] if e[:3].isdigit() else e.split('-')[0]
    rows.append(dict(entity=e, src=src, ntr=nev(yt), rho=stats.spearmanr(atr, ate)[0], nseeds=len(res),
                     ap_gain=np.mean([a for a, _ in res.values()]) - ap0, vus_gain=np.mean([v for _, v in res.values()]) - v0,
                     ap_gain_s1=res[1][0] - ap0, vus_gain_s1=res[1][1] - v0))
d = pd.DataFrame(rows).set_index('entity'); print('entities', len(d), '| seeds per entity', d.nseeds.value_counts().to_dict())
G = [('1 event', d.ntr == 1), ('2-3', d.ntr.between(2, 3)), ('4-9', d.ntr.between(4, 9)), ('10+', d.ntr >= 10)]
print('\n== groups by number of training events: seed-averaged vs seed 1 ==')
for lab, m in G: print(f'  {lab:<8} n={m.sum():<3} train-test rank corr {d.rho[m].mean():+.2f} | gain over uniform seed-avg PR-AUC {d.ap_gain[m].mean():+.3f} VUS {d.vus_gain[m].mean():+.3f} | seed 1 PR-AUC {d.ap_gain_s1[m].mean():+.3f} VUS {d.vus_gain_s1[m].mean():+.3f}')
print('overall mean gain PR-AUC seed-avg %+.3f, seed 1 %+.3f' % (d.ap_gain.mean(), d.ap_gain_s1.mean()))
print('rho(#train events, train-test rank corr) = %+.2f (p=%.3f)' % stats.spearmanr(d.ntr, d.rho, nan_policy='omit'))
print('rho(#train events, seed-avg PR-AUC gain) = %+.2f (p=%.3f)' % stats.spearmanr(d.ntr, d.ap_gain))
print('\n== source composition of the 10+ group ==')
print(d[d.ntr >= 10].src.value_counts().to_dict())
ecg = d.src.isin(['MITDB', 'SVDB', 'LTDB']); print('ECG entities (MITDB, SVDB, LTDB): %d, of which 10+ events: %d; median training events ECG %d, non-ECG %d' % (ecg.sum(), (ecg & (d.ntr >= 10)).sum(), d.ntr[ecg].median(), d.ntr[~ecg].median()))
print('\n== same groups without the ECG collections ==')
for lab, m in G:
    m = m & ~ecg; print(f'  {lab:<8} n={m.sum():<3} train-test rank corr {d.rho[m].mean() if m.sum() else float("nan"):+.2f} | seed-avg PR-AUC gain {d.ap_gain[m].mean() if m.sum() else float("nan"):+.3f} VUS gain {d.vus_gain[m].mean() if m.sum() else float("nan"):+.3f}')
n = ~ecg; print('non-ECG: rho(#train events, train-test rank corr) = %+.2f (p=%.3f); rho(#train events, PR-AUC gain) = %+.2f (p=%.3f); n=%d' % (*stats.spearmanr(d.ntr[n], d.rho[n], nan_policy='omit'), *stats.spearmanr(d.ntr[n], d.ap_gain[n]), n.sum()))
d.to_pickle(A + 'a68_events.pkl')
