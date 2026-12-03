"""Tie order (Discussion, threats, "Ties"): when CMA-ES puts nearly all weight on one detector, weights below 1e-4 on
the others only reorder points within that detector's ties. For every CMA-ES linear run (all objectives) that has
weights in (0, 1e-4), PR-AUC on train and test with the full weights and with weights below
1e-4 set to zero. Inputs thesis_real.pkl (a48) and ref64.pkl (float64 scores). Run from anywhere."""
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score as AP
A = '../analysis/'
d = pd.read_pickle(A + 'thesis_real.pkl'); t = d['t']; R = pd.read_pickle(A + 'ref64.pkl')
DET = ['LOF', 'KNN', 'CBLOF', 'IFOR', 'RM', 'RNN', 'AE', 'HBOS', 'LODA', 'MCD']
out = []
for r in t[t.arm.str.startswith('cma_linear')].itertuples():
    w = np.asarray(r.w, float); w = w / w.sum()
    if not ((w > 0) & (w < 1e-4)).any() or r.entity not in R: continue
    z = R[r.entity]; w0 = np.where(w < 1e-4, 0, w)
    f = lambda X, y, v: AP(y, np.asarray(X, float) @ v) if np.sum(y) else np.nan
    out.append(dict(arm=r.arm, entity=r.entity, seed=r.seed, main=DET[int(w.argmax())], wmax=w.max(), tied_share=1 - len(np.unique(np.asarray(z['Xtr'])[:, w.argmax()])) / len(z['ytr']),
                    tr_full=f(z['Xtr'], z['ytr'], w), tr_clean=f(z['Xtr'], z['ytr'], w0), te_full=f(z['X'], z['y'], w), te_clean=f(z['X'], z['y'], w0)))
o = pd.DataFrame(out); o['d_tr'] = o.tr_full - o.tr_clean; o['d_te'] = o.te_full - o.te_clean
pd.set_option('display.width', 200)
for a, g in o.groupby('arm'):
    hit = g[g.d_tr.abs() > 0.01]
    print(f'{a}: runs with weights in (0, 1e-4): {len(g)} | runs where weights < 1e-4 change train PR-AUC by > 0.01: {len(hit)} on {hit.entity.nunique()} entities')
    print(hit.sort_values('d_tr', ascending=False).round(3)[['entity', 'seed', 'main', 'wmax', 'tied_share', 'tr_clean', 'tr_full', 'te_clean', 'te_full']].head(8).to_string(index=False))
print('\nall arms: entities where tiny weights change train PR-AUC by > 0.01:', o[o.d_tr.abs() > 0.01].entity.nunique(), '| mean change over all such runs: train %+.4f test %+.4f' % (o.d_tr.mean(), o.d_te.mean()))
print('\n== share of tied training scores per detector (1 - unique/length), median over entities, float64 scores ==')
DT = pd.DataFrame([{DET[j]: 1 - len(np.unique(np.asarray(z['Xtr'])[:, j])) / len(z['ytr']) for j in range(10)} for z in R.values()])
print(DT.median().round(3).to_string())
