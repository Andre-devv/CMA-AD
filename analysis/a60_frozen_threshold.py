"""Frozen threshold (Discussion, threats, "Frozen threshold"; Setup, metrics): share of runs in which the F1 threshold
chosen on the training split lies above every test score, so frozen F1 is zero however well the scores rank.
Real-label suite, CMA-ES linear with exact PR-AUC and with the AP surrogate, per seed, float64 scores.
Inputs thesis_real.pkl (a48), ref64.pkl. Run from CMA-AD/experiments, pinned."""
import sys; sys.path.insert(0, '..')
import numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from shared.metrics import composite_f1_best
A = '../analysis/'
t = pd.read_pickle(A + 'thesis_real.pkl')['t']; R = pd.read_pickle(A + 'ref64.pkl')
for arm in ('cma_linear_pr_auc', 'cma_linear_ap'):
    out = []
    for r in t[t.arm == arm].itertuples():
        z = R[r.entity]; w = np.asarray(r.w, float)
        thr = composite_f1_best(np.asarray(z['ytr']).astype(int), np.asarray(z['Xtr'], float) @ w)[1]
        out.append(dict(entity=r.entity, above=thr > (np.asarray(z['X'], float) @ w).max()))
    o = pd.DataFrame(out)
    print(f'{arm}: runs {len(o)} | threshold above every test score in {100 * o.above.mean():.1f}% of runs, on {o[o.above].entity.nunique()} of {o.entity.nunique()} entities')
