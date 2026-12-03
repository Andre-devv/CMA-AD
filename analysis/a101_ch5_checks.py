"""Chapter 5 read-through checks (real-label study, exact PR-AUC).
(1) Convergence of CMA-ES with exact PR-AUC: PR-AUC of the decoded distribution mean per generation on training and test split
    (float64 scores from ref64.pkl), generation 10 / 20 / 50 minus 200, and the stall rule of a48 (stop when the best-so-far fitness
    improves by at most 1 % over 20 generations). Writes traj_entity_prauc.pkl for the convergence figure.
(2) Per-source deficit to the best method with GES with replacement added (per-source table of a53; GA-Ens excluded as in a56).
Run from CMA-AD/experiments."""
import sys, glob, runpy, contextlib, io; sys.path.insert(0, '../analysis')
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score as AP
from common import paired
A = '../analysis/'
D = pd.read_pickle(A + 'thesis_real.pkl'); t = D['t']; ref = pd.read_pickle(A + 'ref64.pkl')
def tele(rid): return np.load(glob.glob(f'runs/{rid}/telemetry/**/*.npz', recursive=True)[0])
G = [1, 2, 3, 5, 10, 15, 20, 30, 50, 75, 100, 150, 200]; rows = []
for r in t[t.arm == 'cma_linear_pr_auc'].itertuples():
    z = tele(r.rid); W = z['mean_w_history']; fb = z['fit_best_so_far']; n = len(W); X, y, Xtr, ytr = ref[r.entity]['X'], ref[r.entity]['y'], ref[r.entity]['Xtr'], ref[r.entity]['ytr']
    o = dict(e=r.entity, seed=r.seed, n=n)
    for g in G: w = W[min(g, n) - 1]; o[f'te{g}'] = AP(y, X @ w) if w.sum() > 0 else np.nan; o[f'tr{g}'] = AP(ytr, Xtr @ w) if w.sum() > 0 else np.nan
    stop = n
    for g in range(20, n):
        if fb[g] - fb[g - 20] <= 0.01 * abs(fb[g - 20]): stop = g + 1; break
    o['stop'] = stop; o['te_stop'] = AP(y, X @ W[stop - 1]); o['te_end'] = AP(y, X @ W[n - 1]); rows.append(o)
C = pd.DataFrame(rows); E = C.groupby('e').mean(numeric_only=True); E.to_pickle(A + 'traj_entity_prauc.pkl')
print('== (1) convergence, exact PR-AUC, decoded mean, runs', len(C), 'entities', len(E), '| generations run median', int(C.n.median()))
print('  test by gen ', {g: round(E[f'te{g}'].mean(), 3) for g in G}); print('  train by gen', {g: round(E[f'tr{g}'].mean(), 3) for g in G})
for g in [5, 10, 20, 50]:
    r = paired(E[f'te{g}'], E['te200']); print(f'  gen{g} - gen200 test: {r["diff"]:+.3f} [{r["ci"][0]:+.3f},{r["ci"][1]:+.3f}] p={r["p"]:.3f}')
d = (C.te_stop - C.te_end).groupby(C.e).mean(); print(f'  stall rule N=20: median stop gen {int(C.stop.median())} | cost mean {d.mean():+.3f} worst entity {d.min():+.3f}')
print('== (2) deficit to the best method per source, GA-Ens excluded, GES with replacement added ==')
with contextlib.redirect_stdout(io.StringIO()):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; plt.savefig = lambda *a, **k: None; plt.Figure.savefig = lambda *a, **k: None
    g = runpy.run_path(A + 'a53_per_source.py')
S = g['S'].drop(columns='GA-Ens').copy(); src = g['src']
S['GES repl.'] = pd.read_pickle(A + 'a71_ges.pkl').vus.groupby(src).mean().reindex(S.index)   # a71 (GES with replacement, exact PR-AUC)
gap = S.max(axis=1).values[:, None] - S.values
for j, c in enumerate(S.columns): print(f'  {c:<12} largest {gap[:, j].max():.3f} | mean {gap[:, j].mean():.3f} | best on {(gap[:, j] == 0).sum()} of {len(S)} sources')
