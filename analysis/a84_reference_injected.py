"""Gap closure G of the injected-label study with exact PR-AUC (Table tab:results-reference, injected columns): same oracle and random detector as a64
(a64_detector_quality.pkl, proxy), methods from a81_mo.pkl (six informative modes pooled, entity means). Run from CMA-AD/experiments."""
import numpy as np, pandas as pd
A = '../analysis/'
Q = pd.read_pickle(A + 'a64_detector_quality.pkl')['proxy']; ent = sorted(Q); V = np.array([Q[e][0] for e in ent])
orc, rnd = V.max(1).mean(), V.mean(1).mean()
t = pd.read_pickle(A + 'a81_mo.pkl'); E = t.groupby(['arm', 'mode', 'entity']).vus.mean().drop(index='random', level='mode').groupby(['arm', 'entity']).mean()
print(f'oracle {orc:.3f} | random detector {rnd:.3f}')
for a in ['cma_linear_pr_auc', 'greedy_forward_pr_auc', 'best_single_pr_auc', 'zero_iter_linear', 'uniform', 'random_k_subset', 'ga_rf_pr_auc']:
    m = E.loc[a].reindex(ent).mean(); print(f'  {a:<24} VUS {m:.3f} G {(m - rnd) / (orc - rnd):+.2f}')
print('done')
