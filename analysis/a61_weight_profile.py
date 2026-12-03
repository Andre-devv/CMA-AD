"""Weight profile per seed (Results, oracle-structure table, CMA-ES column): mean of the three largest weights,
number of detectors above 0.01 and effective number 1 / sum(w^2), per run, then averaged over runs as in a48
("profile" lines). Input thesis_real.pkl (a48). Run from anywhere."""
import numpy as np, pandas as pd
t = pd.read_pickle('../analysis/thesis_real.pkl')['t']
for arm in ['cma_linear_pr_auc', 'greedy_forward_pr_auc']:
    W = np.stack([np.asarray(w, float) / np.sum(w) for w in t[t.arm == arm].w]); S = -np.sort(-W, 1)
    print(f'{arm:<22} three largest {S[:, 0].mean():.3f} {S[:, 1].mean():.3f} {S[:, 2].mean():.3f} | detectors>0.01 {(W > 0.01).sum(1).mean():.2f} | effective {(1 / (W ** 2).sum(1)).mean():.2f}')
