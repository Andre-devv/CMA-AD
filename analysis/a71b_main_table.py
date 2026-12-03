"""Main real-label comparison (tab:results-main) with greedy ensemble selection with replacement (a71) added to the Holm family.
Validation: the Holm values over the five original baselines reproduce the thesis table. Inputs thesis_real.pkl, a71_ges.pkl."""
import sys; sys.path.insert(0, '../analysis')
import numpy as np, pandas as pd
from common import paired, holm
A = '../analysis/'
T = pd.read_pickle(A + 'thesis_real.pkl')['t']; G = pd.read_pickle(A + 'a71_ges.pkl'); V = T.groupby(['arm', 'entity'])[['vus', 'ap', 'f1']].mean()
arms = [('Greedy forward', 'greedy_forward_pr_auc'), ('Zero-iteration', 'zero_iter_linear'), ('Uniform', 'uniform'), ('Best single', 'best_single_pr_auc'), ('Random k-subset', 'random_k_subset')]
cm = V.loc['cma_linear_pr_auc']; ges = G.rename(columns={'ap': 'ap', 'vus': 'vus'})
rows = [(l, V.loc[a]) for l, a in arms] + [('GES with replacement', ges)]
for metric in ['vus', 'ap']:
    rr = [paired(cm[metric], d[metric]) for _, d in rows]; p5 = holm([r['p'] for r in rr[:5]]); p6 = holm([r['p'] for r in rr])
    print(f'\n== {metric}: CMA-ES (exact PR-AUC) minus method; Holm over 5 (validation) and over 6 (with GES) ==')
    for (l, d), r, a5, a6 in zip(rows, rr, list(p5) + [np.nan], p6):
        print(f'  {l:<22} mean {d[metric].mean():.3f} | diff {r["diff"]:+.3f} [{r["ci"][0]:+.3f},{r["ci"][1]:+.3f}] p={r["p"]:.4f} Holm5 {a5:.5f} Holm6 {a6:.5f} W/L {(cm[metric]>d[metric]).sum()}/{(cm[metric]<d[metric]).sum()}')
print('\nF1 means: GES-with-replacement not computed (frozen F1 not used as evidence)')
