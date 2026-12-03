"""Greedy forward and best single (exact PR-AUC) on the held-out part of each test split, next to the adjusted reference, CMA-ES and uniform
(Table tab:results-ceiling-splits, Figure results_ceiling.pdf). Reads thesis_oracle.pkl written by a49_thesis_oracle.py; no refitting."""
import sys; sys.path.insert(0, '../analysis')
import pandas as pd
from scipy import stats
from common import boot_ci
o = pd.read_pickle('../analysis/thesis_oracle.pkl')
for name, lab in [('tenths', 'alternating tenths'), ('halves2', 'first/second half'), ('twentieths', 'alternating twentieths'), ('fold4', 'four folds (fit 3/4)')]:
    x = o.dropna(subset=[f'{name}_oracle']); s = f'{lab:<24} n={len(x)}'
    for k in ['oracle', 'cma', 'greedy', 'bs', 'uniform']: s += f' {k} {x[f"{name}_{k}"].mean():.3f}'
    print(s)
    for k in ['greedy', 'bs']:
        d = x[f'{name}_{k}'] - x[f'{name}_oracle']; ci = boot_ci(d.values)
        print(f'    {k:<7} minus reference {d.mean():+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}] p={stats.wilcoxon(d).pvalue:.3f}')
