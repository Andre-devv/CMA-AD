"""Thesis numbers that were correct but printed by no log (found by provenance/check_integers.py, 2026-10-27).
Reads only archived pickles. Run from anywhere:
    ../.venv/bin/python ../analysis/a66_unlogged_counts.py > ../analysis/a66.log"""
import numpy as np, pandas as pd
A = '../analysis/'
t = pd.read_pickle(A + 'thesis_real.pkl')['t']

print('== Table tab:results-objective-behavior, Generations column: median over all runs (5 seeds x 67 entities) ==')
for f, lab in [('range_pr_auc', 'Range-aware PR-AUC'), ('ap', 'AP surrogate'), ('pr_auc', 'Exact PR-AUC'), ('profiled_sigmoid_f1', 'Sigmoid-F1'), ('f1', 'Hard F1')]:
    g = t[t.arm == f'cma_linear_{f}'].ngen.astype(float)
    print(f'  {lab:<20} runs {len(g)} | median generations {g.median():.0f} | stopped before 200 generations {100 * (g < 200).mean():.0f}%')

print('\n== Setup, number of distinct entities over both studies ==')
real = set(t.entity); prox = set(pd.read_pickle(A + 'thesis_injection_chain.pkl').entity)
print(f'  real-label {len(real)} | proxy-label {len(prox)} | in both {len(real & prox)} | distinct {len(real | prox)}')

print('\n== Setup, reproducibility: stored PR-AUC recomputed from weights x score matrix (suite_audit.pkl, a45_suite_audit.py [B]) ==')
d = pd.read_pickle(A + 'suite_audit.pkl').dropna(subset=['dap']); lin = d[~d.arm.str.startswith('GA')]
bad = lin[lin.dap > 1e-3]
print(f'  linear-weight runs checked {len(lin)} | off by more than 0.001: {len(bad)} runs on {bad.entity.nunique()} entities')
