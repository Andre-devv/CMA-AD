"""Thesis figures on the corrected pipeline (inputs from a48: thesis_real.pkl, traj_entity_v2.pkl). Run from anywhere."""
import sys; sys.path.insert(0, '../analysis')
import numpy as np, pandas as pd
from common import paired
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
A = '../analysis/'; OUT = '../analysis/figures/'
BLUE, BROWN, GRAY, INK = '#1F4E79', '#9C5A1B', '#4A5568', '#1a1a1a'
plt.rcParams.update({'font.family': 'serif', 'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': GRAY,
                     'axes.labelcolor': INK, 'xtick.color': GRAY, 'ytick.color': INK, 'pdf.fonttype': 42})
t = pd.read_pickle(A + 'thesis_real.pkl')['t']; V = t.groupby(['arm', 'entity']).vus.mean()
rows = [('Greedy forward', 'greedy_forward_pr_auc'), ('Zero-iteration', 'zero_iter_linear'), ('Uniform', 'uniform'),
        ('Best single', 'best_single_pr_auc'), ('Random $k$-subset', 'random_k_subset'), ('GA-Ens, $n{=}48$', 'ga_rf_pr_auc')]
fig, ax = plt.subplots(figsize=(6.0, 2.6))
for i, (lab, a) in enumerate(rows[::-1]):
    v = paired(V['cma_linear_pr_auc'], V[a])
    ax.plot(v['ci'], [i, i], color=BLUE, lw=1.6, solid_capstyle='round'); ax.plot(v['diff'], i, 'o', ms=6, mfc=BLUE, mec=BLUE, mew=1.5)
    print(lab, round(v['diff'], 4), np.round(v['ci'], 4))
ax.axvline(0, color=GRAY, lw=0.8, ls=(0, (3, 3))); ax.set_yticks(range(len(rows))); ax.set_yticklabels([l for l, _ in rows[::-1]])
ax.set_xlabel('$\\Delta$ VUS-PR (CMA-ES (PR-AUC) $-$ comparator)'); ax.set_xticks([0, 0.05, 0.10, 0.15]); ax.grid(axis='x', color='#e3e3e0', lw=0.6); ax.set_axisbelow(True); ax.tick_params(length=0)
ax.text(0.003, len(rows) - 0.45, 'CMA-ES better $\\rightarrow$', color=GRAY, fontsize=8, va='bottom'); ax.set_ylim(-0.6, len(rows) - 0.1)
fig.tight_layout(); fig.savefig(OUT + 'results_forest_vuspr.pdf'); fig.savefig(A + '_forest_v2.png', dpi=110); plt.close(fig)
E_ = pd.read_pickle(A + 'traj_entity_v2.pkl'); G = [1, 2, 3, 5, 10, 15, 20, 30, 50, 75, 100, 150, 200]
fig, ax = plt.subplots(figsize=(5.6, 3.1))
for pre, c, lab in [('tr', BROWN, 'training split'), ('te', BLUE, 'test split')]:
    m = E_[[f'{pre}{g}' for g in G]].mean().values; ax.plot(G, m, color=c, lw=2, marker='o', ms=3.5); ax.text(215, m[-1], lab, color=INK, va='center', fontsize=8.5)
ax.set_xscale('log'); ax.set_xlim(0.9, 520); ax.set_xticks([1, 2, 5, 10, 20, 50, 100, 200]); ax.set_xticklabels([1, 2, 5, 10, 20, 50, 100, 200]); ax.minorticks_off()
ax.set_xlabel('Generation (log scale)'); ax.set_ylabel('PR-AUC of the distribution mean'); ax.grid(axis='y', color='#e3e3e0', lw=0.6); ax.set_axisbelow(True); ax.set_ylim(0.37, 0.56)
fig.tight_layout(); fig.savefig(OUT + 'results_convergence.pdf'); fig.savefig(A + '_conv_v2.png', dpi=110); plt.close(fig)
