"""Per-source analysis of the real-label suite (pool 20261008-231242): VUS-PR heatmap per
source collection x method (all label-based methods on exact PR-AUC), CMA-ES differences,
and per-source properties that may explain them. Inputs thesis_real.pkl (a48).
Writes figures/results_per_source.pdf. Run from anywhere, pinned."""
import sys; sys.path.insert(0, '../analysis')
import numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from scipy import stats
from common import cluster, boot_ci
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
A = '../analysis/'; OUT = '../analysis/figures/'
INK, GRAY = '#1a1a1a', '#4A5568'
plt.rcParams.update({'font.family': 'serif', 'font.size': 8, 'pdf.fonttype': 42, 'axes.edgecolor': GRAY})
d = pd.read_pickle(A + 'thesis_real.pkl'); t, ref, tr_ap, te_ap = d['t'], d['ref'], d['tr_ap'], d['te_ap']
V = t.groupby(['arm', 'entity']).vus.mean().unstack(0)
M = [('CMA-ES', 'cma_linear_pr_auc'), ('Greedy fwd.', 'greedy_forward_pr_auc'), ('Best single', 'best_single_pr_auc'),
     ('Zero-iter.', 'zero_iter_linear'), ('Uniform', 'uniform'), ('Random $k$', 'random_k_subset'), ('GA-Ens', 'ga_rf_pr_auc')]
V = V[[a for _, a in M]]; V.columns = [l for l, _ in M]
ds = t.drop_duplicates('entity').set_index('entity').ds
NAME = {'SWAT': 'SWaT', 'TSB:SWaT': 'SWaT (TSB-AD-M)', 'TSB:CATSv2': 'CATSv2', 'TSB:Exathlon': 'Exathlon', 'TSB:Daphnet': 'Daphnet'}
src = pd.Series({e: NAME.get(cluster(ds[e], e), cluster(ds[e], e).replace('TSB:', '')) for e in V.index})
def events(y):
    y = np.asarray(y).astype(int); return int(((y[1:] == 1) & (y[:-1] == 0)).sum() + (y[0] == 1))
P = pd.DataFrame({'src': src,
                  'events': {e: events(ref[e]['ytr']) for e in V.index},
                  'rho': {e: stats.spearmanr(tr_ap[e], te_ap[e])[0] for e in V.index},
                  'spread': {e: te_ap[e].max() - np.median(te_ap[e]) for e in V.index},
                  'same': {e: tr_ap[e].argmax() == te_ap[e].argmax() for e in V.index}})
P['g_unif'] = V['CMA-ES'] - V['Uniform']; P['g_greedy'] = V['CMA-ES'] - V['Greedy fwd.']
S = V.groupby(src).mean(); n = src.value_counts()
G = P.groupby('src').agg(n=('rho', 'size'), events=('events', 'median'), rho=('rho', 'mean'), same=('same', 'mean'), spread=('spread', 'mean'),
                         g_unif=('g_unif', 'mean'), w_unif=('g_unif', lambda x: (x > 0).sum()), g_greedy=('g_greedy', 'mean'), w_greedy=('g_greedy', lambda x: (x > 0).sum()))
G = G.sort_values('g_unif', ascending=False); S = S.loc[G.index]
pd.set_option('display.width', 200)
print('== mean VUS-PR per source (sorted by CMA-ES - uniform) =='); print(S.round(3).to_string())
print('\n== per-source properties and CMA-ES gains =='); print(G.round(3).to_string())
for k in ['events', 'rho', 'spread']:
    r1 = stats.spearmanr(G[k], G.g_unif); r2 = stats.spearmanr(P[k], P.g_unif, nan_policy='omit')
    print(f'  gain over uniform vs {k:<7}: across sources rho {r1[0]:+.2f} (p={r1[1]:.3f}) | across entities rho {r2[0]:+.2f} (p={r2[1]:.3f})')
for k in ['events', 'rho', 'spread']:
    r1 = stats.spearmanr(G[k], G.g_greedy); r2 = stats.spearmanr(P[k], P.g_greedy, nan_policy='omit')
    print(f'  gain over greedy  vs {k:<7}: across sources rho {r1[0]:+.2f} (p={r1[1]:.3f}) | across entities rho {r2[0]:+.2f} (p={r2[1]:.3f})')
best = S.drop(columns='CMA-ES').idxmax(axis=1); print('\n  best non-CMA method per source:', best.to_dict())
print('  CMA-ES best method on %d of %d sources' % ((S.idxmax(axis=1) == 'CMA-ES').sum(), len(S)))
top = P.sort_values('g_unif', ascending=False); tot = top.g_unif.sum()
print('  top-5 entities share of total gain over uniform: %.0f%%' % (100 * top.g_unif.head(5).sum() / tot), top.head(5)[['src', 'g_unif']].round(3).to_dict('records'))
P.to_pickle(A + 'per_source.pkl')
# ---- figure: absolute VUS-PR | CMA-ES minus method ----
rows = [f'{s} ({n[s]})' for s in S.index]
D = V.drop(columns='CMA-ES').rsub(V['CMA-ES'], axis=0).groupby(src).mean().loc[S.index]   # paired per entity, then averaged
fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.3, 4.1), gridspec_kw=dict(width_ratios=[7, 6], wspace=0.08))
im1 = a1.imshow(S.values, cmap='Blues', vmin=0, vmax=0.85, aspect='auto')
lim = np.nanmax(np.abs(D.values)); im2 = a2.imshow(D.values, cmap='BrBG', norm=TwoSlopeNorm(0, -lim, lim), aspect='auto')
for ax, X, fmt in [(a1, S.values, '{:.2f}'), (a2, D.values, '{:+.2f}')]:
    for i in range(X.shape[0]):
        for j in range(X.shape[1]):
            v = X[i, j]
            if np.isnan(v): ax.text(j, i, '--', ha='center', va='center', color=GRAY, fontsize=6.5); continue
            dark = (ax is a1 and v > 0.5) or (ax is a2 and abs(v) > 0.6 * lim)
            ax.text(j, i, fmt.format(v), ha='center', va='center', fontsize=6.5, color='white' if dark else INK)
    ax.tick_params(length=0); [s_.set_visible(False) for s_ in ax.spines.values()]
a1.set_xticks(range(S.shape[1])); a1.set_xticklabels(S.columns, rotation=40, ha='right'); a1.set_yticks(range(len(rows))); a1.set_yticklabels(rows)
a2.set_xticks(range(D.shape[1])); a2.set_xticklabels(D.columns, rotation=40, ha='right'); a2.set_yticks([])
a1.set_title('VUS-PR', fontsize=8.5, color=INK); a2.set_title('CMA-ES minus method', fontsize=8.5, color=INK)
fig.savefig(OUT + 'results_per_source.pdf', bbox_inches='tight'); fig.savefig(A + '_per_source.png', dpi=130, bbox_inches='tight')
