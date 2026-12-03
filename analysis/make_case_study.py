"""Case-study figure: one win (wadi-02) and one loss (swat-08) of CMA-ES (exact PR-AUC) against greedy forward (exact PR-AUC).
Per series: train vs test PR-AUC of each detector, weights of both methods, and the test-split ensemble scores. Input: thesis_real.pkl (a48), ref64.pkl (ref64.py)."""
import sys; sys.path.insert(0, '../analysis')
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score as AP
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
A = '../analysis/'; OUT = '../analysis/figures/'
BLUE, BROWN, GRAY, INK, LIGHT = '#1F4E79', '#9C5A1B', '#4A5568', '#1a1a1a', '#c9ced6'
plt.rcParams.update({'font.family': 'serif', 'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': GRAY,
                     'axes.labelcolor': INK, 'xtick.color': GRAY, 'ytick.color': INK, 'pdf.fonttype': 42})
SH = ['LOF', 'KNN', 'CBLOF', 'IFOR', 'RM', 'RNN', 'AE', 'HBOS', 'LODA', 'MCD']
D = pd.read_pickle(A + 'thesis_real.pkl'); t = D['t']
ref = pd.read_pickle(A + 'ref64.pkl')   # float64 rebuild (ref64.py); the float32 telemetry merges close scores into ties
te_ap = {e: np.array([AP(r['y'], r['X'][:, j]) for j in range(10)]) for e, r in ref.items()}
tr_ap = {e: np.array([AP(r['ytr'], r['Xtr'][:, j]) for j in range(10)]) for e, r in ref.items()}
V = t.groupby(['arm', 'entity'])[['vus', 'ap']].mean()

def w_of(arm, e, seed=1):
    x = t[(t.arm == arm) & (t.entity == e)]; x = x[x.seed == seed] if arm.startswith('cma') else x
    return np.asarray(x.w.iloc[0], float)

def runs(y):
    d = np.diff(np.r_[0, y, 0]); return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))

CASES = [('wadi-02', 'WADI chunk 2: CMA-ES better', 0), ('swat-08', 'SWaT chunk 8: CMA-ES worse', 0)]  # third: first test step shown
fig, axes = plt.subplots(2, 3, figsize=(6.3, 4.5), gridspec_kw=dict(width_ratios=[1, 1, 1.45]))
x = np.arange(10)
for r, (e, title, t0) in enumerate(CASES):
    X, y = ref[e]['X'], ref[e]['y']; wc, wg = w_of('cma_linear_pr_auc', e), w_of('greedy_forward_pr_auc', e)
    ax = axes[r, 0]
    ax.bar(x - 0.2, tr_ap[e], 0.4, color=LIGHT, label='training split'); ax.bar(x + 0.2, te_ap[e], 0.4, color=GRAY, label='test split')
    ax.set_ylim(0, 1); ax.set_ylabel('PR-AUC of detector'); ax.set_title(title, loc='left', fontsize=8.5, color=INK)
    ax = axes[r, 1]
    ax.bar(x - 0.2, wc, 0.4, color=BLUE, label='CMA-ES'); ax.bar(x + 0.2, wg, 0.4, color=BROWN, label='Greedy forward')
    ax.set_ylim(0, 1); ax.set_ylabel('weight')
    for ax in axes[r, :2]:
        ax.set_xticks(x); ax.set_xticklabels(SH, rotation=90); ax.tick_params(length=0); ax.grid(axis='y', color='#e3e3e0', lw=0.6); ax.set_axisbelow(True)
    ax = axes[r, 2]
    for a0, a1 in runs(y): ax.axvspan(a0, a1, color='#f2d7d5', lw=0)
    for i, (w, c, lab) in enumerate([(wc, BLUE, 'CMA-ES'), (wg, BROWN, 'Greedy')]):
        s = X @ w; s = (s - s.min()) / (s.max() - s.min() + 1e-12)
        ax.plot(np.arange(t0, len(y)), s[t0:], color=c, lw=0.7, alpha=0.9)
        ax.text(0.03, 0.97 - 0.09 * i, f'{lab}: test PR-AUC {AP(y, X @ w):.2f}', transform=ax.transAxes, color=c, fontsize=6.8, va='top')
    ax.set_ylim(-0.04, 1.4); ax.set_yticks([0, 0.5, 1]); ax.set_xlim(t0, len(y)); ax.set_xlabel('time step (test split)'); ax.set_ylabel('ensemble score (scaled)'); ax.tick_params(length=0)
    print(e, 'detector PR-AUC train', {k: round(float(v), 2) for k, v in zip(SH, tr_ap[e])}, '| test', {k: round(float(v), 2) for k, v in zip(SH, te_ap[e])})
    print(e, 'cma w', wc.round(2), 'greedy w', wg.round(2), '| AP seed1 cma %.3f greedy %.3f | mean over seeds: cma vus %.3f ap %.3f, greedy vus %.3f ap %.3f, uniform vus %.3f, best single vus %.3f'
          % (AP(y, X @ wc), AP(y, X @ wg), *V.loc[('cma_linear_pr_auc', e)], *V.loc[('greedy_forward_pr_auc', e)], V.loc[('uniform', e)].vus, V.loc[('best_single_pr_auc', e)].vus),
          '| n test', len(y), 'anomalous', y.sum(), 'segments', len(runs(y)))
axes[0, 0].legend(loc='upper left', frameon=False, fontsize=6.5, handlelength=1); axes[0, 1].legend(loc='upper left', frameon=False, fontsize=6.5, handlelength=1)
fig.tight_layout(h_pad=1.2, w_pad=0.8)
if '--figure' in sys.argv: fig.savefig(OUT + 'results_case_study.pdf'); fig.savefig(A + '_case_study.png', dpi=130)
plt.close(fig)
