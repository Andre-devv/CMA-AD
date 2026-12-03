"""Interpretability numbers of Results 5.4 for the default fitness (exact PR-AUC, arm cma_linear_pr_auc) instead of the pairwise hinge.
Repeats a48 "interpretability" (seed weight correlation, corr_final vs detector score correlation, seed reproducibility, condition number,
between-entity similarity) and a72 (all-ones direction projected out) on the exact PR-AUC runs. Weight profile and oracle share for this arm
are already in a48.log ("profile cma_linear_pr_auc") and a49.log ("CMA pr_auc"). Run from CMA-AD/experiments, pinned."""
import sys, glob; sys.path.insert(0, '../analysis')
import numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from scipy import stats
from common import boot_ci
A = '../analysis/'
t = pd.read_pickle(A + 'thesis_real.pkl')['t']; ref = pd.read_pickle(A + 'ref64.pkl'); cm = t[t.arm == 'cma_linear_pr_auc']
print('runs', len(cm), '| entities', cm.entity.nunique())
cor = []
for e, g in cm.groupby('entity'):
    W = np.stack(g.w); cc = [np.corrcoef(W[i], W[j])[0, 1] for i in range(len(W)) for j in range(i + 1, len(W)) if W[i].std() > 0 and W[j].std() > 0]; cor.append(np.median(cc) if cc else np.nan)
print('seed weight correlation median %.2f (mean %.2f)' % (np.nanmedian(cor), np.nanmean(cor)))
M = 10; one = np.ones((M, 1)) / np.sqrt(M); Pj = np.eye(M) - one @ one.T; iu = np.triu_indices(M, 1); rows = []
for r in cm.itertuples():
    z = np.load(glob.glob(f'runs/{r.rid}/telemetry/**/*.npz', recursive=True)[0]); C = z['C_final'].astype(float)
    ev = np.linalg.eigvalsh(C); share = float((one.T @ C @ one).item() / np.trace(C))
    Cp = Pj @ C @ Pj; w = np.sort(np.linalg.eigvalsh(Cp))[1:]; d = np.sqrt(np.diag(Cp)); corr = Cp / np.outer(d, d)
    rows.append(dict(e=r.entity, seed=r.seed, cf=z['corr_final'][iu], cfp=corr[iu], sc=np.nan_to_num(stats.spearmanr(ref[r.entity]['Xtr']).correlation)[iu],
                     cond_stored=r.cond, cond=ev.max() / ev.min(), condp=w.max() / w.min(), share=share))
d = pd.DataFrame(rows)
print('share of variance along all-ones direction (mean) %.3f' % d.share.mean())
for lab, col in [('original', 'cf'), ('projected', 'cfp')]:
    ag = d.apply(lambda r: stats.spearmanr(r[col], r.sc)[0], axis=1).groupby(d.e).mean(); ci = boot_ci(ag.dropna().values)
    rep = np.nanmean([np.nanmean([stats.spearmanr(a, b)[0] for i, a in enumerate(g[col]) for b in list(g[col])[i + 1:]]) for _, g in d.groupby('e')])
    print(f'{lab:<10} agreement with detector score corr: {ag.mean():+.2f} [{ci[0]:+.2f},{ci[1]:+.2f}] | seed reproducibility {rep:.2f}')
print('median condition number: stored %.1e, recomputed %.1e, projected %.1e' % (d.cond_stored.median(), d.cond.median(), d.condp.median()))
s1 = d[d.seed == 1].set_index('e').cf; be = [stats.spearmanr(s1.iloc[i], s1.iloc[j])[0] for i in range(len(s1)) for j in range(i + 1, len(s1))]
print('between-entity similarity of corr_final %.2f' % np.nanmean(be))
