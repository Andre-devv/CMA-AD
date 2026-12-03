"""Covariance test of RQ5 with the all-ones direction projected out. Softmax and top-k are invariant to adding a constant to all
coordinates of x, so fitness is flat along 1 and the covariance can grow along it, which pushes all correlations positive. Here C_final
(AP surrogate runs, real-label study) is replaced by P C P with P = I - 11'/M, the correlation is recomputed on the remaining
9-dimensional subspace, and the three numbers of a48 ("corr_final vs detector score corr", seed reproducibility, condition number)
are repeated. Run from CMA-AD/experiments, pinned."""
import sys, glob; sys.path.insert(0, '../analysis')
import numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from scipy import stats
from common import boot_ci
A = '../analysis/'
t = pd.read_pickle(A + 'thesis_real.pkl')['t']; ref = pd.read_pickle(A + 'ref64.pkl'); cmA = t[t.arm == 'cma_linear_ap']
M = 10; one = np.ones((M, 1)) / np.sqrt(M); Pj = np.eye(M) - one @ one.T; iu = np.triu_indices(M, 1); rows = []
for r in cmA.itertuples():
    z = np.load(glob.glob(f'runs/{r.rid}/telemetry/**/*.npz', recursive=True)[0]); C = z['C_final'].astype(float)
    ev, V = np.linalg.eigh(C); one_share = float((one.T @ C @ one).item() / np.trace(C))
    Cp = Pj @ C @ Pj; w, U = np.linalg.eigh(Cp); keep = np.argsort(w)[1:]; wk, Uk = w[keep], U[:, keep]       # drop the zero eigenvalue of the projection
    d = np.sqrt(np.diag(Cp)); corr = Cp / np.outer(d, d)
    rows.append(dict(e=r.entity, seed=r.seed, cf=z['corr_final'][iu], cfp=corr[iu], sc=np.nan_to_num(stats.spearmanr(ref[r.entity]['Xtr']).correlation)[iu],
                     cond=ev.max() / ev.min(), condp=wk.max() / wk.min(), share=one_share, meancorr=float(z['corr_final'][iu].mean()), meancorrp=float(corr[iu].mean())))
d = pd.DataFrame(rows); print('runs', len(d))
print('share of total variance of C along the all-ones direction (mean): %.3f | mean off-diagonal correlation before %.3f, after projection %.3f' % (d.share.mean(), d.meancorr.mean(), d.meancorrp.mean()))
for lab, col in [('original', 'cf'), ('projected', 'cfp')]:
    ag = d.apply(lambda r: stats.spearmanr(r[col], r.sc)[0], axis=1).groupby(d.e).mean(); ci = boot_ci(ag.dropna().values)
    rep = np.nanmean([np.nanmean([stats.spearmanr(a, b)[0] for i, a in enumerate(g[col]) for b in list(g[col])[i + 1:]]) for _, g in d.groupby('e')])
    print(f'{lab:<10} corr_final vs detector score corr: {ag.mean():+.2f} [{ci[0]:+.2f},{ci[1]:+.2f}] | seed reproducibility {rep:.2f}')
print('median condition number: original %.1e, projected (9-dim subspace) %.1e' % (d.cond.median(), d.condp.median()))
