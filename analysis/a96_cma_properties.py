"""Exploratory: search dynamics and covariance behaviour of CMA-ES (exact PR-AUC, real labels, 67 entities x 5 seeds) for the
storyline of Results 5.4. Step size, weight settling, fitness ties, per-detector spread vs weight, covariance snapshots over the run.
Run from CMA-AD/experiments, pinned."""
import sys, glob; sys.path.insert(0, '../analysis')
import numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from scipy import stats
from common import boot_ci
A = '../analysis/'
t = pd.read_pickle(A + 'thesis_real.pkl')['t']; ref = pd.read_pickle(A + 'ref64.pkl'); cm = t[t.arm == 'cma_linear_pr_auc']
iu = np.triu_indices(10, 1); rows = []; snaps = []
for r in cm.itertuples():
    z = np.load(glob.glob(f'runs/{r.rid}/telemetry/**/*.npz', recursive=True)[0])
    W = z['mean_w_history']; wf = W[-1]; n = len(W); sig = z['sigma']
    dist = np.abs(W - wf).sum(1) / 2; settle = int(np.argmax(dist < 0.05)) + 1 if (dist < 0.05).any() else n
    kept = r.w > 0.01; sd = z['stds_final']
    sc = np.nan_to_num(stats.spearmanr(ref[r.entity]['Xtr']).correlation)[iu]
    rows.append(dict(e=r.entity, seed=r.seed, ngen=n, sig10=sig[min(9, n-1)] / sig[0], sigend=sig[-1] / sig[0], settle=settle,
                     uniq=np.median(z['unique_fitness_ratio']), toptie=np.median(z['top_tie_fraction']), uniq_end=z['unique_fitness_ratio'][-10:].mean(),
                     sd_kept=sd[kept].mean() if kept.any() else np.nan, sd_drop=sd[~kept].mean() if (~kept).any() else np.nan,
                     sd_w_rho=stats.spearmanr(sd, r.w)[0]))
    for g, C in zip(z['C_snapshot_gens'], z['C_snapshots']):
        d = np.sqrt(np.diag(C)); cr = (C / np.outer(d, d))[iu]; snaps.append(dict(e=r.entity, seed=r.seed, g=int(g), cf=cr, sc=sc))
d = pd.DataFrame(rows); E = d.groupby('e').mean()
print('runs', len(d))
print('generations median %d | sigma/sigma0 at gen 10 median %.2f, at end median %.3f' % (d.ngen.median(), d.sig10.median(), d.sigend.median()))
print('decoded mean within 0.05 (total variation) of final weights from generation: median %d, IQR %d-%d' % (d.settle.median(), d.settle.quantile(.25), d.settle.quantile(.75)))
print('unique fitness ratio per generation median %.2f (last 10 gens %.2f) | share of population tied at best, median %.2f' % (d.uniq.median(), d.uniq_end.median(), d.toptie.median()))
ci = boot_ci((E.sd_drop - E.sd_kept).dropna().values)
print('final per-coordinate std: kept detectors %.3f, dropped %.3f, diff %+.3f [%+.3f,%+.3f] | rank corr std vs weight (mean) %+.2f' % (E.sd_kept.mean(), E.sd_drop.mean(), (E.sd_drop - E.sd_kept).mean(), ci[0], ci[1], E.sd_w_rho.mean()))
S = pd.DataFrame(snaps); print('snapshot gens available (first run):', sorted(S[(S.e == S.e.iloc[0]) & (S.seed == S.seed.iloc[0])].g.unique())[:12], '...')
for g in [1, 5, 10, 20, 50, 100]:
    x = S[S.g == g]
    if len(x) < 50: continue
    ag = x.apply(lambda r: stats.spearmanr(r.cf, r.sc)[0], axis=1).groupby(x.e).mean(); ci = boot_ci(ag.dropna().values)
    rep = np.nanmean([np.nanmean([stats.spearmanr(a, b)[0] for i, a in enumerate(gr.cf) for b in list(gr.cf)[i + 1:]]) for _, gr in x.groupby('e') if len(gr) > 1])
    print(f'  C snapshot gen {g:>3}: runs {len(x)} | agreement with detector score corr {ag.mean():+.2f} [{ci[0]:+.2f},{ci[1]:+.2f}] | seed reproducibility {rep:.2f}')
