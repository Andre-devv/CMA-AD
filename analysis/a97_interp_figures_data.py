"""Aggregates for the two figures of Results 5.4 (exact PR-AUC, real labels). Writes a97.pkl and prints every plotted number.
Weights: sorted weight profile of CMA-ES (67 entities x 5 seeds), oracle (thesis_oracle.pkl, a49) and GA-Ens importances (a89.pkl, 48 entities).
Search: step size and distance of the decoded mean to the final weights per generation. Covariance: agreement with detector score
correlations and seed reproducibility per snapshot generation. Run from CMA-AD/experiments, pinned."""
import sys, glob; sys.path.insert(0, '../analysis')
import numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from scipy import stats
from common import boot_ci
A = '../analysis/'
t = pd.read_pickle(A + 'thesis_real.pkl')['t']; ref = pd.read_pickle(A + 'ref64.pkl'); cm = t[t.arm == 'cma_linear_pr_auc']
O = pd.read_pickle(A + 'thesis_oracle.pkl'); G89 = pd.read_pickle(A + 'a89.pkl')
srt = lambda W: -np.sort(-np.asarray(W, float) / np.sum(W), axis=-1)
prof = {}
prof['CMA-ES'] = np.stack([np.mean([srt(w) for w in g.w], 0) for _, g in cm.groupby('entity')])
prof['Oracle'] = np.stack([srt(w) for w in O.w_oracle])
ga = G89['ga']; ga = ga.assign(entity=ga['entity'] if 'entity' in ga else t.set_index('rid').loc[ga.rid].entity.values)
prof['GA-Ens'] = np.stack([np.mean([srt(w) for w in g.g], 0) for _, g in ga.groupby('entity')])
for k, P in prof.items():
    eff = None
    print(f'profile {k:<7} n={len(P)} mean sorted weights ranks 1-5: {np.round(P.mean(0)[:5], 3)}')
R = G89['R']; print('a89 per-entity columns:', list(R.columns))
iu = np.triu_indices(10, 1); dyn = []; snaps = []
for r in cm.itertuples():
    z = np.load(glob.glob(f'runs/{r.rid}/telemetry/**/*.npz', recursive=True)[0])
    W = z['mean_w_history']; sig = z['sigma'] / z['sigma'][0]; tv = np.abs(W - W[-1]).sum(1) / 2; n = len(W)
    pad = lambda a: np.concatenate([a, np.full(200 - n, a[-1])]) if n < 200 else a[:200]
    dyn.append(dict(e=r.entity, sig=pad(sig), tv=pad(tv)))
    sc = np.nan_to_num(stats.spearmanr(ref[r.entity]['Xtr']).correlation)[iu]
    for g, C in zip(z['C_snapshot_gens'], z['C_snapshots']):
        d = np.sqrt(np.diag(C)); snaps.append(dict(e=r.entity, seed=r.seed, g=int(g), cf=(C / np.outer(d, d))[iu], sc=sc))
D = pd.DataFrame(dyn); SIG = np.stack(D.sig); TV = np.stack(D.tv)
dynq = {k: np.percentile(M, [25, 50, 75], axis=0) for k, M in [('sigma', SIG), ('tv', TV)]}
for g in [1, 5, 10, 20, 50, 100, 200]: print(f'gen {g:>3}: sigma/sigma0 median {dynq["sigma"][1][g-1]:.2f} | TV to final median {dynq["tv"][1][g-1]:.3f}')
S = pd.DataFrame(snaps); cov = []
for g, x in S.groupby('g'):
    if x.e.nunique() < 50: continue
    ag = x.apply(lambda r: stats.spearmanr(r.cf, r.sc)[0], axis=1).groupby(x.e).mean(); ci = boot_ci(ag.dropna().values)
    rep = np.nanmean([np.nanmean([stats.spearmanr(a, b)[0] for i, a in enumerate(gr.cf) for b in list(gr.cf)[i + 1:]]) for _, gr in x.groupby('e') if len(gr) > 1])
    cov.append(dict(g=g, n=len(x), agree=ag.mean(), lo=ci[0], hi=ci[1], rep=rep))
cov = pd.DataFrame(cov); print(cov.round(3).to_string(index=False))
pd.to_pickle(dict(prof=prof, R=R, dynq=dynq, cov=cov), A + 'a97.pkl'); print('wrote a97.pkl')
