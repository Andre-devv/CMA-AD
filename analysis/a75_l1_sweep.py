"""Experiment 2: L1 strength of the polynomial (interaction) encoding on the real-label entities, AP surrogate, staged fit as in the thesis (stage 1 = linear
weights, stage 2 = 45 interaction coefficients, 400 generations). Strengths: none (0), 0.002, and the thesis value 0.02, three seeds. For each run the
interaction solution is compared with its own stage-1 linear solution (interaction coefficients set to zero). Validation: lambda = 0.02, seed 1 against
the stored cma_polynomial_ap run. Run from CMA-AD/experiments, pinned. `--check` runs two entities only."""
import sys; sys.path.insert(0, '../analysis')
from a73_harness import *
from joblib import Parallel, delayed
from scipy import stats
from common import paired
L1 = [0.0, 0.002, 0.02]; SEEDS = [1, 2, 3]
def one(e, l1, seed):
    o, es = run(e, seed, 'poly', 'ap', k=None, l1_lambda=l1, w_maxiter=200, int_maxiter=400)
    p = o['params']; W = np.asarray(p['W_int']); lin = score(e, REF[e]['X'] @ p['w'])
    return dict(entity=e, l1=l1, seed=seed, vus=o['vus'], ap=o['ap'], vus_lin=lin['vus'], ap_lin=lin['ap'], mass=float(np.abs(W).sum()), maxabs=float(np.abs(W).max()), nonzero=int((np.abs(W) > 1e-3).sum()), train_ap=o['train_ap'], n=o['n'])
if __name__ == '__main__':
    ents = ENTS[:2] if '--check' in sys.argv else ENTS
    R = pd.DataFrame(Parallel(n_jobs=64)(delayed(one)(e, l, s) for e in ents for l in L1 for s in SEEDS)); R.to_pickle(A + ('a75_check.pkl' if '--check' in sys.argv else 'a75_l1.pkl'))
    import a73_harness as H; st = H._T[H._T.arm == 'cma_polynomial_ap']
    c = R[(R.l1 == 0.02) & (R.seed == 1)].set_index('entity'); s1 = st[st.seed == 1].set_index('entity')
    print('validation, lambda 0.02 seed 1 against stored cma_polynomial_ap: max |VUS diff| %.4f over %d entities' % ((c.vus - s1.vus.reindex(c.index)).abs().max(), len(c)))
    print('\nentities', R.entity.nunique(), '| runs', len(R))
    for l in L1:
        g = R[R.l1 == l].groupby('entity')[['vus', 'vus_lin', 'ap', 'ap_lin', 'mass', 'nonzero', 'train_ap']].mean(); d = g.vus - g.vus_lin
        if len(g) > 2: r = paired(g.vus, g.vus_lin); ci = f'[{r["ci"][0]:+.3f},{r["ci"][1]:+.3f}] p={r["p"]:.3f}'
        else: ci = ''
        print(f'  lambda {l:<6} VUS interactions {g.vus.mean():.4f} linear {g.vus_lin.mean():.4f} diff {d.mean():+.4f} {ci} | PR-AUC diff {(g.ap-g.ap_lin).mean():+.4f} | sum|W_int| {g.mass.mean():.3f}, coefficients above 0.001: {g.nonzero.mean():.1f} of 45 | train PR-AUC gain {(g.train_ap).mean():.3f}')
