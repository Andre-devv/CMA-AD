"""Experiment 3: does the weight cap remove redundant detectors, and what does the target size k do? Linear encoding, AP surrogate, 200 generations, five seeds, 67 real-label
entities, as in the thesis. Target size k in {2, 3, 4, 5, 7, 10}; cap 0.3 at k in {5, 7, 10} (a cap of 0.3 at k <= 3 is infeasible). Per run: test VUS-PR and PR-AUC, number of detectors
with weight above 0.01, effective number 1/sum(w^2), and redundancy = weight-averaged pairwise Spearman correlation between the training scores of the chosen detectors.
Validation: k = 5 without cap against the stored cma_linear_ap runs. Run from CMA-AD/experiments, pinned."""
import sys; sys.path.insert(0, '../analysis')
from a73_harness import *
import a73_harness as H
from joblib import Parallel, delayed
from scipy import stats
from common import paired
ARMS = {'k2': dict(k=2), 'k3': dict(k=3), 'k4': dict(k=4), 'k5': dict(k=5), 'k7': dict(k=7), 'k10': dict(k=10), 'k5_cap': dict(k=5, max_weight_share=0.3), 'k7_cap': dict(k=7, max_weight_share=0.3), 'k10_cap': dict(k=10, max_weight_share=0.3)}
SEEDS = [1, 2, 3, 4, 5]
RHO = {e: np.nan_to_num(stats.spearmanr(REF[e]['Xtr']).correlation) for e in ENTS}
def one(e, arm, seed):
    o, _ = run(e, seed, 'linear', 'ap', maxiter=200, **ARMS[arm]); w = o['w']; R = RHO[e]; W = np.outer(w, w); np.fill_diagonal(W, 0)
    red = float((W * R).sum() / W.sum()) if W.sum() > 1e-12 else np.nan
    return dict(entity=e, arm=arm, seed=seed, vus=o['vus'], ap=o['ap'], size=int((w > .01).sum()), eff=float(1 / (w ** 2).sum()), red=red, wmax=float(w.max()))
if __name__ == '__main__':
    ents = ENTS[:3] if '--check' in sys.argv else ENTS
    R = pd.DataFrame(Parallel(n_jobs=100)(delayed(one)(e, a, s) for e in ents for a in ARMS for s in SEEDS)); R.to_pickle(A + ('a76_check.pkl' if '--check' in sys.argv else 'a76_kcap.pkl'))
    st = H._T[H._T.arm == 'cma_linear_ap'].set_index(['entity', 'seed']); c = R[R.arm == 'k5'].set_index(['entity', 'seed'])
    print('validation, k=5 vs stored cma_linear_ap: max |VUS diff| %.5f over %d runs' % ((c.vus - st.vus.reindex(c.index)).abs().max(), len(c)))
    E_ = R.groupby(['arm', 'entity'])[['vus', 'ap', 'size', 'eff', 'red', 'wmax']].mean(); print('\nentities', R.entity.nunique(), '| runs', len(R))
    print('%-8s %6s %6s %5s %5s %6s %6s | VUS minus k5' % ('arm', 'VUS', 'PR', 'size', 'eff', 'redund', 'wmax'))
    for a in ARMS:
        g = E_.loc[a]; r = paired(g.vus, E_.loc['k5'].vus) if a != 'k5' else None
        print('%-8s %6.3f %6.3f %5.1f %5.1f %6.3f %6.2f | %s' % (a, g.vus.mean(), g.ap.mean(), g['size'].mean(), g.eff.mean(), g.red.mean(), g.wmax.mean(), '' if r is None else f'{r["diff"]:+.3f} [{r["ci"][0]:+.3f},{r["ci"][1]:+.3f}] p={r["p"]:.3f}'))
    print('\n== cap against no cap at the same k (paired over entities) ==')
    for k in [5, 7, 10]:
        d = E_.loc[f'k{k}_cap']; b = E_.loc[f'k{k}']; r = paired(d.vus, b.vus)
        print(f'  k={k}: VUS {r["diff"]:+.3f} [{r["ci"][0]:+.3f},{r["ci"][1]:+.3f}] p={r["p"]:.3f} | size {d["size"].mean()-b["size"].mean():+.2f} | redundancy {(d.red - b.red).mean():+.3f} | effective number {(d.eff-b.eff).mean():+.2f}')
    print('\n== smaller k against capped ensembles with the same number of detectors (redundancy and VUS) ==')
    for a, b in [('k4', 'k5_cap'), ('k5', 'k5_cap')]:
        r = paired(E_.loc[a].vus, E_.loc[b].vus); print(f'  {a} minus {b}: VUS {r["diff"]:+.3f} [{r["ci"][0]:+.3f},{r["ci"][1]:+.3f}] p={r["p"]:.3f} | size {E_.loc[a]["size"].mean():.2f} vs {E_.loc[b]["size"].mean():.2f}')
