"""Experiment 5: does warm starting help CMA-ES here? Leave-one-entity-out warm start: the initial mean is the average of the final search means
(telemetry mean_final, AP surrogate runs, all seeds) of the other 66 real-label entities, instead of the uninformed start x0 = 0. Cold and warm runs (and a warm start with
a smaller step size 0.2 instead of 0.5) with 5, 10, 20, and 200 generations, five seeds, linear encoding, AP surrogate, as in the thesis; also the decoded starts without any
search. Validation: cold, 200 generations against the stored cma_linear_ap runs. Run from CMA-AD/experiments, pinned."""
import sys, glob; sys.path.insert(0, '../analysis')
from a73_harness import *
import a73_harness as H
from joblib import Parallel, delayed
from cma_es.config import make_config
from common import paired
T = H._T; cm = T[T.arm == 'cma_linear_ap']; MF = {}
for r in cm.itertuples():
    z = np.load(glob.glob(f'runs/{r.rid}/telemetry/**/*.npz', recursive=True)[0]); MF.setdefault(r.entity, []).append(z['mean_final'].astype(float))
MF = {e: np.mean(v, 0) for e, v in MF.items()}; X0 = {e: np.mean([MF[o] for o in MF if o != e], 0) for e in MF}
ARMS = {'cold': dict(), 'warm': 'warm', 'warm_s02': 'warm_small'}; ITERS = [5, 10, 20, 200]; SEEDS = [1, 2, 3, 4, 5]
def one(e, arm, it, seed):
    kw = dict(maxiter=it)
    if arm != 'cold': kw['x0'] = X0[e]
    if arm == 'warm_s02': kw['sigma0'] = 0.2
    o, es = run(e, seed, 'linear', 'ap', **kw); return dict(entity=e, arm=arm, it=it, seed=seed, vus=o['vus'], ap=o['ap'], train_ap=o['train_ap'])
def start(e):   # decoded starts, no search
    enc, comb = make_config('linear', 10, k=5, continuous=True); out = dict(entity=e)
    for nm, x in [('cold', np.zeros(10)), ('warm', X0[e])]:
        w = enc.decode(x)['w']; out[nm + '_vus'] = score(e, REF[e]['X'] @ w)['vus']; out[nm + '_ap'] = score(e, REF[e]['X'] @ w)['ap']
    return out
if __name__ == '__main__':
    ents = ENTS[:3] if '--check' in sys.argv else ENTS
    S = pd.DataFrame(Parallel(n_jobs=64)(delayed(start)(e) for e in ents)).set_index('entity')
    R = pd.DataFrame(Parallel(n_jobs=100)(delayed(one)(e, a, i, s) for e in ents for a in ARMS for i in ITERS for s in SEEDS)); R.to_pickle(A + ('a77_check.pkl' if '--check' in sys.argv else 'a77_warm.pkl'))
    st = T[T.arm == 'cma_linear_ap'].set_index(['entity', 'seed']); c = R[(R.arm == 'cold') & (R.it == 200)].set_index(['entity', 'seed'])
    print('validation, cold 200 generations vs stored cma_linear_ap: max |VUS diff| %.5f over %d runs' % ((c.vus - st.vus.reindex(c.index)).abs().max(), len(c)))
    print('\nentities', R.entity.nunique()); print('decoded starts without search: cold VUS %.3f PR-AUC %.3f | warm (leave-one-out) VUS %.3f PR-AUC %.3f' % (S.cold_vus.mean(), S.cold_ap.mean(), S.warm_vus.mean(), S.warm_ap.mean()))
    r = paired(S.warm_vus, S.cold_vus); print(f'  warm minus cold start: VUS {r["diff"]:+.3f} [{r["ci"][0]:+.3f},{r["ci"][1]:+.3f}] p={r["p"]:.3f}')
    E_ = R.groupby(['arm', 'it', 'entity'])[['vus', 'ap', 'train_ap']].mean(); print('\n%-9s %5s %6s %6s %6s | VUS minus cold at the same generation | minus cold at 200' % ('arm', 'gens', 'VUS', 'PR', 'trainPR'))
    for a in ARMS:
        for i in ITERS:
            g = E_.loc[(a, i)]; b = E_.loc[('cold', i)]; r1 = paired(g.vus, b.vus) if a != 'cold' else None; r2 = paired(g.vus, E_.loc[('cold', 200)].vus)
            print('%-9s %5d %6.3f %6.3f %6.3f | %s | %+.3f [%+.3f,%+.3f] p=%.3f' % (a, i, g.vus.mean(), g.ap.mean(), g.train_ap.mean(), '       ---       ' if r1 is None else f'{r1["diff"]:+.3f} [{r1["ci"][0]:+.3f},{r1["ci"][1]:+.3f}] p={r1["p"]:.3f}', r2['diff'], r2['ci'][0], r2['ci'][1], r2['p']))
